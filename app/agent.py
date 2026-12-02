"""Main enterprise RAG & Text2SQL Agent wiring."""

from __future__ import annotations

import json
import pathlib
from typing import Any

from app.config import settings
from app.middleware.guards import build_default_middlewares, mask_pii
from app.rag.retriever import HybridKnowledgeRetriever
from app.sql_agent.tools import (
    DEMO_SCHEMA_DESCRIPTION,
    compute_weighted_average,
    execute_readonly_sql,
    summarize_numeric_column,
)
from data.init_demo_db import init_demo_database


class EnterpriseAssistantService:
    """Encapsulates RAG retriever, Text2SQL tools, short/long-term memory, and offline fallback."""

    def __init__(
        self,
        docs_dir: pathlib.Path | None = None,
        db_path: pathlib.Path | None = None,
        offline_only: bool = False,
    ) -> None:
        self.docs_dir = docs_dir or settings.docs_dir
        self.db_path = db_path or settings.demo_db_path
        if not self.db_path.exists():
            init_demo_database(self.db_path)

        self.llm = None
        self.embeddings = None
        self.agent = None
        self.checkpointer = None
        self.store = None

        use_llm = settings.has_llm_key and not offline_only
        if use_llm:
            from langchain_openai import ChatOpenAI, OpenAIEmbeddings

            self.llm = ChatOpenAI(
                model=settings.llm_model,
                api_key=settings.api_key,
                base_url=settings.base_url,
            )
            self.embeddings = OpenAIEmbeddings(
                model=settings.embedding_model,
                api_key=settings.api_key,
                base_url=settings.base_url,
                check_embedding_ctx_length=False,
            )

        self.retriever = HybridKnowledgeRetriever(
            docs_dir=self.docs_dir,
            embeddings=self.embeddings,
            llm=self.llm,
            offline_bm25_only=not use_llm,
        )

        if self.llm is not None:
            self._init_langchain_agent()

    def _init_langchain_agent(self) -> None:
        from langchain.agents import create_agent
        from langchain.tools import tool
        from langgraph.checkpoint.memory import InMemorySaver
        from langgraph.store.memory import InMemoryStore

        retriever = self.retriever
        db_path = self.db_path

        @tool
        def search_knowledge_base(question: str, use_multi_query: bool = False) -> str:
            """检索企业制度规范与技术文档，返回最相关的 Top-5 片段。"""
            docs = retriever.retrieve(
                question,
                top_k=5,
                mode="hybrid",
                use_multi_query=use_multi_query,
            )
            if not docs:
                return "知识库中未检索到相关内容。"
            return "\n\n---\n\n".join(
                f"[{d.metadata.get('source', 'doc')}]\n{d.page_content}" for d in docs
            )

        @tool
        def ask_database(sql_query: str) -> str:
            """执行只读 SELECT SQL 查询业务数据库并返回 JSON 明细列表。"""
            result = execute_readonly_sql(db_path, sql_query)
            if isinstance(result, str):
                return result
            return json.dumps(result, ensure_ascii=False)

        @tool
        def python_calculator(
            rows_json: str,
            mode: str = "weighted_average",
            value_key: str = "score",
            weight_key: str = "weight",
        ) -> str:
            """在 Python 侧对 SQL 查询明细做精确统计（weighted_average 或 summary），杜绝算术幻觉。"""
            rows = json.loads(rows_json)
            if mode == "weighted_average":
                avg = compute_weighted_average(rows, score_key=value_key, weight_key=weight_key)
                return json.dumps({"weighted_average": avg, "count": len(rows)}, ensure_ascii=False)
            stats = summarize_numeric_column(rows, col_key=value_key)
            return json.dumps(stats, ensure_ascii=False)

        self.checkpointer = InMemorySaver()
        self.store = InMemoryStore()
        system_prompt = (
            "你是企业知识库与智能问数助手。规则：\n"
            "1. 查询公司制度、设备规范、流程时优先调用 search_knowledge_base。\n"
            "2. 查询业务统计与明细数据时调用 ask_database，严格遵守下述表结构：\n"
            f"{DEMO_SCHEMA_DESCRIPTION}\n"
            "3. 如 SQL 报错，请根据返回的错误信息修正 SQL 后重试。\n"
            "4. 涉及加权平均、汇总计算时，调用 python_calculator 完成精确计算，不要手算。\n"
            "5. 严禁编造文档或数据库中不存在的内容。"
        )
        self.agent = create_agent(
            model=self.llm,
            tools=[search_knowledge_base, ask_database, python_calculator],
            middleware=build_default_middlewares(self.llm),
            checkpointer=self.checkpointer,
            store=self.store,
            system_prompt=system_prompt,
        )

    def ask(self, query: str, thread_id: str = "default") -> dict[str, Any]:
        """Execute a chat turn (live LLM Agent when configured, or offline BM25+SQL demo fallback)."""
        sanitized_query = mask_pii(query)
        if self.agent is not None:
            result = self.agent.invoke(
                {"messages": [{"role": "user", "content": sanitized_query}]},
                config={"configurable": {"thread_id": thread_id}},
            )
            answer = result["messages"][-1].content
            return {"mode": "agent", "answer": answer, "tool_events": []}

        # Offline demo fallback (works without external API key)
        docs = self.retriever.retrieve(sanitized_query, top_k=3, mode="bm25")
        snippets = [
            {"source": d.metadata.get("source"), "content": d.page_content[:260]}
            for d in docs
        ]
        sql_preview = None
        if any(kw in sanitized_query for kw in ("绩效", "订单", "部门", "薪资", "平均", "多少")):
            sample_sql = (
                "SELECT e.name, p.score, p.weight FROM employees e "
                "JOIN project_scores p ON e.emp_id = p.emp_id WHERE e.dept_id = 1"
            )
            rows = execute_readonly_sql(self.db_path, sample_sql)
            avg = compute_weighted_average(rows, "score", "weight") if isinstance(rows, list) else None
            sql_preview = {"sql": sample_sql, "rows": rows, "weighted_average": avg}

        answer_parts = [
            "[离线演示模式：未配置 DASHSCOPE_API_KEY，当前展示本地 BM25 检索与只读 SQL 演示结果]",
            f"已检索到 {len(snippets)} 条相关片段：",
        ]
        for idx, item in enumerate(snippets, start=1):
            answer_parts.append(f"{idx}. ({item['source']}) {item['content']}")
        if sql_preview is not None:
            answer_parts.append(
                f"\n[SQLite 演示问数] 示例加权平均绩效：{sql_preview['weighted_average']}"
            )
        return {
            "mode": "offline_demo",
            "answer": "\n".join(answer_parts),
            "tool_events": snippets,
        }

    def stream_ask(self, query: str, thread_id: str = "default"):
        """Yield ('tool' | 'token' | 'done', payload) tuples via LangChain stream_events v3 or offline demo."""
        sanitized_query = mask_pii(query)
        if self.agent is not None:
            stream = self.agent.stream_events(
                {"messages": [{"role": "user", "content": sanitized_query}]},
                config={"configurable": {"thread_id": thread_id}},
                version="v3",
            )
            for call in stream.tool_calls:
                yield (
                    "tool",
                    {
                        "source": call.tool_name,
                        "content": f"入参={call.input} -> 结果={str(call.output)[:220]}",
                    },
                )
            for msg in stream.messages:
                for token in msg.text:
                    yield ("token", {"text": token})
            yield ("done", {"mode": "agent"})
            return

        result = self.ask(query, thread_id=thread_id)
        for ev in result.get("tool_events", []):
            yield ("tool", ev)
        text = str(result.get("answer", ""))
        for i in range(0, len(text), 12):
            yield ("token", {"text": text[i : i + 12]})
        yield ("done", {"mode": result.get("mode", "offline_demo")})
