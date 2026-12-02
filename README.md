# 企业知识库智能问答与智能问数助手 (Enterprise RAG & Text2SQL Agent)

> 本仓库为个人脱敏开源演示版，所有制度文档与业务库均为合成示例数据，不包含任何企业真实信息或私有密钥。

## 项目背景
企业制度规范与业务数据常分散在文档与关系型数据库中，员工查资料与临时取数高度依赖人工翻找或找开发写 SQL。本项目基于 **LangChain 1.x + FastAPI + FAISS + BM25** 构建了一套融合 **RAG 知识检索** 与 **Text2SQL 智能问数** 的企业级 Agent 演示系统，支持流式交互、工具调用自修复、敏感信息脱敏与长对话记忆管理。

## 系统架构

```mermaid
flowchart LR
    U[用户 / Web 前端] -->|SSE 流式请求| API[FastAPI /api/chat/stream]
    API --> MW[Agent 中间件层: 异常转ToolMessage / 重试 / PII脱敏 / 摘要裁剪]
    MW --> A[主 Agent + 短期记忆 Checkpointer + 长期记忆 Store]
    A -->|知识问答| RAG[混合检索: zh_bigram BM25 + FAISS + RRF + Multi-Query]
    A -->|数据查询| SQL[Text2SQL: 只读校验 + 报错自修复 + SQLite]
    SQL -->|明细结果| PY[Python 精确计算工具]
```

## 核心技术亮点
- **中文混合检索 + RRF 融合**：针对设备型号、制度编号（如 `HX-3000`、`LT-2026-04`）纯向量召回弱的痛点，实现基于中文字符二元组（`zh_bigram`）的 BM25 稀疏检索与 FAISS 向量检索，并通过倒数排名融合（RRF，`weights=[0.4, 0.6]`）合并两路结果；支持按需开启 **Multi-Query** 3 路查询改写。
- **只读 Text2SQL 与精确计算隔离**：
  - `validate_readonly_sql` 强制拦截写操作与多语句拼接，未带 `LIMIT` 自动包装限流；
  - SQL 执行报错通过 `ToolMessage` 回传给模型触发自修复；
  - 数值汇总、加权平均交由 Python 工具（`compute_weighted_average`）执行，避免大模型算术幻觉。
- **生产级中间件治理**：包含 `@wrap_tool_call` 异常捕获转 `ToolMessage`、`ModelRetryMiddleware` / `ToolRetryMiddleware`、中国大陆手机号/身份证/邮箱 `PIIMiddleware` 脱敏、调用次数上限及 `SummarizationMiddleware` 上下文裁剪。
- **FastAPI SSE 与极简演示页**：支持 `/api/chat/stream` 流式推送与断连检测，内置单页黑白极简 Web 界面；无 API Key 时自动降级为本地演示响应，方便离线体验检索与 SQL 链路。

## 快速开始

### 1. 初始化示例业务库与离线测试
```bash
python data/init_demo_db.py
python -m unittest discover -s tests -v
python eval/eval_rag.py --mode bm25
```

### 2. 配置环境变量并启动服务
```bash
cp .env.example .env
# 在 .env 中填入 DASHSCOPE_API_KEY
uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload
```
浏览器打开 `http://127.0.0.1:8000` 即可体验问答与问数。
