"""Offline unit tests for enterprise-rag-text2sql-agent."""

from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.agent import EnterpriseAssistantService
from app.middleware.guards import mask_pii
from app.rag.retriever import HybridKnowledgeRetriever, rrf_fuse, table_to_markdown, zh_bigram
from app.sql_agent.guard import SQLSecurityError, validate_readonly_sql
from app.sql_agent.tools import compute_weighted_average, execute_readonly_sql
from data.init_demo_db import init_demo_database
from langchain_core.documents import Document


class TestEnterpriseRagText2Sql(unittest.TestCase):
    def test_zh_bigram_and_rrf(self):
        tokens = zh_bigram("存储芯片 HX-3000")
        self.assertIn("存储", tokens)
        self.assertIn("hx", tokens)

        d1 = Document(page_content="a", metadata={"chunk_id": "1"})
        d2 = Document(page_content="b", metadata={"chunk_id": "2"})
        fused = rrf_fuse([[d1, d2], [d2, d1]], weights=[0.4, 0.6], top_k=2)
        self.assertEqual(fused[0].metadata["chunk_id"], "2")

    def test_offline_bm25_retriever(self):
        retriever = HybridKnowledgeRetriever(
            docs_dir=ROOT / "data" / "sample_docs",
            offline_bm25_only=True,
        )
        docs = retriever.retrieve("HX-3000 巡检周期多久", top_k=3, mode="bm25")
        self.assertTrue(any("90 天" in d.page_content for d in docs))

    def test_sql_readonly_guard(self):
        safe = validate_readonly_sql("SELECT name FROM employees;")
        self.assertIn("LIMIT 500", safe)

        with self.assertRaises(SQLSecurityError):
            validate_readonly_sql("DROP TABLE employees;")
        with self.assertRaises(SQLSecurityError):
            validate_readonly_sql("SELECT 1; DELETE FROM orders;")
        with self.assertRaises(SQLSecurityError):
            validate_readonly_sql("UPDATE employees SET base_salary = 0")

    def test_execute_sql_and_weighted_avg(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = init_demo_database(pathlib.Path(tmp) / "test.db")
            rows = execute_readonly_sql(
                db_path,
                "SELECT p.score AS SCORE, p.weight AS Weight FROM project_scores p WHERE p.emp_id = 102",
            )
            self.assertIsInstance(rows, list)
            self.assertEqual(len(rows), 2)
            # 92*0.6 + 85*0.4 = 55.2 + 34.0 = 89.2
            self.assertEqual(compute_weighted_average(rows, "score", "weight"), 89.2)

            err = execute_readonly_sql(db_path, "SELECT non_existent FROM employees")
            self.assertIsInstance(err, str)
            self.assertIn("SQL执行错误", err)

    def test_mask_pii(self):
        raw = "联系测试员 13800138000，邮箱 alice@example.com，身份证 11010120000101123X"
        masked = mask_pii(raw)
        self.assertIn("138****8000", masked)
        self.assertIn("al***@example.com", masked)
        self.assertIn("1101**********123X", masked)

    def test_table_to_markdown(self):
        md = table_to_markdown([["部门", "预算"], ["AI研发部", "50万"], [None, None]])
        self.assertIn("| 部门 | 预算 |", md)
        self.assertIn("| AI研发部 | 50万 |", md)

    def test_stream_ask_offline_events(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = init_demo_database(pathlib.Path(tmp) / "stream.db")
            svc = EnterpriseAssistantService(
                docs_dir=ROOT / "data" / "sample_docs",
                db_path=db_path,
                offline_only=True,
            )
            events = list(svc.stream_ask("HX-3000 巡检周期是多久？"))
            names = [ev[0] for ev in events]
            self.assertIn("tool", names)
            self.assertIn("token", names)
            self.assertEqual(names[-1], "done")


if __name__ == "__main__":
    unittest.main()
