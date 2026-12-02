"""Initialize a synthetic SQLite business database for Text2SQL demos and tests."""

from __future__ import annotations

import pathlib
import sqlite3

DEFAULT_DB_PATH = pathlib.Path(__file__).resolve().parent / "demo_business.db"

SCHEMA_SQL = """
DROP TABLE IF EXISTS project_scores;
DROP TABLE IF EXISTS orders;
DROP TABLE IF EXISTS employees;
DROP TABLE IF EXISTS departments;

CREATE TABLE departments (
    dept_id INTEGER PRIMARY KEY,
    dept_name TEXT NOT NULL,
    city TEXT NOT NULL
);

CREATE TABLE employees (
    emp_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    dept_id INTEGER NOT NULL,
    role TEXT NOT NULL,
    base_salary REAL NOT NULL,
    FOREIGN KEY (dept_id) REFERENCES departments(dept_id)
);

CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    dept_id INTEGER NOT NULL,
    customer_name TEXT NOT NULL,
    amount REAL NOT NULL,
    status TEXT NOT NULL,
    created_date TEXT NOT NULL,
    FOREIGN KEY (dept_id) REFERENCES departments(dept_id)
);

CREATE TABLE project_scores (
    record_id INTEGER PRIMARY KEY,
    emp_id INTEGER NOT NULL,
    project_name TEXT NOT NULL,
    score REAL NOT NULL,
    weight REAL NOT NULL,
    FOREIGN KEY (emp_id) REFERENCES employees(emp_id)
);
"""


def init_demo_database(db_path: pathlib.Path | str = DEFAULT_DB_PATH) -> pathlib.Path:
    """Create and populate the synthetic SQLite database."""
    target = pathlib.Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target))
    try:
        conn.executescript(SCHEMA_SQL)
        conn.executemany(
            "INSERT INTO departments VALUES (?, ?, ?)",
            [
                (1, "AI 应用研发部", "合肥"),
                (2, "数据平台部", "合肥"),
                (3, "智能视觉部", "杭州"),
            ],
        )
        conn.executemany(
            "INSERT INTO employees VALUES (?, ?, ?, ?, ?)",
            [
                (101, "张明", 1, "AI工程师", 18000.0),
                (102, "李华", 1, "算法工程师", 20000.0),
                (103, "王芳", 2, "大数据工程师", 17500.0),
                (104, "陈杰", 2, "数仓工程师", 16500.0),
                (105, "赵敏", 3, "视觉工程师", 19000.0),
            ],
        )
        conn.executemany(
            "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)",
            [
                (1001, 1, "皖江制造集团", 128000.0, "completed", "2026-08-12"),
                (1002, 1, "徽风科技", 86000.0, "completed", "2026-09-03"),
                (1003, 1, "星海物流", 45000.0, "cancelled", "2026-09-18"),
                (1004, 2, "江淮出行", 152000.0, "completed", "2026-10-05"),
                (1005, 2, "新安零售", 64000.0, "completed", "2026-10-19"),
                (1006, 3, "钱塘精密", 98000.0, "completed", "2026-11-02"),
                (1007, 3, "东海机电", 32000.0, "refunded", "2026-11-11"),
            ],
        )
        conn.executemany(
            "INSERT INTO project_scores VALUES (?, ?, ?, ?, ?)",
            [
                (1, 101, "企业知识库RAG", 94.0, 0.5),
                (2, 101, "智能问数Agent", 90.0, 0.5),
                (3, 102, "出行助手编排", 92.0, 0.6),
                (4, 102, "多模态评估", 85.0, 0.4),
                (5, 103, "实时湖仓链路", 91.0, 0.7),
                (6, 103, "Doris指标治理", 88.0, 0.3),
                (7, 104, "CDC采集稳定性", 89.0, 1.0),
                (8, 105, "工业相机巡检", 93.0, 1.0),
            ],
        )
        conn.commit()
    finally:
        conn.close()
    return target


if __name__ == "__main__":
    out = init_demo_database()
    print(f"Demo database initialized at: {out}")
