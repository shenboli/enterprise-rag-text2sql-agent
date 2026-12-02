"""Safe SQLite execution and deterministic Python numerical calculation helpers."""

from __future__ import annotations

import pathlib
import sqlite3
from typing import Any

from app.sql_agent.guard import SQLSecurityError, validate_readonly_sql

DEMO_SCHEMA_DESCRIPTION = """
数据库表结构（SQLite）：
1. departments (dept_id INTEGER PRIMARY KEY, dept_name TEXT, city TEXT)
2. employees (emp_id INTEGER PRIMARY KEY, name TEXT, dept_id INTEGER, role TEXT, base_salary REAL)
3. orders (order_id INTEGER PRIMARY KEY, dept_id INTEGER, customer_name TEXT, amount REAL, status TEXT, created_date TEXT)
   -- status 取值: 'completed'（有效完成）, 'cancelled'（取消）, 'refunded'（退款）
4. project_scores (record_id INTEGER PRIMARY KEY, emp_id INTEGER, project_name TEXT, score REAL, weight REAL)
   -- 加权平均绩效计算口径: SUM(score * weight) / SUM(weight)
""".strip()


def execute_readonly_sql(db_path: pathlib.Path | str, sql: str, max_limit: int = 500) -> list[dict[str, Any]] | str:
    """Validate and execute a read-only SQL query, returning row dicts or an error string."""
    try:
        safe_sql = validate_readonly_sql(sql, max_limit=max_limit)
    except SQLSecurityError as exc:
        return f"SQL安全校验失败: {exc}"

    conn = sqlite3.connect(f"file:{pathlib.Path(db_path)}?mode=ro", uri=True, timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        cursor = conn.cursor()
        cursor.execute(safe_sql)
        return [dict(row) for row in cursor.fetchall()]
    except Exception as exc:
        return f"SQL执行错误: {exc}"
    finally:
        conn.close()


def compute_weighted_average(
    rows: list[dict[str, Any]],
    score_key: str = "score",
    weight_key: str = "weight",
) -> float:
    """Compute weighted average using case-insensitive key matching (avoids positional bugs)."""
    total_weighted = 0.0
    total_weight = 0.0
    score_k = score_key.lower()
    weight_k = weight_key.lower()

    for row in rows:
        lowered = {k.lower(): v for k, v in row.items()}
        if score_k not in lowered or weight_k not in lowered:
            raise KeyError(f"行数据缺少必需字段 '{score_key}' 或 '{weight_key}'")
        score = float(lowered[score_k])
        weight = float(lowered[weight_k])
        total_weighted += score * weight
        total_weight += weight

    if total_weight <= 0:
        raise ValueError("权重总和必须大于 0")
    return round(total_weighted / total_weight, 4)


def summarize_numeric_column(rows: list[dict[str, Any]], col_key: str) -> dict[str, float]:
    """Return exact count, sum, avg, min, max for a numeric column in Python."""
    key_l = col_key.lower()
    values: list[float] = []
    for row in rows:
        lowered = {k.lower(): v for k, v in row.items()}
        if key_l in lowered and lowered[key_l] is not None:
            values.append(float(lowered[key_l]))

    if not values:
        return {"count": 0, "sum": 0.0, "avg": 0.0, "min": 0.0, "max": 0.0}
    total = sum(values)
    return {
        "count": len(values),
        "sum": round(total, 4),
        "avg": round(total / len(values), 4),
        "min": round(min(values), 4),
        "max": round(max(values), 4),
    }
