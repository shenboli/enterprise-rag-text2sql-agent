"""Read-only SQL validation guards to prevent destructive or multi-statement queries."""

from __future__ import annotations

import re

FORBIDDEN_KEYWORDS = re.compile(
    r"\b(DROP|DELETE|UPDATE|INSERT|ALTER|TRUNCATE|ATTACH|DETACH|PRAGMA|REPLACE|CREATE|VACUUM|REINDEX)\b",
    re.IGNORECASE,
)
HAS_LIMIT = re.compile(r"\bLIMIT\s+\d+\b", re.IGNORECASE)


class SQLSecurityError(ValueError):
    """Raised when a generated SQL query violates read-only policy."""


def validate_readonly_sql(sql: str, max_limit: int = 500) -> str:
    """Validate that SQL is a single SELECT/WITH query and enforce a row limit."""
    if not isinstance(sql, str) or not sql.strip():
        raise SQLSecurityError("SQL 语句不能为空")

    cleaned = sql.strip()
    # Strip trailing semicolon only; reject any internal semicolons (multi-statement injection).
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    if ";" in cleaned:
        raise SQLSecurityError("禁止包含多条 SQL 语句（不允许分号拼接）")

    # Remove SQL line/block comments before checking command prefix and keywords.
    no_comments = re.sub(r"--[^\n]*", " ", cleaned)
    no_comments = re.sub(r"/\*.*?\*/", " ", no_comments, flags=re.DOTALL).strip()

    if not re.match(r"^(SELECT|WITH)\b", no_comments, re.IGNORECASE):
        raise SQLSecurityError("仅允许执行 SELECT 或 WITH 只读查询")

    forbidden = FORBIDDEN_KEYWORDS.search(no_comments)
    if forbidden:
        raise SQLSecurityError(f"检测到禁止的 SQL 关键字: {forbidden.group(1).upper()}")

    if not HAS_LIMIT.search(no_comments):
        cleaned = f"SELECT * FROM ({cleaned}) AS _limited LIMIT {max_limit}"

    return cleaned
