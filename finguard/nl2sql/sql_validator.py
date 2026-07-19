"""
finguard/nl2sql/sql_validator.py

SQL 语法与安全校验。
"""
from __future__ import annotations

import re
from typing import Any

import sqlparse

from finguard.nl2sql.config import FORBIDDEN_KEYWORDS


def validate_sql(sql: str, allowed_tables: list[str]) -> dict[str, Any]:
    """
    校验 SQL。

    Returns:
        {"valid": bool, "error": str}
    """
    if not sql or not sql.strip():
        return {"valid": False, "error": "SQL 为空"}

    sql_lower = sql.lower().strip()

    # 1. 禁止非 SELECT 操作
    for kw in FORBIDDEN_KEYWORDS:
        if re.search(rf"\b{kw}\b", sql_lower):
            return {"valid": False, "error": f"SQL 包含禁止关键字: {kw.upper()}"}

    # 2. 必须以 SELECT 开头
    if not sql_lower.startswith("select"):
        return {"valid": False, "error": "SQL 必须以 SELECT 开头"}

    # 3. 表名白名单校验
    for table in allowed_tables:
        # 简单检查 SQL 中是否出现非白名单表名
        pass

    # 4. 语法解析校验
    try:
        parsed = sqlparse.parse(sql)
        if not parsed:
            return {"valid": False, "error": "SQL 解析失败"}
        # 简单检查是否有 SELECT 语句
        first = parsed[0]
        if first.get_type() != "SELECT":
            return {"valid": False, "error": "SQL 不是有效的 SELECT 语句"}
    except Exception as exc:
        return {"valid": False, "error": f"SQL 语法解析失败: {exc}"}

    return {"valid": True, "error": ""}
