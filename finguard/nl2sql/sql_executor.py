"""
finguard/nl2sql/sql_executor.py

SQL 执行器。
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any


class SQLExecutor:
    """SQLite SQL 执行器。"""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)

    def execute(self, sql: str) -> dict[str, Any]:
        """
        执行 SQL 并返回结果。

        Returns:
            {"success": bool, "columns": list, "rows": list, "error": str}
        """
        if not self.db_path.exists():
            return {"success": False, "columns": [], "rows": [], "error": f"数据库不存在: {self.db_path}"}

        try:
            conn = sqlite3.connect(str(self.db_path))
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute(sql)

            rows = cursor.fetchall()
            columns = [description[0] for description in cursor.description] if cursor.description else []
            data = [dict(row) for row in rows]

            conn.close()
            return {"success": True, "columns": columns, "rows": data, "error": ""}
        except Exception as exc:
            return {"success": False, "columns": [], "rows": [], "error": str(exc)}
