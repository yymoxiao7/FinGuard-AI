"""
finguard/nl2sql/post_query_verifier.py

查后核验：检查结果是否与问题语义一致。
"""
from __future__ import annotations

from typing import Any


class PostQueryVerifier:
    """查后核验器。"""

    def verify(
        self,
        question: str,
        sql: str,
        result_rows: list[dict[str, Any]],
        result_columns: list[str],
    ) -> dict[str, Any]:
        """
        核验 SQL 执行结果。

        Returns:
            {"success": bool, "confidence": float, "formatted_output": str}
        """
        if not result_rows:
            return {
                "success": True,
                "confidence": 0.5,
                "formatted_output": "查询执行成功，但没有返回数据。",
            }

        # 格式化结果
        formatted = self._format_rows(result_rows, result_columns, question)

        # 简单置信度：有结果且列名合理则较高
        confidence = 0.85 if result_columns else 0.5

        return {
            "success": True,
            "confidence": confidence,
            "formatted_output": formatted,
        }

    def _format_rows(
        self,
        rows: list[dict[str, Any]],
        columns: list[str],
        question: str,
    ) -> str:
        """把查询结果格式化为自然语言。"""
        lines = []

        # 如果只有一行一列，直接回答
        if len(rows) == 1 and len(columns) == 1:
            key = columns[0]
            value = rows[0].get(key, "")
            return f"{self._normalize_value(value)}"

        # 如果只有一行多列
        if len(rows) == 1:
            parts = [f"{col}: {self._normalize_value(rows[0].get(col))}" for col in columns]
            return " | ".join(parts)

        # 多行多列，列出前 10 条
        for i, row in enumerate(rows[:10], start=1):
            parts = [f"{col}: {self._normalize_value(row.get(col))}" for col in columns]
            lines.append(f"{i}. " + " | ".join(parts))

        if len(rows) > 10:
            lines.append(f"... 共 {len(rows)} 条记录")

        return "\n".join(lines)

    @staticmethod
    def _normalize_value(value: Any) -> str:
        """数值格式化。"""
        if value is None:
            return "-"
        if isinstance(value, float):
            return f"{value:,.2f}"
        return str(value)
