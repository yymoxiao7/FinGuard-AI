"""
finguard/router/result_interpreter.py

结果解读：把各模块输出转换为自然语言。
"""
from __future__ import annotations

from typing import Any


class ResultInterpreter:
    """结果解释器。"""

    def __init__(self, llm: Any | None = None) -> None:
        self.llm = llm

    def interpret_nl2sql(
        self,
        rows: list[dict[str, Any]],
        columns: list[str],
        question: str,
    ) -> str:
        """把 SQL 查询结果转换为自然语言。"""
        if not rows:
            return "查询执行成功，但没有返回数据。"

        # 单行单列直接回答
        if len(rows) == 1 and len(columns) == 1:
            value = rows[0].get(columns[0], "")
            return f"{self._format_value(value)}"

        # 单行多列
        if len(rows) == 1:
            parts = [f"{col}: {self._format_value(rows[0].get(col))}" for col in columns]
            return " | ".join(parts)

        # 多行多列
        lines = []
        for i, row in enumerate(rows[:10], start=1):
            parts = [f"{col}: {self._format_value(row.get(col))}" for col in columns]
            lines.append(f"{i}. " + " | ".join(parts))
        if len(rows) > 10:
            lines.append(f"... 共 {len(rows)} 条记录")
        return "\n".join(lines)

    def interpret_rag(self, answer: str, sources: list[str]) -> str:
        """包装 RAG 结果。"""
        if not sources:
            return answer
        source_text = "\n".join([f"- {s}" for s in sources[:5]])
        return f"{answer}\n\n参考来源：\n{source_text}"

    def interpret_monthly(self, report_path: str, summary: dict[str, Any]) -> str:
        """解读月结结果摘要。"""
        month = summary.get("month", "")
        total = summary.get("total_count", 0)
        p0 = summary.get("p0_count", 0)
        p1 = summary.get("p1_count", 0)
        return (
            f"{month} 月结报告已生成。\n"
            f"- 总交易笔数: {total}\n"
            f"- P0 异常: {p0} 条\n"
            f"- P1 异常: {p1} 条\n"
            f"- 报告路径: {report_path}"
        )

    @staticmethod
    def _format_value(value: Any) -> str:
        """数值格式化。"""
        if value is None:
            return "-"
        if isinstance(value, float):
            return f"{value:,.2f}"
        return str(value)
