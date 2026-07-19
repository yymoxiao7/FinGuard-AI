"""
finguard/nl2sql/table_retrieval.py

基于关键词匹配，从 Schema Registry 中筛选相关表。
"""
from __future__ import annotations

from typing import Any


# 表级关键词映射
TABLE_KEYWORD_MAP: dict[str, list[str]] = {
    "revenue": ["收入", "营收", "销售收入", "revenue", "收入额", "进账", "流水"],
    "orders": ["订单", "下单", "order", "成交量", "订单量", "订单数"],
    "expenses": ["费用", "支出", "expense", "成本", "花费", "开销"],
}


def retrieve_tables(query: str, registry: dict[str, Any]) -> list[dict[str, Any]]:
    """
    根据用户问题中的关键词，筛选相关表。

    Returns:
        list of {"table": str, "reason": str}
    """
    query_lower = query.lower()
    matched = []

    for table_name in registry.get("tables", {}).keys():
        keywords = TABLE_KEYWORD_MAP.get(table_name, [])
        score = 0
        matched_keywords = []
        for kw in keywords:
            if kw.lower() in query_lower:
                score += 1
                matched_keywords.append(kw)

        # 强规则：问题中提到表的中文别名直接命中
        if score > 0:
            matched.append({
                "table": table_name,
                "score": score,
                "reason": f"命中关键词: {', '.join(matched_keywords)}",
            })

    # 如果没有命中任何表，返回全部表
    if not matched:
        return [
            {"table": t, "score": 0, "reason": "未命中特定关键词，返回所有表作为候选"}
            for t in registry.get("tables", {}).keys()
        ]

    matched.sort(key=lambda x: x["score"], reverse=True)
    return matched
