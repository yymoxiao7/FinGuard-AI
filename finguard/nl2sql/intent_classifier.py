"""
intent_classifier.py — Step 1: 意图识别（简化规则版）

手写规则，不上模型。
输出 intent = 'nl2sql' | 'rag' | 'mixed' | 'monthly'
"""
from __future__ import annotations

import re

# ── 关键词词典 ──
SQL_KEYWORDS = {
    "多少", "总量", "占比", "排名", "同比", "环比",
    "查询", "统计", "汇总", "合计", "平均", "最大", "最小",
    "数", "金额", "笔数", "个数", "总数", "列表",
    "按", "分组", "按月", "按渠道", "按类型",
    "有多少", "多少钱",
    "哪个", "几岁", "几号",
}

RAG_KEYWORDS = {
    "问题", "异常", "风险", "趋势", "为什么", "怎么样",
    "情况", "分析", "原因", "建议", "说明", "解释",
    "总结", "概述", "描述", "怎么看",
}

MIXED_KEYWORDS = {
    "分析", "情况", "趋势", "怎么样",
}

MONTHLY_KEYWORDS = {
    "月结", "月度结算", "月度报告", "月报", "monthly report",
    "月结报告", "结算报告", "月度对账", "月度核对",
    "生成本月报告", "生成本月月结", "跑月结", "跑月度",
    "月度报表", "结算报表",
}

GENERAL_KEYWORDS = {
    "你好", "hello", "hi",
    "日期", "时间", "现在", "今天", "几点", "星期几",
    "帮助", "help", "怎么用", "功能", "能做什么",
    "谢谢", "再见", "bye",
    "是谁", "你是谁", "你叫什么", "介绍", "about",
}


def classify_intent(query: str) -> str:
    """
    基于关键词规则判断用户意图。

    Returns:
        'nl2sql'  — 明确的数据查询意图
        'rag'     — 分析/报告/解释意图
        'mixed'   — 混合意图，建议先 NL2SQL 再 RAG 补充
        'monthly' — 月结报告生成意图
        'general' — 通用对话（问候、时间、帮助等非业务问题）
    """
    q = query.lower()

    # 最高优先级：通用对话拦截（问候、时间、帮助等）
    for kw in GENERAL_KEYWORDS:
        if kw in q:
            # 但如果同时命中很强的业务关键词，优先业务
            sql_score = 0
            rag_score = 0
            for skw in SQL_KEYWORDS:
                if skw in q:
                    sql_score += 1
            for rkw in RAG_KEYWORDS:
                if rkw in q:
                    rag_score += 1
            if sql_score >= 2 or rag_score >= 2:
                break  # 业务意图更强，不走 general
            return "general"

    # 第二优先级：月结关键词拦截
    for kw in MONTHLY_KEYWORDS:
        if kw in q:
            return "monthly"

    sql_score = 0
    rag_score = 0

    for kw in SQL_KEYWORDS:
        if kw in q:
            sql_score += 1

    for kw in RAG_KEYWORDS:
        if kw in q:
            rag_score += 1

    # 如果同时命中两类关键词 → mixed
    if sql_score > 0 and rag_score > 0:
        # 但如果 SQL 意图明显更强（关键词更多且更聚焦）
        if sql_score >= rag_score * 2:
            return "nl2sql"
        if rag_score >= sql_score * 2:
            return "rag"
        return "mixed"

    if sql_score > 0:
        return "nl2sql"
    if rag_score > 0:
        return "rag"

    # 兜底：包含明确月份格式 + "报告" → monthly
    if re.search(r'\d{4}[-年]\d{1,2}', q) and ("报告" in q or "月结" in q):
        return "monthly"

    # 兜底：包含数字/金额相关 → nl2sql，否则 general（不再默认 rag）
    if re.search(r'\d+|[百千万亿]|元|金额|收入|订单|费用', q):
        return "nl2sql"

    return "general"
