"""
finguard/nl2sql/pre_query_analyzer.py — 查前语义分析器

职责：
  1. 理解用户问题的真实意图
  2. 对比数据库 schema，判断是否能回答
  3. 识别用户提到的实体是否在 schema 中存在
  4. 如不能回答，给出明确的拒识原因和澄清建议

为什么需要这个模块？
  - 当前 intent_classifier 只有关键词匹配，没有语义理解
  - LLM 生成 SQL 时容易"硬凑"（如 腾讯→web）
  - 需要在生成 SQL 之前就把关，而不是执行后才发现不对
"""
from __future__ import annotations

import json
import os
from typing import Any

from finguard.nl2sql.config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL

# ── 尝试导入 OpenAI ──
try:
    from openai import OpenAI
    OPENAI_OK = True
except ImportError:
    OPENAI_OK = False


class PreQueryAnalyzer:
    """
    查前语义分析器。

    在生成 SQL 之前，先用 LLM 分析：
    - 用户到底在问什么？
    - 数据库里有没有这些信息？
    - 如果没有，为什么？
    """

    def __init__(self):
        self.client = None
        if OPENAI_OK and LLM_API_KEY:
            self.client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)

    def analyze(self, question: str, schema_text: str) -> dict[str, Any]:
        """
        分析用户问题是否能在当前数据库中回答。

        Returns:
            {
                "can_answer": bool,       # 能否回答
                "reason": str,            # 判断原因
                "clarification": str,     # 不能回答时的澄清建议
                "intent_summary": str,    # 用户真实意图摘要
                "relevant_tables": list,  # 可能相关的表
                "missing_dimensions": list,  # 用户提到但数据库没有的维度
            }
        """
        if not self.client:
            return {
                "can_answer": True,  # 降级：无法分析时放行
                "reason": "分析器未初始化，放行到后续链路",
                "clarification": "",
                "intent_summary": question,
                "relevant_tables": [],
                "missing_dimensions": [],
            }

        system_prompt = """你是一位数据库语义分析专家。你的任务是判断用户的问题是否可以用提供的数据库表结构来回答。

【数据库表结构】
{schema}

【关键字段说明】（非常重要，避免误判）
- 所有表都有 `created_at TIMESTAMP` 字段，它是时间戳字段，支持按年月日查询（可用 strftime 函数）
- `channel` 字段取值：apple, android, web。用户提到"苹果渠道"即对应 channel='apple'，这是字段值匹配，不是字段缺失
- `status` 字段取值：pending, paid, shipped, completed, refunded
- 时间范围是否包含数据（如2026年是否已有数据）是执行层面的问题，不是 schema 层面的问题。只要时间字段存在，就判定为能回答

【分析规则】
1. 仔细阅读用户问题，提取其中提到的所有实体和维度（如公司名、时间、地区、业务线等）
2. 区分【字段名】和【字段值】：
   - 字段名：如 channel、created_at、amount。只要 schema 中存在该字段名，就判定为可用
   - 字段值：如 "苹果"、"apple"、"2024-11"，是对字段的查询条件，不是 schema 维度。字段值是否存在不影响"能否回答"的判断
3. 如果用户提到的【字段名】在数据库中确实不存在对应字段，必须判定为"无法回答"
4. 【重要】只判断 schema 是否有对应字段名，不判断数据是否存在、不判断字段值是否匹配。只要字段名存在，就判定为"能回答"（查询可能返回空结果，这也是有效回答）
5. 不要猜测、不要映射、不要硬凑。严格按 schema 判断

【输出格式】
必须返回严格的 JSON，不要任何解释文字：
{{
  "can_answer": true/false,
  "reason": "判断原因，说明为什么能或不能回答",
  "clarification": "如果不能回答，给用户的澄清建议，告诉用户数据库里实际有什么",
  "intent_summary": "用户问题的核心意图，用一句话概括",
  "relevant_tables": ["可能相关的表名"],
  "missing_dimensions": ["用户提到但数据库没有的维度"]
}}"""

        try:
            resp = self.client.chat.completions.create(
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt.format(schema=schema_text)},
                    {"role": "user", "content": f"用户问题：{question}"},
                ],
                temperature=0.0,
                max_tokens=512,
            )
            content = resp.choices[0].message.content.strip()

            # 尝试解析 JSON
            try:
                # 去除可能的 markdown 代码块
                content = content.replace("```json", "").replace("```", "").strip()
                result = json.loads(content)
                # 确保字段存在
                return {
                    "can_answer": result.get("can_answer", True),
                    "reason": result.get("reason", ""),
                    "clarification": result.get("clarification", ""),
                    "intent_summary": result.get("intent_summary", question),
                    "relevant_tables": result.get("relevant_tables", []),
                    "missing_dimensions": result.get("missing_dimensions", []),
                }
            except json.JSONDecodeError:
                # JSON 解析失败，降级放行
                return {
                    "can_answer": True,
                    "reason": f"分析结果解析失败，原始内容: {content[:100]}",
                    "clarification": "",
                    "intent_summary": question,
                    "relevant_tables": [],
                    "missing_dimensions": [],
                }

        except Exception as exc:
            # API 调用失败，降级放行
            return {
                "can_answer": True,
                "reason": f"分析器调用失败: {exc}",
                "clarification": "",
                "intent_summary": question,
                "relevant_tables": [],
                "missing_dimensions": [],
            }
