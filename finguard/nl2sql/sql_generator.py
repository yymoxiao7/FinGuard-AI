"""
finguard/nl2sql/sql_generator.py

基于 LLM 将自然语言问题转换为 SQL。
"""
from __future__ import annotations

import json
import logging
from typing import Any

from finguard.nl2sql.config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """你是一位专业的 SQL 工程师，擅长根据用户问题和数据库 Schema 生成 SQLite SQL。

【重要规则】
1. 只返回 SQL 语句，不要任何解释
2. Schema 中 amount 字段单位是【分】，查询时必须除以 100 转换为【元】
3. created_at 是时间戳（秒），支持 strftime('%Y-%m', datetime(created_at, 'unixepoch')) 等函数
4. 只能使用 SELECT 查询，禁止 DROP/DELETE/UPDATE/INSERT/ALTER/TRUNCATE
5. 表名和字段名必须严格来自 Schema，不要编造
6. 如果问题涉及"占比"，返回分组值和占比百分比
7. channel 字段值：apple=苹果, android=安卓, web=网页
8. status 字段值：settled=已结算, pending=待结算, paid=已支付 等

【输出格式】
必须返回严格的 JSON：
{{
  "sql": "SELECT ...",
  "explanation": "查询意图说明"
}}
"""


def _get_llm_client() -> Any | None:
    """初始化 LLM 客户端。"""
    if not LLM_API_KEY:
        return None
    try:
        import openai
        return openai.OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
    except Exception as exc:
        logger.warning(f"LLM client init failed: {exc}")
        return None


def _mock_generate(question: str, schema_text: str) -> dict[str, Any]:
    """Mock SQL 生成：基于关键词规则返回简单 SQL。"""
    q = question.lower()

    # 收入相关
    if any(kw in q for kw in ["收入", "营收", "revenue"]):
        if "占比" in q:
            return {
                "sql": "SELECT channel, SUM(amount) / 100.0 as total_yuan, ROUND(SUM(amount) * 100.0 / (SELECT SUM(amount) FROM revenue WHERE status = 'settled'), 2) as pct FROM revenue WHERE status = 'settled' GROUP BY channel",
                "explanation": "各渠道收入及占比",
            }
        if "苹果" in q:
            return {
                "sql": "SELECT SUM(amount) / 100.0 as total_yuan FROM revenue WHERE channel = 'apple' AND status = 'settled'",
                "explanation": "苹果渠道总收入",
            }
        return {
            "sql": "SELECT SUM(amount) / 100.0 as total_yuan FROM revenue WHERE status = 'settled'",
            "explanation": "总收入",
        }

    # 订单相关
    if any(kw in q for kw in ["订单", "order"]):
        if "最多" in q or "哪个" in q:
            return {
                "sql": "SELECT channel, COUNT(*) as order_count FROM orders GROUP BY channel ORDER BY order_count DESC LIMIT 1",
                "explanation": "订单量最多的渠道",
            }
        return {
            "sql": "SELECT COUNT(*) as order_count FROM orders",
            "explanation": "总订单数",
        }

    # 费用相关
    if any(kw in q for kw in ["费用", "支出", "expense"]):
        return {
            "sql": "SELECT type, SUM(amount) / 100.0 as total_yuan FROM expenses GROUP BY type",
            "explanation": "各类型费用汇总",
        }

    # 兜底
    return {
        "sql": "SELECT COUNT(*) as cnt FROM revenue",
        "explanation": "默认统计收入表记录数",
    }


def generate_sql(question: str, schema_text: str, tables: list[dict[str, Any]]) -> dict[str, Any]:
    """
    生成 SQL。

    Returns:
        {"success": bool, "sql": str, "explanation": str, "error": str}
    """
    client = _get_llm_client()

    if client is None:
        logger.info("LLM API key not set, using mock SQL generator")
        result = _mock_generate(question, schema_text)
        return {"success": True, **result, "error": ""}

    # 只把相关表的 schema 发给 LLM，减少 token
    prompt = f"""【数据库 Schema】
{schema_text}

【用户问题】
{question}

请生成 SQL 查询。"""

    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_tokens=1024,
        )
        content = response.choices[0].message.content.strip()
        content = content.replace("```json", "").replace("```", "").strip()
        result = json.loads(content)
        return {
            "success": True,
            "sql": result.get("sql", ""),
            "explanation": result.get("explanation", ""),
            "error": "",
        }
    except json.JSONDecodeError as exc:
        logger.warning(f"Failed to parse LLM SQL response: {exc}")
        return {"success": False, "sql": "", "explanation": "", "error": f"JSON解析失败: {exc}"}
    except Exception as exc:
        logger.warning(f"LLM SQL generation failed: {exc}, fallback to mock")
        result = _mock_generate(question, schema_text)
        return {"success": True, **result, "error": f"LLM失败已降级: {exc}"}
