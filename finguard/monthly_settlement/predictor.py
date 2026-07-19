"""
finguard/monthly_settlement/predictor.py

L1 预测：基于历史数据预测本月关键指标区间。
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any


def _get_db_path(db_path: str | Path | None = None) -> Path:
    if db_path:
        return Path(db_path)
    return Path(__file__).resolve().parent.parent.parent / "data" / "monthly_settlement.db"


def predict(month: str, db_path: str | Path | None = None) -> dict[str, Any]:
    """
    根据前几个月的实际数据，预测本月指标区间。

    Returns:
        {
            "month": str,
            "count_range": [min, max],
            "amount_range": [min, max],
            "match_rate_expected": [min, max],
        }
    """
    db_path = _get_db_path(db_path)
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()

    # 获取历史月份（早于目标月）
    cursor.execute("""
        SELECT DISTINCT substr(transaction_date, 1, 7) as m FROM transaction_flow
        WHERE m < ? ORDER BY m
    """, (month,))
    hist_months = [r[0] for r in cursor.fetchall()]

    if len(hist_months) < 1:
        return {
            "month": month,
            "count_range": [1000, 3000],
            "amount_range": [10000000, 30000000],
            "match_rate_expected": [0.85, 0.95],
        }

    # 历史 counts
    cursor.execute("""
        SELECT substr(transaction_date, 1, 7) as m, COUNT(*) as cnt, SUM(amount) as amt
        FROM transaction_flow GROUP BY m HAVING m < ?
    """, (month,))
    rows = cursor.fetchall()

    counts = [r[1] for r in rows]
    amounts = [r[2] for r in rows]

    # 历史匹配率（已存在的 monthly_result 中 matched / total）
    cursor.execute("""
        SELECT substr(transaction_date, 1, 7) as m,
               SUM(CASE WHEN match_status = 'matched' THEN 1 ELSE 0 END) as matched,
               COUNT(*) as total
        FROM monthly_result GROUP BY m HAVING m < ?
    """, (month,))
    match_rows = cursor.fetchall()
    match_rates = [r[1] / r[2] if r[2] > 0 else 0.9 for r in match_rows]

    conn.close()

    def _range(values: list[float | int], margin: float = 0.1) -> list[float]:
        if not values:
            return [0, 1]
        avg = sum(values) / len(values)
        std = (sum((x - avg) ** 2 for x in values) / len(values)) ** 0.5
        return [max(0, avg - std - margin * avg), avg + std + margin * avg]

    return {
        "month": month,
        "count_range": _range(counts),
        "amount_range": _range(amounts),
        "match_rate_expected": _range(match_rates, margin=0.05),
    }


def compare(month: str, prediction: dict[str, Any], db_path: str | Path | None = None) -> dict[str, Any]:
    """
    比较实际值与预测区间。

    Returns:
        {"deviations": [{"metric", "actual", "expected_range", "status"}]}
    """
    db_path = _get_db_path(db_path)
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()

    cursor.execute("""
        SELECT COUNT(*), SUM(amount) FROM transaction_flow
        WHERE transaction_date LIKE ?
    """, (f"{month}%",))
    actual_count, actual_amount = cursor.fetchone()
    actual_count = actual_count or 0
    actual_amount = actual_amount or 0

    cursor.execute("""
        SELECT SUM(CASE WHEN match_status = 'matched' THEN 1 ELSE 0 END), COUNT(*)
        FROM monthly_result WHERE transaction_date LIKE ?
    """, (f"{month}%",))
    matched, total = cursor.fetchone()
    actual_match_rate = matched / total if total > 0 else 0.0

    conn.close()

    deviations = []

    def _check(metric: str, actual: float, expected: list[float]) -> dict[str, Any]:
        low, high = expected
        status = "正常"
        if actual < low:
            status = "低于预期"
        elif actual > high:
            status = "高于预期"
        return {
            "metric": metric,
            "actual": actual,
            "expected_range": [round(low, 2), round(high, 2)],
            "status": status,
        }

    deviations.append(_check("交易笔数", actual_count, prediction["count_range"]))
    deviations.append(_check("交易金额", actual_amount, prediction["amount_range"]))
    deviations.append(_check("匹配率", round(actual_match_rate, 4), prediction["match_rate_expected"]))

    return {"deviations": deviations}
