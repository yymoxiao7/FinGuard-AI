"""
finguard/monthly_settlement/anomaly_detector.py

异常汇总：新币种/新产品检测、匹配率下降检测、ML 异常汇总、新模式汇总。
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from finguard.monthly_settlement import pattern_detector


def _get_db_path(db_path: str | Path | None = None) -> Path:
    if db_path:
        return Path(db_path)
    return Path(__file__).resolve().parent.parent.parent / "data" / "monthly_settlement.db"


def run(month: str, db_path: str | Path | None = None, prev_month: str | None = None) -> dict[str, Any]:
    """
    汇总指定月份的异常。

    Returns:
        {"anomalies": list, "pattern_result": dict, "p0_count": int, "p1_count": int}
    """
    db_path = _get_db_path(db_path)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    anomalies = []

    # 1. 匹配率下降检测
    cursor.execute("""
        SELECT SUM(CASE WHEN match_status = 'matched' THEN 1 ELSE 0 END) as matched,
               COUNT(*) as total
        FROM monthly_result WHERE transaction_date LIKE ?
    """, (f"{month}%",))
    row = cursor.fetchone()
    match_rate = row["matched"] / row["total"] if row["total"] > 0 else 0.0

    if match_rate < 0.85:
        anomalies.append({
            "severity": "P0" if match_rate < 0.75 else "P1",
            "type": "匹配率下降",
            "detail": f"{month} 整体匹配率为 {match_rate:.2%}，低于阈值 85%",
            "action": "核查未匹配交易，排查渠道漏单或系统同步问题",
        })

    # 2. 未匹配账单异常
    cursor.execute("""
        SELECT COUNT(*) as cnt FROM monthly_result
        WHERE match_status = 'unmatched_bill' AND transaction_date LIKE ?
    """, (f"{month}%",))
    unmatched_bill = cursor.fetchone()["cnt"]
    if unmatched_bill > 0:
        anomalies.append({
            "severity": "P1",
            "type": "未匹配账单",
            "detail": f"{month} 有 {unmatched_bill} 笔渠道账单无法匹配到交易流水",
            "action": "核查渠道重复账单或内部数据缺失",
        })

    # 3. 规则异常：苹果 channel_fee <= 0
    cursor.execute("""
        SELECT COUNT(*) as cnt FROM monthly_result
        WHERE channel = 'apple' AND match_status = 'matched'
          AND (channel_fee IS NULL OR channel_fee <= 0)
          AND transaction_date LIKE ?
    """, (f"{month}%",))
    apple_fee_issue = cursor.fetchone()["cnt"]
    if apple_fee_issue > 0:
        anomalies.append({
            "severity": "P0",
            "type": "苹果渠道费缺失",
            "detail": f"{month} 有 {apple_fee_issue} 笔苹果交易渠道费为 0",
            "action": "立即核查苹果渠道费计算逻辑",
        })

    # 4. 高置信 ML 异常
    cursor.execute("""
        SELECT COUNT(*) as cnt FROM monthly_result
        WHERE match_status = 'matched' AND ml_anomaly_label = '高置信异常'
          AND transaction_date LIKE ?
    """, (f"{month}%",))
    ml_high = cursor.fetchone()["cnt"]
    if ml_high > 0:
        anomalies.append({
            "severity": "P1",
            "type": "ML高置信异常",
            "detail": f"{month} 有 {ml_high} 笔高置信 ML 异常交易",
            "action": "抽取 Top 异常交易进行人工复核",
        })

    # 5. 新模式发现
    pattern_result = pattern_detector.run(month, db_path)
    if pattern_result.get("new_patterns", 0) > 0:
        anomalies.append({
            "severity": "P2",
            "type": "新失败模式",
            "detail": f"{month} 发现 {pattern_result['new_patterns']} 种新的未匹配模式",
            "action": "分析新模式根因，补充规则或优化匹配逻辑",
        })

    p0_count = sum(1 for a in anomalies if a["severity"] == "P0")
    p1_count = sum(1 for a in anomalies if a["severity"] == "P1")

    conn.close()

    return {
        "anomalies": anomalies,
        "pattern_result": pattern_result,
        "p0_count": p0_count,
        "p1_count": p1_count,
    }
