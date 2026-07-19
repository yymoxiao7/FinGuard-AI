"""
finguard/monthly_settlement/reconciler.py

核对层：多项财务核对。
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any


def _get_db_path(db_path: str | Path | None = None) -> Path:
    if db_path:
        return Path(db_path)
    return Path(__file__).resolve().parent.parent.parent / "data" / "monthly_settlement.db"


def run(month: str, db_path: str | Path | None = None, prev_month: str | None = None) -> dict[str, Any]:
    """
    执行指定月份的核对。

    Returns:
        {"checks": [{"name", "passed", "detail", "severity"}]}
    """
    db_path = _get_db_path(db_path)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    checks = []

    # 核对1: 原始流水 vs 已处理
    cursor.execute("""
        SELECT COUNT(*) as txn_cnt FROM transaction_flow WHERE transaction_date LIKE ?
    """, (f"{month}%",))
    txn_cnt = cursor.fetchone()["txn_cnt"]

    cursor.execute("""
        SELECT COUNT(*) as result_cnt FROM monthly_result WHERE transaction_date LIKE ?
    """, (f"{month}%",))
    result_cnt = cursor.fetchone()["result_cnt"]

    passed = txn_cnt == result_cnt
    checks.append({
        "name": "原始流水完整性核对",
        "passed": passed,
        "detail": f"原始流水 {txn_cnt} 条，monthly_result {result_cnt} 条",
        "severity": "P0" if not passed else "OK",
    })

    # 核对2: matched 净收入守恒
    cursor.execute("""
        SELECT SUM(net_revenue) as net, SUM(settlement_amount - channel_fee - tax_amount) as expected
        FROM monthly_result
        WHERE match_status = 'matched' AND transaction_date LIKE ?
    """, (f"{month}%",))
    row = cursor.fetchone()
    net = row["net"] or 0
    expected = row["expected"] or 0
    diff = abs(net - expected)
    passed = diff < 1
    checks.append({
        "name": "净收入计算核对",
        "passed": passed,
        "detail": f"net_revenue={net:.2f}, expected={expected:.2f}, diff={diff:.2f}",
        "severity": "P0" if not passed else "OK",
    })

    # 核对3: 月结 vs 渠道账单汇总
    cursor.execute("""
        SELECT SUM(settlement_amount) as result_total FROM monthly_result
        WHERE match_status = 'matched' AND transaction_date LIKE ?
    """, (f"{month}%",))
    result_total = cursor.fetchone()["result_total"] or 0

    cursor.execute("""
        SELECT SUM(settlement_amount) as bill_total FROM channel_bill WHERE bill_date LIKE ?
    """, (f"{month}%",))
    bill_total = cursor.fetchone()["bill_total"] or 0

    diff = abs(result_total - bill_total)
    passed = diff < 1
    checks.append({
        "name": "月结与账单汇总核对",
        "passed": passed,
        "detail": f"月结合计 {result_total:.2f}，账单合计 {bill_total:.2f}，差异 {diff:.2f}",
        "severity": "P0" if not passed else "OK",
    })

    # 核对4: 环比核对（与上月比）
    if prev_month:
        cursor.execute("""
            SELECT SUM(net_revenue) as prev_net FROM monthly_result
            WHERE match_status = 'matched' AND transaction_date LIKE ?
        """, (f"{prev_month}%",))
        prev_net = cursor.fetchone()["prev_net"] or 1
        current_net = net if net else 1
        ratio = current_net / prev_net
        passed = 0.5 < ratio < 2.0
        checks.append({
            "name": "环比波动核对",
            "passed": passed,
            "detail": f"{month} 净收入 {current_net:.2f}，上月 {prev_net:.2f}，环比 {ratio:.2%}",
            "severity": "P1" if not passed else "OK",
        })

    # 核对5: ML 异常交易占比
    cursor.execute("""
        SELECT COUNT(*) as cnt FROM monthly_result
        WHERE match_status = 'matched' AND ml_anomaly_label IN ('高置信异常', '规则异常')
          AND transaction_date LIKE ?
    """, (f"{month}%",))
    anomaly_cnt = cursor.fetchone()["cnt"]

    cursor.execute("""
        SELECT COUNT(*) as total FROM monthly_result
        WHERE match_status = 'matched' AND transaction_date LIKE ?
    """, (f"{month}%",))
    total = cursor.fetchone()["total"]
    pct = anomaly_cnt / total if total > 0 else 0
    passed = pct < 0.05
    checks.append({
        "name": "ML 异常交易占比核对",
        "passed": passed,
        "detail": f"异常交易 {anomaly_cnt}/{total}，占比 {pct:.2%}",
        "severity": "P1" if not passed else "OK",
    })

    # 核对6: ML 异常金额占比
    cursor.execute("""
        SELECT SUM(amount) as anomaly_amount FROM monthly_result
        WHERE match_status = 'matched' AND ml_anomaly_label IN ('高置信异常', '规则异常')
          AND transaction_date LIKE ?
    """, (f"{month}%",))
    anomaly_amount = cursor.fetchone()["anomaly_amount"] or 0

    cursor.execute("""
        SELECT SUM(amount) as total_amount FROM monthly_result
        WHERE match_status = 'matched' AND transaction_date LIKE ?
    """, (f"{month}%",))
    total_amount = cursor.fetchone()["total_amount"] or 1
    amount_pct = anomaly_amount / total_amount
    passed = amount_pct < 0.1
    checks.append({
        "name": "ML 异常金额占比核对",
        "passed": passed,
        "detail": f"异常金额 {anomaly_amount:.2f}/{total_amount:.2f}，占比 {amount_pct:.2%}",
        "severity": "P1" if not passed else "OK",
    })

    # 核对7: 新模式检测
    from finguard.monthly_settlement import pattern_detector
    pattern_result = pattern_detector.run(month, db_path)
    passed = pattern_result.get("new_patterns", 0) == 0
    checks.append({
        "name": "新模式检测",
        "passed": passed,
        "detail": f"发现 {pattern_result.get('new_patterns', 0)} 种新模式",
        "severity": "P2" if not passed else "OK",
    })

    conn.close()

    return {"checks": checks}
