"""
关联匹配器：将交易流水与渠道账单按 transaction_id 关联。
- matched：匹配成功，写入 monthly_result
- unmatched_txn：交易流水有、渠道账单无（记录丢弃原因）
- unmatched_bill：渠道账单有、交易流水无（记录异常）
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path

logger = logging.getLogger(__name__)


def _get_db_path(db_path: str | None = None) -> str:
    if db_path:
        return db_path
    project_root = Path(__file__).resolve().parent.parent.parent
    return str(project_root / "data" / "monthly_settlement.db")


def run(month: str, db_path: str | None = None) -> dict:
    """
    执行指定月份的关联匹配。

    Args:
        month: 月份，格式 "YYYY-MM"
        db_path: 数据库路径，默认使用项目 data/monthly_settlement.db

    Returns:
        匹配结果字典，包含 matched/unmatched 统计和匹配率
    """
    db_path = _get_db_path(db_path)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    try:
        cursor = conn.cursor()

        # 1. 读取指定月份交易流水
        cursor.execute(
            "SELECT * FROM transaction_flow WHERE transaction_date LIKE ?",
            (f"{month}%",)
        )
        txn_rows = cursor.fetchall()
        txn_count = len(txn_rows)
        logger.info(f"[{month}] Transaction flow records: {txn_count}")

        # 2. 读取对应渠道账单
        cursor.execute(
            "SELECT * FROM channel_bill WHERE bill_date LIKE ?",
            (f"{month}%",)
        )
        bill_rows = cursor.fetchall()
        bill_count = len(bill_rows)
        logger.info(f"[{month}] Channel bill records: {bill_count}")

        # 3. 建立账单索引（按 transaction_id）
        bill_map = {}
        for row in bill_rows:
            bill_map[row["transaction_id"]] = row

        # 4. 关联匹配
        matched = []
        unmatched_txn = []
        matched_bill_ids = set()

        for txn in txn_rows:
            txn_id = txn["transaction_id"]
            bill = bill_map.get(txn_id)

            if bill:
                matched.append({"txn": txn, "bill": bill})
                matched_bill_ids.add(bill["transaction_id"])
            else:
                unmatched_txn.append(txn)

        # 5. 未匹配账单（渠道账单有，交易流水无）
        unmatched_bill = []
        for bill in bill_rows:
            if bill["transaction_id"] not in matched_bill_ids:
                unmatched_bill.append(bill)

        # 6. 匹配率统计
        match_rate_overall = len(matched) / txn_count if txn_count > 0 else 0.0

        channel_stats = {}
        for ch in ["apple", "google", "web", "android"]:
            ch_txn = [r for r in txn_rows if r["channel"] == ch]
            ch_matched = [m for m in matched if m["txn"]["channel"] == ch]
            ch_count = len(ch_txn)
            ch_matched_count = len(ch_matched)
            ch_rate = ch_matched_count / ch_count if ch_count > 0 else 0.0
            channel_stats[ch] = {
                "txn_count": ch_count,
                "matched_count": ch_matched_count,
                "match_rate": round(ch_rate, 4),
            }

        # 7. 写入 monthly_result（matched 数据）
        for m in matched:
            txn = m["txn"]
            bill = m["bill"]
            cursor.execute("""
                INSERT INTO monthly_result (
                    transaction_id, channel, product_id, currency, user_country,
                    site, amount, status, transaction_date,
                    bill_id, billing_amount, settlement_amount, tax, fee,
                    bill_date, bill_currency,
                    match_status, unmatched_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                txn["transaction_id"], txn["channel"], txn["product_id"], txn["currency"],
                txn["user_country"], txn["site"], txn["amount"], txn["status"], txn["transaction_date"],
                bill["bill_id"], bill["billing_amount"], bill["settlement_amount"], bill["tax"], bill["fee"],
                bill["bill_date"], bill["currency"],
                "matched", None
            ))

        # 8. 写入 unmatched_txn（记录为丢弃，但保留在 monthly_result 以便追踪）
        for txn in unmatched_txn:
            cursor.execute("""
                INSERT INTO monthly_result (
                    transaction_id, channel, product_id, currency, user_country,
                    site, amount, status, transaction_date,
                    match_status, unmatched_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                txn["transaction_id"], txn["channel"], txn["product_id"] or "UNKNOWN", txn["currency"],
                txn["user_country"], txn["site"], txn["amount"], txn["status"], txn["transaction_date"],
                "unmatched_txn", "渠道账单缺失"
            ))

        # 9. 写入 unmatched_bill（记录为异常）
        for bill in unmatched_bill:
            cursor.execute("""
                INSERT INTO monthly_result (
                    transaction_id, channel, product_id, currency, user_country, site, amount, status, transaction_date,
                    bill_id, billing_amount, settlement_amount, tax, fee,
                    bill_date, bill_currency,
                    match_status, unmatched_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                bill["transaction_id"], bill["channel"], "UNKNOWN", bill["currency"], "UNKNOWN", "UNKNOWN", 0, "UNKNOWN", bill["bill_date"],
                bill["bill_id"], bill["billing_amount"], bill["settlement_amount"], bill["tax"], bill["fee"],
                bill["bill_date"], bill["currency"],
                "unmatched_bill", "未匹配渠道账单异常"
            ))

        conn.commit()

        logger.info(f"[{month}] Matched: {len(matched)}, Unmatched txn: {len(unmatched_txn)}, Unmatched bill: {len(unmatched_bill)}")
        logger.info(f"[{month}] Overall match rate: {match_rate_overall:.2%}")

        return {
            "month": month,
            "txn_count": txn_count,
            "bill_count": bill_count,
            "matched_count": len(matched),
            "unmatched_txn_count": len(unmatched_txn),
            "unmatched_bill_count": len(unmatched_bill),
            "match_rate": round(match_rate_overall, 4),
            "channel_stats": channel_stats,
        }
    finally:
        conn.close()
