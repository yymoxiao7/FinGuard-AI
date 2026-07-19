"""
finguard/monthly_settlement/calculator.py

财务计算：channel_fee、tax_amount、net_revenue、时间特征等。
"""
from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any


def _get_db_path(db_path: str | Path | None = None) -> Path:
    if db_path:
        return Path(db_path)
    return Path(__file__).resolve().parent.parent.parent / "data" / "monthly_settlement.db"


def run(month: str, db_path: str | Path | None = None) -> dict[str, Any]:
    """
    对 monthly_result 中 matched 记录进行财务计算。

    Returns:
        {"updated": int}
    """
    db_path = _get_db_path(db_path)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("""
        SELECT * FROM monthly_result
        WHERE match_status = 'matched' AND transaction_date LIKE ?
    """, (f"{month}%",))
    rows = cursor.fetchall()

    updated = 0
    for row in rows:
        channel = row["channel"]
        amount = row["amount"]
        billing_amount = row["billing_amount"] or amount
        settlement_amount = row["settlement_amount"] or amount
        tax = row["tax"] or 0
        fee = row["fee"] or 0

        # channel_fee 计算
        if channel == "apple":
            channel_fee = amount * 0.30
        elif channel == "google":
            channel_fee = amount * 0.15
        elif channel == "android":
            channel_fee = amount * 0.05
        else:
            channel_fee = 0.0

        # tax_amount：google 已含 tax 字段
        tax_amount = float(tax)

        # revenue_share_loss：账单金额与内部金额的差异
        revenue_share_loss = billing_amount - amount

        # net_revenue：按 settlement_amount 为准，扣减渠道费
        net_revenue = settlement_amount - channel_fee - tax_amount

        # 时间特征
        txn_date = row["transaction_date"]
        dt = datetime.strptime(txn_date, "%Y-%m-%d")
        day_of_week = dt.weekday()
        is_weekend = 1 if day_of_week >= 5 else 0

        # 产品名和部门
        product_id = row["product_id"] or "UNKNOWN"
        cursor.execute(
            "SELECT product_name, department FROM product_mapping WHERE product_id = ?",
            (product_id,),
        )
        pm = cursor.fetchone()
        product_name = pm["product_name"] if pm else product_id
        department = pm["department"] if pm else "未知部门"

        cursor.execute("""
            UPDATE monthly_result SET
                channel_fee = ?,
                tax_amount = ?,
                revenue_share_loss = ?,
                net_revenue = ?,
                product_name = ?,
                department = ?,
                day_of_week = ?,
                is_weekend = ?
            WHERE id = ?
        """, (
            channel_fee, tax_amount, revenue_share_loss, net_revenue,
            product_name, department, day_of_week, is_weekend, row["id"],
        ))
        updated += 1

    conn.commit()
    conn.close()

    return {"updated": updated}
