"""
finguard/monthly_settlement/data_generator.py

月结模拟数据生成器。
生成 3 个月（2024-10/11/12）的交易流水和渠道账单，并注入少量异常。
"""
from __future__ import annotations

import random
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any


CHANNELS = ["apple", "google", "web", "android"]
CURRENCIES = ["CNY", "USD", "EUR"]
PRODUCTS = ["PROD-01", "PROD-02", "PROD-03"]
COUNTRIES = ["CN", "US", "EU"]
SITES = ["site-CN", "site-US", "site-EU"]


def _random_date(start: datetime, days: int) -> datetime:
    return start + timedelta(days=random.randint(0, days - 1))


def _init_db(db_path: str | Path) -> None:
    """初始化月结数据库表结构。"""
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()

    cursor.executescript("""
        DROP TABLE IF EXISTS transaction_flow;
        DROP TABLE IF EXISTS channel_bill;
        DROP TABLE IF EXISTS product_mapping;
        DROP TABLE IF EXISTS monthly_result;

        CREATE TABLE transaction_flow (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            transaction_id TEXT UNIQUE,
            channel TEXT,
            product_id TEXT,
            currency TEXT,
            user_country TEXT,
            site TEXT,
            amount INTEGER,
            status TEXT,
            transaction_date TEXT,
            is_injected_anomaly INTEGER DEFAULT 0,
            injected_anomaly_type TEXT DEFAULT NULL
        );

        CREATE TABLE channel_bill (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            bill_id TEXT UNIQUE,
            channel TEXT,
            transaction_id TEXT,
            billing_amount INTEGER,
            settlement_amount INTEGER,
            tax INTEGER,
            fee INTEGER,
            bill_date TEXT,
            currency TEXT
        );

        CREATE TABLE product_mapping (
            product_id TEXT PRIMARY KEY,
            product_name TEXT,
            department TEXT
        );

        CREATE TABLE monthly_result (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            transaction_id TEXT,
            channel TEXT,
            product_id TEXT,
            currency TEXT,
            user_country TEXT,
            site TEXT,
            amount INTEGER,
            status TEXT,
            transaction_date TEXT,
            bill_id TEXT,
            billing_amount INTEGER,
            settlement_amount INTEGER,
            tax INTEGER,
            fee INTEGER,
            bill_date TEXT,
            bill_currency TEXT,
            channel_fee REAL,
            tax_amount REAL,
            revenue_share_loss REAL,
            net_revenue REAL,
            product_name TEXT,
            department TEXT,
            day_of_week INTEGER,
            is_weekend INTEGER,
            ml_anomaly_score REAL,
            ml_is_anomaly INTEGER,
            ml_anomaly_label TEXT,
            match_status TEXT,
            unmatched_reason TEXT
        );
    """)

    # 产品映射
    for pid, name, dept in [
        ("PROD-01", "游戏A", "游戏事业部"),
        ("PROD-02", "订阅服务", "平台事业部"),
        ("PROD-03", "虚拟商品", "电商事业部"),
    ]:
        cursor.execute(
            "INSERT INTO product_mapping VALUES (?, ?, ?)",
            (pid, name, dept),
        )

    conn.commit()
    conn.close()


def generate_month(db_path: str | Path, month: str, txn_count: int = 2000, anomaly_rate: float = 0.03) -> dict[str, Any]:
    """
    生成指定月份的模拟数据。

    Args:
        db_path: 数据库路径
        month: 月份 "YYYY-MM"
        txn_count: 交易流水数量
        anomaly_rate: 异常注入比例

    Returns:
        {"txn_count": int, "bill_count": int, "anomaly_count": int}
    """
    conn = sqlite3.connect(str(db_path))
    cursor = conn.cursor()

    start_date = datetime.strptime(f"{month}-01", "%Y-%m-%d")
    days_in_month = (start_date.replace(month=start_date.month % 12 + 1, day=1) - timedelta(days=1)).day

    txn_records = []
    bill_records = []
    anomaly_count = 0

    for i in range(txn_count):
        txn_id = f"TXN-{month}-{i:06d}"
        channel = random.choice(CHANNELS)
        product_id = random.choice(PRODUCTS)
        currency = random.choice(CURRENCIES)
        country = random.choice(COUNTRIES)
        site = random.choice(SITES)

        # 金额：100 ~ 100000 分
        amount = random.randint(100, 100000)

        # 注入异常：11、12 月部分交易金额异常放大
        is_anomaly = 0
        anomaly_type = None
        if month in ("2024-11", "2024-12") and random.random() < anomaly_rate:
            amount = amount * random.randint(5, 20)
            is_anomaly = 1
            anomaly_type = "amount_spike"
            anomaly_count += 1

        txn_date = _random_date(start_date, days_in_month).strftime("%Y-%m-%d")
        status = random.choice(["completed", "completed", "completed", "refunded"])

        txn_records.append((
            txn_id, channel, product_id, currency, country, site, amount, status, txn_date,
            is_anomaly, anomaly_type,
        ))

        # 生成对应账单（90% 有账单）
        if random.random() < 0.9:
            bill_id = f"BILL-{month}-{i:06d}"
            billing_amount = amount

            # 渠道手续费规则
            fee_rate = 0.0
            if channel == "apple":
                fee_rate = 0.30
            elif channel == "google":
                fee_rate = 0.15
            elif channel == "android":
                fee_rate = 0.05

            fee = int(amount * fee_rate)
            tax = int((amount - fee) * 0.06) if channel == "google" else 0
            settlement_amount = amount - fee - tax
            bill_date = txn_date

            # 账单币种可能与交易币种不同
            bill_currency = currency

            bill_records.append((
                bill_id, channel, txn_id, billing_amount, settlement_amount, tax, fee,
                bill_date, bill_currency,
            ))

    cursor.executemany("""
        INSERT INTO transaction_flow (
            transaction_id, channel, product_id, currency, user_country, site,
            amount, status, transaction_date, is_injected_anomaly, injected_anomaly_type
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, txn_records)

    cursor.executemany("""
        INSERT INTO channel_bill (
            bill_id, channel, transaction_id, billing_amount, settlement_amount,
            tax, fee, bill_date, currency
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, bill_records)

    conn.commit()
    conn.close()

    return {
        "txn_count": len(txn_records),
        "bill_count": len(bill_records),
        "anomaly_count": anomaly_count,
    }


def generate_all(db_path: str | Path | None = None, force: bool = False) -> dict[str, Any]:
    """
    生成完整演示数据。

    Args:
        db_path: 数据库路径，默认 data/monthly_settlement.db
        force: 是否强制重新生成
    """
    if db_path is None:
        db_path = Path(__file__).resolve().parent.parent.parent / "data" / "monthly_settlement.db"
    db_path = Path(db_path)

    if db_path.exists() and not force:
        return {"status": "skipped", "db_path": str(db_path)}

    _init_db(db_path)

    results = {}
    for month in ["2024-10", "2024-11", "2024-12"]:
        results[month] = generate_month(db_path, month)

    return {"status": "generated", "db_path": str(db_path), "details": results}


if __name__ == "__main__":
    result = generate_all(force=True)
    print(result)
