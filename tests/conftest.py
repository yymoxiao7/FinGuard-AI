"""
Pytest 共享 fixtures。
"""

from __future__ import annotations

import pandas as pd
import pytest


@pytest.fixture
def exchange_rate_history() -> pd.DataFrame:
    """构造一段包含明显尖峰的汇率历史数据。"""
    dates = pd.date_range(end="2024-01-01", periods=60, freq="D")
    rates = [0.14 + i * 0.0001 for i in range(59)] + [0.18]
    return pd.DataFrame({"timestamp": dates, "rate": rates})


@pytest.fixture
def reconciliation_df() -> pd.DataFrame:
    """构造交叉对账输入 DataFrame。"""
    return pd.DataFrame(
        [
            {
                "amount_a": 100.0,
                "amount_b": 100.0,
                "channel": "ALIPAY",
                "currency": "CNY",
                "order_id_a": "ORD001",
                "order_id_b": "ORD001",
                "timestamp_a": "2026-07-10T10:00:00",
                "timestamp_b": "2026-07-10T10:00:01",
                "currency_a": "CNY",
                "currency_b": "CNY",
                "status_a": "SUCCESS",
                "status_b": "SUCCESS",
                "discrepancy_type": "MATCHED",
                "description": "精确匹配记录对",
                "biz_date": "2026-07-10",
            },
            {
                "amount_a": 100.0,
                "amount_b": 90.0,
                "channel": "APPLE_IAP",
                "currency": "USD",
                "order_id_a": "ORD002",
                "order_id_b": "ORD002X",
                "timestamp_a": "2026-07-10T11:00:00",
                "timestamp_b": "2026-07-10T11:00:00",
                "currency_a": "USD",
                "currency_b": "USD",
                "status_a": "SUCCESS",
                "status_b": "SUCCESS",
                "discrepancy_type": "MATCHED",
                "description": "精确匹配记录对",
                "biz_date": "2026-07-10",
            },
        ]
    )


@pytest.fixture
def report_integrity_df() -> pd.DataFrame:
    """构造报表完整性检测输入 DataFrame。"""
    return pd.DataFrame(
        {
            "order_id": [f"ORD{i:03d}" for i in range(100)],
            "amount": [100.0 + i for i in range(100)],
            "channel": ["ALIPAY"] * 50 + ["WECHAT"] * 50,
            "currency": ["CNY"] * 90 + ["USD"] * 10,
            "pay_time": pd.date_range(start="2026-07-01", periods=100, freq="h"),
            "device_id": [f"DEV{i:03d}" for i in range(100)],
        }
    )
