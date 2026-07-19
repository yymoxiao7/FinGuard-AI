"""
finguard/monthly_settlement/ml_detector.py

L2 ML 异常检测：双轨检测（规则 + Isolation Forest）。
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def _get_db_path(db_path: str | Path | None = None) -> Path:
    if db_path:
        return Path(db_path)
    return Path(__file__).resolve().parent.parent.parent / "data" / "monthly_settlement.db"


def run(month: str, db_path: str | Path | None = None) -> dict[str, Any]:
    """
    对指定月份 matched 记录执行 ML 异常检测。

    Returns:
        {"updated": int, "high_confidence": int, "low_confidence": int}
    """
    db_path = _get_db_path(db_path)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, amount, channel_fee, tax_amount, net_revenue, channel, day_of_week, is_weekend
        FROM monthly_result
        WHERE match_status = 'matched' AND transaction_date LIKE ?
    """, (f"{month}%",))
    rows = cursor.fetchall()

    if len(rows) < 10:
        conn.close()
        return {"updated": 0, "high_confidence": 0, "low_confidence": 0, "error": "样本太少"}

    df = pd.DataFrame([dict(row) for row in rows])

    # 规则层异常：苹果 channel_fee 必须 > 0
    df["rule_violation_count"] = 0
    df.loc[(df["channel"] == "apple") & (df["channel_fee"] <= 0), "rule_violation_count"] += 1

    # 业务规则特征
    df["apple_fee_abs_dev"] = np.where(
        df["channel"] == "apple",
        abs(df["channel_fee"] - df["amount"] * 0.30),
        0.0,
    )
    df["google_tax_abs_dev"] = np.where(
        (df["channel"] == "google") & (df["tax_amount"] <= 0),
        1.0,
        0.0,
    )

    # 特征工程
    feature_cols = [
        "amount", "channel_fee", "tax_amount", "net_revenue",
        "day_of_week", "is_weekend",
        "rule_violation_count", "apple_fee_abs_dev", "google_tax_abs_dev",
    ]

    X = df[feature_cols].fillna(0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Isolation Forest
    contamination = min(0.1, max(0.01, 10 / len(df)))
    model = IsolationForest(contamination=contamination, random_state=42)
    df["ml_is_anomaly"] = model.fit_predict(X_scaled)
    df["ml_anomaly_score"] = model.decision_function(X_scaled)

    # 标签
    def _label(row: pd.Series) -> str:
        if row["rule_violation_count"] > 0:
            return "规则异常"
        if row["ml_is_anomaly"] == -1:
            if row["ml_anomaly_score"] < -0.1:
                return "高置信异常"
            return "低置信异常"
        return "正常"

    df["ml_anomaly_label"] = df.apply(_label, axis=1)

    high_conf = (df["ml_anomaly_label"] == "高置信异常").sum()
    low_conf = (df["ml_anomaly_label"] == "低置信异常").sum()

    # 写回数据库
    updated = 0
    for _, row in df.iterrows():
        cursor.execute("""
            UPDATE monthly_result SET
                ml_anomaly_score = ?,
                ml_is_anomaly = ?,
                ml_anomaly_label = ?
            WHERE id = ?
        """, (
            float(row["ml_anomaly_score"]),
            int(row["ml_is_anomaly"]),
            row["ml_anomaly_label"],
            int(row["id"]),
        ))
        updated += 1

    conn.commit()
    conn.close()

    return {"updated": updated, "high_confidence": int(high_conf), "low_confidence": int(low_conf)}


def get_top_anomalies(month: str, db_path: str | Path | None = None, top_n: int = 10) -> list[dict[str, Any]]:
    """获取 Top N 异常交易。"""
    db_path = _get_db_path(db_path)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("""
        SELECT transaction_id, channel, amount, ml_anomaly_score, ml_anomaly_label
        FROM monthly_result
        WHERE match_status = 'matched' AND transaction_date LIKE ?
          AND ml_anomaly_label IN ('高置信异常', '规则异常')
        ORDER BY ml_anomaly_score ASC
        LIMIT ?
    """, (f"{month}%", top_n))

    results = []
    for row in cursor.fetchall():
        results.append({
            "transaction_id": row["transaction_id"],
            "channel": row["channel"],
            "amount_yuan": (row["amount"] or 0) / 100.0,
            "ml_anomaly_score": round(row["ml_anomaly_score"] or 0, 4),
            "ml_anomaly_label": row["ml_anomaly_label"],
        })

    conn.close()
    return results
