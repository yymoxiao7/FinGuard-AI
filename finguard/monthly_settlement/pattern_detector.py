"""
finguard/monthly_settlement/pattern_detector.py

L4 模式发现：对未匹配交易做 K-Means 聚类，发现新失败模式。
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def _get_db_path(db_path: str | Path | None = None) -> Path:
    if db_path:
        return Path(db_path)
    return Path(__file__).resolve().parent.parent.parent / "data" / "monthly_settlement.db"


def run(month: str, db_path: str | Path | None = None) -> dict[str, Any]:
    """
    对指定月份未匹配交易做聚类分析。

    Returns:
        {"new_patterns": int, "patterns": list}
    """
    db_path = _get_db_path(db_path)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, channel, amount, day_of_week, is_weekend, unmatched_reason
        FROM monthly_result
        WHERE match_status != 'matched' AND transaction_date LIKE ?
    """, (f"{month}%",))
    rows = cursor.fetchall()

    if len(rows) < 5:
        conn.close()
        return {"new_patterns": 0, "patterns": []}

    df = pd.DataFrame([dict(row) for row in rows])

    # 编码
    df["channel_enc"] = pd.Categorical(df["channel"]).codes
    X = df[["amount", "day_of_week", "is_weekend", "channel_enc"]].fillna(0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    n_clusters = min(3, len(X))
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto")
    df["cluster"] = model.fit_predict(X_scaled)

    patterns = []
    for cid in sorted(df["cluster"].unique()):
        cluster_df = df[df["cluster"] == cid]
        patterns.append({
            "cluster_id": int(cid),
            "transaction_count": int(len(cluster_df)),
            "description": (
                f"渠道以 {cluster_df['channel'].mode().values[0] if len(cluster_df) > 0 else '未知'} 为主，"
                f"金额均值 {(cluster_df['amount'].mean() or 0) / 100:.2f} 元，"
                f"未匹配原因: {cluster_df['unmatched_reason'].mode().values[0] if len(cluster_df) > 0 else '未知'}"
            ),
        })

    conn.close()

    return {"new_patterns": len(patterns), "patterns": patterns}
