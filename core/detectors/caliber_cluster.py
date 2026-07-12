"""
口径聚类检测器（对账场景）。

对匹配记录对中的金额比例进行聚类，自动发现常见口径模式。
支持 K-Means、DBSCAN、Rule 三种算法（配置化）。

输入 DataFrame 预期包含：
    amount_a, amount_b, channel, currency
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from core.detectors.base import BaseDetector
from core.models import AnomalyResult, Severity


class CaliberClusterDetector(BaseDetector):
    """
    发现对账双方金额之间的常见口径模式。

    支持算法：
        - rule: 规则识别已知模式（含税、手续费、苹果抽成）
        - kmeans: K-Means 聚类 log(ratio)
        - dbscan: DBSCAN 密度聚类
    """

    KNOWN_PATTERNS = {
        "tax_inclusive": 1.0 / 1.1,
        "tax_exclusive": 1.1,
        "fee_deducted": 0.98,
        "fee_added": 1.0 / 0.98,
        "apple_30pct": 0.7,
    }

    def __init__(
        self,
        amount_a_col: str = "amount_a",
        amount_b_col: str = "amount_b",
        channel_col: str = "channel",
        currency_col: str = "currency",
        algorithm: str = "kmeans",
        n_clusters: int = 5,
        tolerance: float = 0.02,
        min_samples: int = 5,
        eps: float = 0.05,
        min_cluster_size: int = 5,
    ) -> None:
        self.amount_a_col = amount_a_col
        self.amount_b_col = amount_b_col
        self.channel_col = channel_col
        self.currency_col = currency_col
        self.algorithm = algorithm.lower()
        self.n_clusters = n_clusters
        self.tolerance = tolerance
        self.min_samples = min_samples
        self.eps = eps
        self.min_cluster_size = min_cluster_size

    @property
    def name(self) -> str:
        return "CaliberClusterDetector"

    def detect(
        self,
        data: pd.DataFrame,
        context: dict[str, Any] | None = None,
    ) -> list[AnomalyResult]:
        if data.empty:
            return []

        required = {self.amount_a_col, self.amount_b_col}
        if not required.issubset(data.columns):
            return []

        df = data.copy()
        df[self.amount_a_col] = pd.to_numeric(df[self.amount_a_col], errors="coerce")
        df[self.amount_b_col] = pd.to_numeric(df[self.amount_b_col], errors="coerce")
        df = df[(df[self.amount_a_col] > 0) & (df[self.amount_b_col] > 0)]

        if len(df) < self.min_samples:
            return []

        df["ratio"] = df[self.amount_b_col] / df[self.amount_a_col]
        df = df[df["ratio"].notna() & np.isfinite(df["ratio"])]

        if self.algorithm == "rule":
            return self._detect_rule(df)
        elif self.algorithm == "kmeans":
            return self._detect_kmeans(df)
        elif self.algorithm == "dbscan":
            return self._detect_dbscan(df)
        else:
            logger = logging.getLogger(__name__)
            logger.warning(f"Unknown caliber algorithm: {self.algorithm}, fallback to rule")
            return self._detect_rule(df)

    def _detect_rule(self, df: pd.DataFrame) -> list[AnomalyResult]:
        """基于规则识别已知口径模式。"""
        alerts: list[AnomalyResult] = []
        for pattern_name, expected_ratio in self.KNOWN_PATTERNS.items():
            mask = abs(df["ratio"] - expected_ratio) <= self.tolerance
            count = int(mask.sum())
            if count >= self.min_samples:
                avg_ratio = float(df.loc[mask, "ratio"].mean())
                sample = df.loc[mask].head(3).to_dict(orient="records")
                alerts.append(
                    AnomalyResult(
                        detector_name=self.name,
                        anomaly_type="CALIBER_PATTERN",
                        severity=Severity.P2,
                        confidence=min(0.9, count / max(len(df), 1)),
                        description=(
                            f"发现口径模式: {pattern_name}，"
                            f"共 {count} 条记录，平均比例 {avg_ratio:.4f}"
                        ),
                        suggested_action="建议人工确认该口径模式，并在 CaliberAdapter 中注册",
                        score=float(count),
                        metadata={
                            "pattern": pattern_name,
                            "expected_ratio": expected_ratio,
                            "avg_ratio": avg_ratio,
                            "sample_count": count,
                            "algorithm": "rule",
                        },
                        affected_records=sample,
                    )
                )
        return alerts

    def _detect_kmeans(self, df: pd.DataFrame) -> list[AnomalyResult]:
        """使用 K-Means 聚类发现比例模式。"""
        from sklearn.cluster import KMeans

        ratios = df["ratio"].values.reshape(-1, 1)
        log_ratios = np.log(ratios)

        n_clusters = min(self.n_clusters, max(1, len(df) // self.min_cluster_size))
        if n_clusters < 2:
            return self._detect_rule(df)

        model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = model.fit_predict(log_ratios)
        df["cluster"] = labels

        alerts: list[AnomalyResult] = []
        for cluster_id in sorted(set(labels)):
            cluster_df = df[df["cluster"] == cluster_id]
            if len(cluster_df) < self.min_cluster_size:
                continue
            avg_ratio = float(cluster_df["ratio"].mean())
            # 尝试匹配已知模式
            pattern_name = self._match_known_pattern(avg_ratio)
            sample = cluster_df.head(3).to_dict(orient="records")
            alerts.append(
                AnomalyResult(
                    detector_name=self.name,
                    anomaly_type="CALIBER_PATTERN",
                    severity=Severity.P2,
                    confidence=min(0.9, len(cluster_df) / max(len(df), 1)),
                    description=(
                        f"K-Means 发现口径模式 (cluster={cluster_id}): "
                        f"{pattern_name or 'unknown'}，"
                        f"共 {len(cluster_df)} 条记录，平均比例 {avg_ratio:.4f}"
                    ),
                    suggested_action="建议人工确认该口径模式，并在 CaliberAdapter 中注册",
                    score=float(len(cluster_df)),
                    metadata={
                        "pattern": pattern_name or "unknown",
                        "avg_ratio": avg_ratio,
                        "sample_count": len(cluster_df),
                        "cluster_id": int(cluster_id),
                        "algorithm": "kmeans",
                    },
                    affected_records=sample,
                )
            )
        return alerts

    def _detect_dbscan(self, df: pd.DataFrame) -> list[AnomalyResult]:
        """使用 DBSCAN 密度聚类发现比例模式。"""
        from sklearn.cluster import DBSCAN

        ratios = df["ratio"].values.reshape(-1, 1)
        log_ratios = np.log(ratios)

        model = DBSCAN(eps=self.eps, min_samples=self.min_samples)
        labels = model.fit_predict(log_ratios)
        df["cluster"] = labels

        alerts: list[AnomalyResult] = []
        for cluster_id in sorted(set(labels)):
            if cluster_id == -1:  # 噪声点
                continue
            cluster_df = df[df["cluster"] == cluster_id]
            if len(cluster_df) < self.min_cluster_size:
                continue
            avg_ratio = float(cluster_df["ratio"].mean())
            pattern_name = self._match_known_pattern(avg_ratio)
            sample = cluster_df.head(3).to_dict(orient="records")
            alerts.append(
                AnomalyResult(
                    detector_name=self.name,
                    anomaly_type="CALIBER_PATTERN",
                    severity=Severity.P2,
                    confidence=min(0.9, len(cluster_df) / max(len(df), 1)),
                    description=(
                        f"DBSCAN 发现口径模式 (cluster={cluster_id}): "
                        f"{pattern_name or 'unknown'}，"
                        f"共 {len(cluster_df)} 条记录，平均比例 {avg_ratio:.4f}"
                    ),
                    suggested_action="建议人工确认该口径模式，并在 CaliberAdapter 中注册",
                    score=float(len(cluster_df)),
                    metadata={
                        "pattern": pattern_name or "unknown",
                        "avg_ratio": avg_ratio,
                        "sample_count": len(cluster_df),
                        "cluster_id": int(cluster_id),
                        "algorithm": "dbscan",
                    },
                    affected_records=sample,
                )
            )
        return alerts

    def _match_known_pattern(self, avg_ratio: float) -> str | None:
        """将平均比例匹配到已知模式。"""
        for pattern_name, expected_ratio in self.KNOWN_PATTERNS.items():
            if abs(avg_ratio - expected_ratio) <= self.tolerance:
                return pattern_name
        return None


import logging
