"""
Isolation Forest 单条记录异常检测器。

用孤立森林检测未知模式异常，并用业务规则（金额范围 + 重点时段）作为补充。
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import LabelEncoder

from core.detectors.base import BaseDetector
from core.models import AnomalyResult, Severity


class IsolationForestDetector(BaseDetector):
    """单条记录异常检测器。"""

    def __init__(
        self,
        features: tuple[str, ...] = ("amount", "hour", "channel_enc"),
        contamination: float = 0.01,
        top_n: int = 10,
        significance_threshold: float = 0.75,
        amount_range_multiplier: float = 5.0,
        amount_min_multiplier: float = 0.5,
        severity_hours: tuple[int, ...] = (2, 3, 4),
    ) -> None:
        self.features = features
        self.contamination = contamination
        self.top_n = top_n
        self.significance_threshold = significance_threshold
        self.amount_range_multiplier = amount_range_multiplier
        self.amount_min_multiplier = amount_min_multiplier
        self.severity_hours = set(severity_hours)

    @property
    def name(self) -> str:
        return "IsolationForestDetector"

    def detect(
        self,
        data: pd.DataFrame,
        context: dict[str, Any] | None = None,
    ) -> list[AnomalyResult]:
        if data.empty:
            return []

        baseline = self._get_baseline(context)
        if baseline is None:
            return []

        training_samples = baseline.get("training_sample", [])
        if len(training_samples) < 100:
            return []

        amount_stats = baseline.get("amount_stats", {})
        train_min = amount_stats.get("min", 0) or 0
        train_max = amount_stats.get("max", 0) or 0

        fit_stats = {
            "amount_mean": amount_stats.get("mean"),
            "amount_std": amount_stats.get("std") or 1.0,
            "amount_max": train_max,
            "amount_min": train_min,
        }

        train_df = pd.DataFrame(training_samples)
        train_features = self._extract_features(train_df, fit_stats)
        if train_features.empty:
            return []

        today_features = self._extract_features(data, fit_stats)
        if today_features.empty:
            return []

        alerts: list[AnomalyResult] = []
        rule_order_ids: set[str] = set()

        # 业务规则强异常：金额超出历史范围 + 重点时段
        df = data.copy()
        if "pay_time" in df.columns:
            df["hour"] = pd.to_datetime(df["pay_time"], errors="coerce").dt.hour
        elif "hour" in df.columns:
            df["hour"] = pd.to_numeric(df["hour"], errors="coerce")
        else:
            df["hour"] = 12

        if "amount" in df.columns:
            amount = pd.to_numeric(df["amount"], errors="coerce")
            extreme_mask = (
                (amount > train_max * self.amount_range_multiplier)
                | (amount < train_min * self.amount_min_multiplier)
            )
            night_mask = df["hour"].isin(self.severity_hours)
            rule_anomaly_mask = extreme_mask.fillna(False) & night_mask.fillna(False)

            for _, row in df[rule_anomaly_mask].head(self.top_n).iterrows():
                oid = str(row.get("order_id", ""))
                rule_order_ids.add(oid)
                alerts.append(
                    AnomalyResult(
                        detector_name=self.name,
                        anomaly_type="RECORD_ANOMALY",
                        severity=Severity.P0,
                        confidence=0.95,
                        description=(
                            f"极端异常记录: order_id={oid or 'N/A'}, "
                            f"amount={row.get('amount')}, hour={row.get('hour')}"
                        ),
                        suggested_action="人工复核该笔交易：金额超出历史范围且发生在重点时段",
                        score=1.0,
                        metadata={
                            "rule_based": True,
                            "order_id": oid,
                            "amount": float(row.get("amount", 0)) if pd.notna(row.get("amount")) else 0,
                            "hour": int(row.get("hour", 0)) if pd.notna(row.get("hour")) else 0,
                        },
                        affected_records=[row.to_dict()],
                    )
                )

        # Isolation Forest 通用异常模式
        model = IsolationForest(
            contamination=self.contamination,
            random_state=42,
            n_estimators=100,
        )
        model.fit(train_features)

        scores = -model.score_samples(today_features)
        df["anomaly_score"] = scores

        max_score = df["anomaly_score"].max()
        if max_score >= self.significance_threshold:
            top_anomalies = df.nlargest(self.top_n * 2, "anomaly_score")
            count = 0
            for _, row in top_anomalies.iterrows():
                oid = str(row.get("order_id", ""))
                if oid in rule_order_ids:
                    continue
                if row["anomaly_score"] < 0.5:
                    continue
                alerts.append(
                    AnomalyResult(
                        detector_name=self.name,
                        anomaly_type="RECORD_ANOMALY",
                        severity=Severity.P2,
                        confidence=min(1.0, float(row["anomaly_score"])),
                        description=(
                            f"异常记录: order_id={oid or 'N/A'}, "
                            f"amount={row.get('amount')}, score={row['anomaly_score']:.3f}"
                        ),
                        suggested_action="人工复核该笔交易，检查是否为刷单、测试数据或系统错误",
                        score=float(row["anomaly_score"]),
                        metadata={
                            "rule_based": False,
                            "order_id": oid,
                            "amount": float(row.get("amount", 0)) if pd.notna(row.get("amount")) else 0,
                            "anomaly_score": float(row["anomaly_score"]),
                        },
                        affected_records=[row.to_dict()],
                    )
                )
                count += 1
                if count >= self.top_n:
                    break

        return alerts

    def _extract_features(
        self,
        df: pd.DataFrame,
        fit_stats: dict[str, Any],
    ) -> pd.DataFrame:
        """提取 Isolation Forest 用的数值特征。"""
        if df.empty:
            return pd.DataFrame()

        features = pd.DataFrame()
        if "amount" not in df.columns:
            return pd.DataFrame()

        amount = pd.to_numeric(df["amount"], errors="coerce").fillna(0)
        features["amount"] = amount

        mean = fit_stats.get("amount_mean")
        std = fit_stats.get("amount_std") or 1.0
        if mean is not None:
            features["amount_zscore"] = (amount - mean) / std
        else:
            features["amount_zscore"] = 0.0

        train_max = fit_stats.get("amount_max") or 1.0
        train_min = fit_stats.get("amount_min") or 0
        features["amount_ratio_to_max"] = amount / max(train_max, 1.0)
        features["amount_out_of_range"] = (
            (amount > train_max * 1.5) | (amount < train_min * 0.5)
        ).astype(float)

        if "hour" in df.columns:
            features["hour"] = pd.to_numeric(df["hour"], errors="coerce").fillna(12)
        elif "pay_time" in df.columns:
            features["hour"] = pd.to_datetime(df["pay_time"], errors="coerce").dt.hour.fillna(12)
        else:
            features["hour"] = 12.0

        if "channel" in df.columns:
            le = LabelEncoder()
            features["channel_enc"] = le.fit_transform(df["channel"].astype(str))
        else:
            features["channel_enc"] = 0

        if "status" in df.columns:
            le = LabelEncoder()
            features["status_enc"] = le.fit_transform(df["status"].astype(str))
        else:
            features["status_enc"] = 0

        if "currency" in df.columns:
            le = LabelEncoder()
            features["currency_enc"] = le.fit_transform(df["currency"].astype(str))
        else:
            features["currency_enc"] = 0

        return features.fillna(0)

    def _get_baseline(self, context: dict[str, Any] | None) -> dict[str, Any] | None:
        if context is None:
            return None
        return context.get("baseline")
