"""
动态 Severity 分级检测器。

根据差异特征（金额、比例、渠道、币种、差异类型、是否月末等）
动态计算 Severity，而非使用固定阈值。

支持 rule / lightgbm / xgboost 模型（配置化）。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from core.detectors.base import BaseDetector
from core.models import AnomalyResult, Severity


class SeverityRankDetector(BaseDetector):
    """
    动态 Severity 分级。

    输入差异记录，输出调整后的 Severity 建议。
    """

    def __init__(
        self,
        amount_col: str = "amount_diff",
        ratio_col: str = "amount_rel_diff",
        channel_col: str = "channel",
        currency_col: str = "currency",
        type_col: str = "discrepancy_type",
        date_col: str = "biz_date",
        model: str = "rule",
        p0_abs_threshold: float = 10000.0,
        p1_abs_threshold: float = 1000.0,
        p0_ratio_threshold: float = 0.05,
        p1_ratio_threshold: float = 0.01,
    ) -> None:
        self.amount_col = amount_col
        self.ratio_col = ratio_col
        self.channel_col = channel_col
        self.currency_col = currency_col
        self.type_col = type_col
        self.date_col = date_col
        self.model = model.lower()
        self.p0_abs_threshold = p0_abs_threshold
        self.p1_abs_threshold = p1_abs_threshold
        self.p0_ratio_threshold = p0_ratio_threshold
        self.p1_ratio_threshold = p1_ratio_threshold

    @property
    def name(self) -> str:
        return "SeverityRankDetector"

    def detect(
        self,
        data: pd.DataFrame,
        context: dict[str, Any] | None = None,
    ) -> list[AnomalyResult]:
        if data.empty:
            return []

        features = self._extract_features(data)
        if features.empty:
            return []

        if self.model in ("lightgbm", "xgboost"):
            severities = self._predict_ml(features, context)
            if severities is None:
                severities = self._predict_rule(features)
        else:
            severities = self._predict_rule(features)

        alerts = []
        for idx, severity in enumerate(severities):
            row = data.iloc[idx]
            alerts.append(
                AnomalyResult(
                    detector_name=self.name,
                    anomaly_type="DYNAMIC_SEVERITY",
                    severity=severity,
                    confidence=0.7,
                    description=(
                        f"动态 Severity 分级: {severity.value}, "
                        f"金额差={row.get(self.amount_col, 0)}, "
                        f"比例差={row.get(self.ratio_col, 0):.4f}"
                    ),
                    suggested_action="根据动态分级调整人工复核优先级",
                    score=float(row.get(self.ratio_col, 0)),
                    metadata={
                        "model": self.model,
                        "amount_diff": float(row.get(self.amount_col, 0)),
                        "ratio_diff": float(row.get(self.ratio_col, 0)),
                        "channel": str(row.get(self.channel_col, "")),
                        "currency": str(row.get(self.currency_col, "")),
                        "discrepancy_type": str(row.get(self.type_col, "")),
                    },
                    affected_records=[row.to_dict()],
                )
            )

        return alerts

    def _extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """提取 Severity 分级特征。"""
        features = pd.DataFrame()

        if self.amount_col in df.columns:
            features["amount_diff"] = pd.to_numeric(df[self.amount_col], errors="coerce").fillna(0)
        else:
            features["amount_diff"] = 0.0

        if self.ratio_col in df.columns:
            features["ratio_diff"] = pd.to_numeric(df[self.ratio_col], errors="coerce").fillna(0)
        else:
            features["ratio_diff"] = 0.0

        # 是否月末（简单判断日期是否为当月最后3天）
        if self.date_col in df.columns:
            dates = pd.to_datetime(df[self.date_col], errors="coerce")
            features["is_month_end"] = (
                (dates + pd.Timedelta(days=3)).dt.month != dates.dt.month
            ).astype(int).fillna(0)
        else:
            features["is_month_end"] = 0

        # 渠道风险权重（配置化更好，这里用内置）
        if self.channel_col in df.columns:
            high_risk_channels = {"APPLE_IAP", "UNKNOWN"}
            features["high_risk_channel"] = df[self.channel_col].astype(str).str.upper().isin(
                high_risk_channels
            ).astype(int)
        else:
            features["high_risk_channel"] = 0

        # 币种风险（外币通常风险更高）
        if self.currency_col in df.columns:
            features["is_foreign_currency"] = (
                df[self.currency_col].astype(str).str.upper() != "CNY"
            ).astype(int)
        else:
            features["is_foreign_currency"] = 0

        # 差异类型 one-hot（简化：只标记关键类型）
        if self.type_col in df.columns:
            types = df[self.type_col].astype(str).str.upper()
            features["is_amount_mismatch"] = (types == "AMOUNT_MISMATCH").astype(int)
            features["is_missing"] = (types == "MISSING").astype(int)
            features["is_rate_mismatch"] = (types == "RATE_MISMATCH").astype(int)
        else:
            features["is_amount_mismatch"] = 0
            features["is_missing"] = 0
            features["is_rate_mismatch"] = 0

        return features.replace([np.inf, -np.inf], np.nan).fillna(0)

    def _predict_rule(self, features: pd.DataFrame) -> list[Severity]:
        """规则分级。"""
        severities = []
        for _, row in features.iterrows():
            amount = abs(row["amount_diff"])
            ratio = abs(row["ratio_diff"])

            # 缺失类直接 P0
            if row.get("is_missing", 0) == 1:
                severities.append(Severity.P0)
                continue

            if amount >= self.p0_abs_threshold or ratio >= self.p0_ratio_threshold:
                severity = Severity.P0
            elif amount >= self.p1_abs_threshold or ratio >= self.p1_ratio_threshold:
                severity = Severity.P1
            else:
                severity = Severity.P2

            # 月末/外币/高风险渠道提升一级
            if severity == Severity.P2 and (
                row.get("is_month_end", 0) == 1
                or row.get("is_foreign_currency", 0) == 1
                or row.get("high_risk_channel", 0) == 1
            ):
                severity = Severity.P1

            severities.append(severity)
        return severities

    def _predict_ml(
        self,
        features: pd.DataFrame,
        context: dict[str, Any] | None,
    ) -> list[Severity] | None:
        """ML 分级。需要训练样本；无样本时返回 None 降级。"""
        training_data = context.get("severity_training_data") if context else None
        if training_data is None or len(training_data) < 50:
            return None

        X_train = self._extract_features(pd.DataFrame(training_data))
        y_train = [Severity(item.get("severity", "P1")).value for item in training_data]

        try:
            if self.model == "xgboost":
                from xgboost import XGBClassifier

                model = XGBClassifier(use_label_encoder=False, eval_metric="mlogloss", random_state=42)
            elif self.model == "lightgbm":
                from lightgbm import LGBMClassifier

                model = LGBMClassifier(random_state=42, objective="multiclass", verbose=-1)
            else:
                return None

            model.fit(X_train, y_train)
            predictions = model.predict(features)
            return [Severity(p) for p in predictions]
        except Exception as exc:
            logger = logging.getLogger(__name__)
            logger.warning(f"ML severity rank failed ({exc}), fallback to rule")
            return None


import logging
