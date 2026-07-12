"""
模糊匹配检测器（对账场景）。

对未匹配记录对进行相似度打分，支持精确匹配失败后的二次匹配。
支持 rule / xgboost / lightgbm 三种模型（配置化）。

输入 DataFrame 预期包含候选记录对特征：
    order_id_a, order_id_b, amount_a, amount_b,
    timestamp_a, timestamp_b, currency_a, currency_b,
    status_a, status_b, channel_a, channel_b
"""

from __future__ import annotations

from difflib import SequenceMatcher
from typing import Any

import numpy as np
import pandas as pd

from core.detectors.base import BaseDetector
from core.models import AnomalyResult, Severity


class FuzzyMatchDetector(BaseDetector):
    """
    对未匹配记录对进行相似度打分。

    特征：
        - 订单号编辑距离 / 最长公共子序列
        - 金额绝对差 / 相对差
        - 时间差（秒）
        - 币种一致性
        - 状态兼容性

    模型：
        - rule: 直接阈值判断
        - xgboost / lightgbm: 二分类模型（无训练样本时自动降级为 rule）
    """

    def __init__(
        self,
        order_id_a_col: str = "order_id_a",
        order_id_b_col: str = "order_id_b",
        amount_a_col: str = "amount_a",
        amount_b_col: str = "amount_b",
        time_a_col: str = "timestamp_a",
        time_b_col: str = "timestamp_b",
        currency_a_col: str = "currency_a",
        currency_b_col: str = "currency_b",
        status_a_col: str = "status_a",
        status_b_col: str = "status_b",
        model: str = "rule",
        amount_tolerance: float = 0.01,
        time_tolerance_seconds: float = 86400.0,
        score_threshold: float = 0.7,
        top_n: int = 10,
    ) -> None:
        self.order_id_a_col = order_id_a_col
        self.order_id_b_col = order_id_b_col
        self.amount_a_col = amount_a_col
        self.amount_b_col = amount_b_col
        self.time_a_col = time_a_col
        self.time_b_col = time_b_col
        self.currency_a_col = currency_a_col
        self.currency_b_col = currency_b_col
        self.status_a_col = status_a_col
        self.status_b_col = status_b_col
        self.model = model.lower()
        self.amount_tolerance = amount_tolerance
        self.time_tolerance_seconds = time_tolerance_seconds
        self.score_threshold = score_threshold
        self.top_n = top_n

    @property
    def name(self) -> str:
        return "FuzzyMatchDetector"

    def detect(
        self,
        data: pd.DataFrame,
        context: dict[str, Any] | None = None,
    ) -> list[AnomalyResult]:
        if data.empty:
            return []

        df = self._extract_features(data)
        if df.empty:
            return []

        if self.model in ("xgboost", "lightgbm"):
            scores = self._predict_ml(df)
            if scores is None:
                scores = self._predict_rule(df)
        else:
            scores = self._predict_rule(df)

        df["match_score"] = scores
        candidates = df[df["match_score"] >= self.score_threshold].sort_values(
            "match_score", ascending=False
        ).head(self.top_n)

        alerts = []
        for _, row in candidates.iterrows():
            alerts.append(
                AnomalyResult(
                    detector_name=self.name,
                    anomaly_type="FUZZY_MATCH_CANDIDATE",
                    severity=Severity.P2,
                    confidence=float(row["match_score"]),
                    description=(
                        f"模糊匹配候选: score={row['match_score']:.3f}, "
                        f"金额差={row.get('amount_diff', 0):.2f}, "
                        f"时间差={row.get('time_diff_seconds', 0):.0f}s, "
                        f"订单号相似度={row.get('id_similarity', 0):.3f}"
                    ),
                    suggested_action="人工确认是否为同一笔交易，并考虑更新匹配规则",
                    score=float(row["match_score"]),
                    metadata={
                        "amount_diff": float(row.get("amount_diff", 0)),
                        "amount_rel_diff": float(row.get("amount_rel_diff", 0)),
                        "time_diff_seconds": float(row.get("time_diff_seconds", 0)),
                        "id_similarity": float(row.get("id_similarity", 0)),
                        "currency_match": int(row.get("currency_match", 0)),
                        "status_compatible": int(row.get("status_compatible", 0)),
                        "model": self.model,
                    },
                    affected_records=[row.to_dict()],
                )
            )

        return alerts

    def _extract_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """提取模糊匹配特征。"""
        features = pd.DataFrame()

        # 订单号相似度
        if self.order_id_a_col in df.columns and self.order_id_b_col in df.columns:
            features["id_similarity"] = df.apply(
                lambda row: SequenceMatcher(
                    None,
                    str(row.get(self.order_id_a_col, "")),
                    str(row.get(self.order_id_b_col, "")),
                ).ratio(),
                axis=1,
            )
        else:
            features["id_similarity"] = 0.0

        # 金额特征
        if self.amount_a_col in df.columns and self.amount_b_col in df.columns:
            amount_a = pd.to_numeric(df[self.amount_a_col], errors="coerce").fillna(0)
            amount_b = pd.to_numeric(df[self.amount_b_col], errors="coerce").fillna(0)
            features["amount_diff"] = abs(amount_a - amount_b)
            features["amount_rel_diff"] = features["amount_diff"] / (abs(amount_a) + 1e-9)
        else:
            features["amount_diff"] = np.inf
            features["amount_rel_diff"] = 1.0

        # 时间特征
        if self.time_a_col in df.columns and self.time_b_col in df.columns:
            time_a = pd.to_datetime(df[self.time_a_col], errors="coerce")
            time_b = pd.to_datetime(df[self.time_b_col], errors="coerce")
            features["time_diff_seconds"] = abs((time_a - time_b).dt.total_seconds()).fillna(np.inf)
        else:
            features["time_diff_seconds"] = np.inf

        # 币种一致性
        if self.currency_a_col in df.columns and self.currency_b_col in df.columns:
            features["currency_match"] = (
                df[self.currency_a_col].astype(str).str.upper()
                == df[self.currency_b_col].astype(str).str.upper()
            ).astype(int)
        else:
            features["currency_match"] = 0

        # 状态兼容性
        if self.status_a_col in df.columns and self.status_b_col in df.columns:
            features["status_compatible"] = df.apply(
                lambda row: self._status_compatible(
                    str(row.get(self.status_a_col, "")).upper(),
                    str(row.get(self.status_b_col, "")).upper(),
                ),
                axis=1,
            )
        else:
            features["status_compatible"] = 1

        features = features.replace([np.inf, -np.inf], np.nan).fillna(1.0)
        return features

    def _predict_rule(self, features: pd.DataFrame) -> np.ndarray:
        """规则打分模型。"""
        amount_score = (1 - features["amount_rel_diff"]).clip(0, 1)
        time_score = (
            1 - features["time_diff_seconds"] / max(self.time_tolerance_seconds, 1e-9)
        ).clip(0, 1)

        score = (
            0.35 * amount_score
            + 0.25 * time_score
            + 0.25 * features["id_similarity"]
            + 0.10 * features["currency_match"]
            + 0.05 * features["status_compatible"]
        )
        return score.values

    def _predict_ml(self, features: pd.DataFrame) -> np.ndarray | None:
        """ML 模型打分。需要训练样本；无样本时返回 None 降级。"""
        context = getattr(self, "_context", None)
        training_data = context.get("fuzzy_match_training_data") if context else None
        if training_data is None or len(training_data) < 50:
            return None

        X_train = self._extract_features(pd.DataFrame(training_data))
        y_train = [item.get("label", 0) for item in training_data]

        try:
            if self.model == "xgboost":
                from xgboost import XGBClassifier

                model = XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42)
            elif self.model == "lightgbm":
                from lightgbm import LGBMClassifier

                model = LGBMClassifier(random_state=42, verbose=-1)
            else:
                return None

            model.fit(X_train, y_train)
            proba = model.predict_proba(features)[:, 1]
            return proba
        except Exception as exc:
            logger = logging.getLogger(__name__)
            logger.warning(f"ML fuzzy match failed ({exc}), fallback to rule")
            return None

    @staticmethod
    def _status_compatible(status_a: str, status_b: str) -> int:
        """判断两个状态是否兼容。"""
        if status_a == status_b:
            return 1
        # 高风险交叉
        high_risk_pairs = {
            ("SUCCESS", "FAILED"),
            ("SUCCESS", "CANCELLED"),
            ("PAID", "FAILED"),
        }
        if (status_a, status_b) in high_risk_pairs or (status_b, status_a) in high_risk_pairs:
            return 0
        return 1


import logging
