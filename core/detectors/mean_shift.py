"""
均值漂移检测器。

检测数值字段的均值相对于基线是否发生显著偏移。
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from core.detectors.base import BaseDetector
from core.models import AnomalyResult, Severity


class MeanShiftDetector(BaseDetector):
    """检测数值字段均值相对漂移。"""

    def __init__(
        self,
        value_col: str = "amount",
        mean_shift_threshold: float = 0.3,
        mean_shift_p0_threshold: float = 0.5,
    ) -> None:
        self.value_col = value_col
        self.mean_shift_threshold = mean_shift_threshold
        self.mean_shift_p0_threshold = mean_shift_p0_threshold

    @property
    def name(self) -> str:
        return "MeanShiftDetector"

    def detect(
        self,
        data: pd.DataFrame,
        context: dict[str, Any] | None = None,
    ) -> list[AnomalyResult]:
        if data.empty or self.value_col not in data.columns:
            return []

        baseline = self._get_baseline(context)
        if baseline is None:
            return []

        baseline_stats = baseline.get("amount_stats", {})
        baseline_mean = baseline_stats.get("mean")
        if not baseline_mean or baseline_mean == 0:
            return []

        today_mean = float(data[self.value_col].mean())
        mean_shift = abs(today_mean - baseline_mean) / baseline_mean
        if mean_shift <= self.mean_shift_threshold:
            return []

        severity = Severity.P0 if mean_shift > self.mean_shift_p0_threshold else Severity.P1
        confidence = min(1.0, mean_shift / (self.mean_shift_p0_threshold * 1.5))

        return [
            AnomalyResult(
                detector_name=self.name,
                anomaly_type="MEAN_DRIFT",
                severity=severity,
                confidence=confidence,
                description=(
                    f"金额均值漂移: 今日均值={today_mean:.2f}, "
                    f"基线均值={baseline_mean:.2f}, 相对漂移={mean_shift:.1%}"
                ),
                suggested_action="检查是否有价格调整、促销策略变更或上游数据源异常",
                score=float(mean_shift),
                metadata={
                    "field": self.value_col,
                    "baseline_mean": baseline_mean,
                    "today_mean": today_mean,
                    "mean_shift": mean_shift,
                },
                affected_records=[],
            )
        ]

    def _get_baseline(self, context: dict[str, Any] | None) -> dict[str, Any] | None:
        if context is None:
            return None
        return context.get("baseline")
