"""
PSI（Population Stability Index）分布漂移检测器。

检测数值字段的分布形状是否发生显著变化。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from core.detectors.base import BaseDetector
from core.models import AnomalyResult, Severity


class PSIDetector(BaseDetector):
    """基于 PSI 的分布漂移检测器。"""

    def __init__(
        self,
        value_col: str = "amount",
        bins: int = 10,
        psi_threshold: float = 0.25,
        psi_p0_threshold: float = 0.5,
    ) -> None:
        self.value_col = value_col
        self.bins = bins
        self.psi_threshold = psi_threshold
        self.psi_p0_threshold = psi_p0_threshold

    @property
    def name(self) -> str:
        return "PSIDetector"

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

        boundaries = baseline.get("amount_bin_boundaries")
        baseline_perc = baseline.get("amount_bin_percentages")
        if not boundaries or not baseline_perc or len(boundaries) < 2:
            return []

        n_bins = len(boundaries) - 1
        try:
            today_bins = pd.cut(
                data[self.value_col],
                bins=boundaries,
                include_lowest=True,
                labels=False,
            )
        except Exception:
            return []

        today_counts = today_bins.value_counts().sort_index()
        today_perc = pd.Series(0.0, index=range(n_bins))
        for idx, count in today_counts.items():
            if 0 <= idx < n_bins:
                today_perc[idx] = count
        today_perc = today_perc / len(data)

        baseline_perc_series = pd.Series(baseline_perc, index=range(n_bins))

        psi = 0.0
        for i in range(n_bins):
            e = max(float(baseline_perc_series.iloc[i]), 0.0001)
            a = max(float(today_perc.iloc[i]), 0.0001)
            psi += (a - e) * np.log(a / e)

        if psi <= self.psi_threshold:
            return []

        severity = Severity.P0 if psi > self.psi_p0_threshold else Severity.P1
        confidence = min(1.0, psi / (self.psi_p0_threshold * 1.5))

        return [
            AnomalyResult(
                detector_name=self.name,
                anomaly_type="PSI_DRIFT",
                severity=severity,
                confidence=confidence,
                description=f"金额分布显著漂移: PSI={psi:.4f} (阈值 {self.psi_threshold})",
                suggested_action="检查是否有刷单、促销、汇率突变或上游数据源变更",
                score=float(psi),
                metadata={"psi": psi, "bins": n_bins, "field": self.value_col},
                affected_records=[],
            )
        ]

    def _get_baseline(self, context: dict[str, Any] | None) -> dict[str, Any] | None:
        if context is None:
            return None
        return context.get("baseline")
