"""
字段完整性漂移检测器。

对比今日字段填充率 vs 基线填充率，发现漂移。
使用二项分布标准差近似计算 Z-Score。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from core.detectors.base import BaseDetector
from core.models import AnomalyResult, Severity


class CompletenessDriftDetector(BaseDetector):
    """检测字段填充率相对于基线的漂移。"""

    def __init__(
        self,
        threshold_zscore: float = 3.0,
        p0_zscore: float = 5.0,
        exclude_cols: tuple[str, ...] = ("pay_time", "amount"),
    ) -> None:
        self.threshold_zscore = threshold_zscore
        self.p0_zscore = p0_zscore
        self.exclude_cols = set(exclude_cols)

    @property
    def name(self) -> str:
        return "CompletenessDriftDetector"

    def detect(
        self,
        data: pd.DataFrame,
        context: dict[str, Any] | None = None,
    ) -> list[AnomalyResult]:
        if data.empty:
            return []

        baseline = self._get_baseline(context)
        if baseline is None or "completeness" not in baseline:
            return []

        baseline_comp = baseline["completeness"]
        alerts: list[AnomalyResult] = []
        n = len(data)

        for col in data.columns:
            if col in self.exclude_cols:
                continue
            if col not in baseline_comp:
                continue

            today_rate = data[col].notna().sum() / n if n > 0 else 0.0
            baseline_rate = baseline_comp[col]
            p = float(baseline_rate)

            std = np.sqrt(p * (1 - p) / n) if n > 0 else 0.0
            if std == 0:
                if p == 1.0 and today_rate < 1.0:
                    z = float("inf")
                elif p == 0.0 and today_rate > 0.0:
                    z = float("inf")
                else:
                    continue
            else:
                z = (today_rate - p) / std

            if abs(z) <= self.threshold_zscore:
                continue

            severity = Severity.P0 if abs(z) > self.p0_zscore else Severity.P1
            confidence = min(1.0, abs(z) / (self.p0_zscore * 1.5))
            alerts.append(
                AnomalyResult(
                    detector_name=self.name,
                    anomaly_type="COMPLETENESS_DRIFT",
                    severity=severity,
                    confidence=confidence,
                    description=(
                        f"字段填充率漂移: {col} 今日 {today_rate:.1%}, "
                        f"基线 {baseline_rate:.1%}, z={z:.2f}"
                    ),
                    suggested_action="检查上游系统是否有字段缺失或埋点变更",
                    score=float(z) if z != float("inf") else 99.0,
                    metadata={"field": col, "baseline_rate": baseline_rate, "today_rate": today_rate},
                    affected_records=[],
                )
            )

        return alerts

    def _get_baseline(self, context: dict[str, Any] | None) -> dict[str, Any] | None:
        if context is None:
            return None
        return context.get("baseline")
