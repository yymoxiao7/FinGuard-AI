"""
时间模式异常检测器。

检测交易时间分布是否异常，例如凌晨时段交易量 burst。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from core.detectors.base import BaseDetector
from core.models import AnomalyResult, Severity


class TimePatternDetector(BaseDetector):
    """检测按小时分布的时间模式异常。"""

    def __init__(
        self,
        time_col: str = "pay_time",
        zscore_threshold: float = 5.0,
        top_n: int = 5,
        severity_hours: tuple[int, ...] = (2, 3, 4),
        severity_boost: int = 1,
    ) -> None:
        self.time_col = time_col
        self.zscore_threshold = zscore_threshold
        self.top_n = top_n
        self.severity_hours = set(severity_hours)
        self.severity_boost = severity_boost

    @property
    def name(self) -> str:
        return "TimePatternDetector"

    def detect(
        self,
        data: pd.DataFrame,
        context: dict[str, Any] | None = None,
    ) -> list[AnomalyResult]:
        if data.empty or self.time_col not in data.columns:
            return []

        baseline = self._get_baseline(context)
        if baseline is None:
            return []

        baseline_hour = baseline.get("hour_distribution", {})
        if not baseline_hour:
            return []

        df = data.copy()
        df[self.time_col] = pd.to_datetime(df[self.time_col], errors="coerce")
        df["hour"] = df[self.time_col].dt.hour
        today_hour_counts = df.groupby("hour").size().to_dict()
        total_today = len(df)
        if total_today == 0:
            return []
        today_hour = {str(h): c / total_today for h, c in today_hour_counts.items()}

        candidates = []
        for hour_str, baseline_pct in baseline_hour.items():
            hour = int(hour_str)
            today_pct = today_hour.get(str(hour), 0.0)
            p = float(baseline_pct)
            std = np.sqrt(p * (1 - p) / total_today) if total_today > 0 else 0.0

            if std == 0:
                if today_pct > 0:
                    z = float("inf")
                else:
                    continue
            else:
                z = (today_pct - p) / std

            if abs(z) <= self.zscore_threshold:
                continue

            base_severity = Severity.P0 if abs(z) > 5 else Severity.P1
            severity = self._boost_severity(base_severity) if hour in self.severity_hours else base_severity
            candidates.append({
                "hour": hour,
                "z": z,
                "today_pct": today_pct,
                "baseline_pct": p,
                "severity": severity,
            })

        candidates.sort(key=lambda x: abs(x["z"]), reverse=True)
        candidates = candidates[: self.top_n]

        alerts = []
        for item in candidates:
            alerts.append(
                AnomalyResult(
                    detector_name=self.name,
                    anomaly_type="TIME_PATTERN_ANOMALY",
                    severity=item["severity"],
                    confidence=min(1.0, abs(item["z"]) / 10.0),
                    description=(
                        f"时间模式异常: {item['hour']:02d}:00 今日 {item['today_pct']:.1%}, "
                        f"基线 {item['baseline_pct']:.1%}, z={item['z']:.2f}"
                    ),
                    suggested_action=f"检查 {item['hour']:02d}:00 时段是否有批量任务、刷单或系统异常",
                    score=float(item["z"]) if item["z"] != float("inf") else 99.0,
                    metadata={
                        "hour": item["hour"],
                        "baseline_pct": item["baseline_pct"],
                        "today_pct": item["today_pct"],
                    },
                    affected_records=[],
                )
            )

        return alerts

    def _boost_severity(self, severity: Severity) -> Severity:
        """提升 severity 级别（P2->P1->P0）。"""
        order = {Severity.P2: 0, Severity.P1: 1, Severity.P0: 2}
        current = order.get(severity, 0)
        new_level = min(2, current + self.severity_boost)
        return {v: k for k, v in order.items()}[new_level]

    def _get_baseline(self, context: dict[str, Any] | None) -> dict[str, Any] | None:
        if context is None:
            return None
        return context.get("baseline")
