"""
渠道漂移检测器。

检测渠道金额占比是否异常偏离基线，可发现渠道断流、新增渠道等异常。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from core.detectors.base import BaseDetector
from core.models import AnomalyResult, Severity


class ChannelDriftDetector(BaseDetector):
    """检测渠道占比漂移。"""

    def __init__(
        self,
        channel_col: str = "channel",
        value_col: str = "amount",
        zscore_threshold: float = 3.0,
        p0_zscore: float = 5.0,
        new_channel_min_pct: float = 0.05,
    ) -> None:
        self.channel_col = channel_col
        self.value_col = value_col
        self.zscore_threshold = zscore_threshold
        self.p0_zscore = p0_zscore
        self.new_channel_min_pct = new_channel_min_pct

    @property
    def name(self) -> str:
        return "ChannelDriftDetector"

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

        baseline_ch = baseline.get("channel_distribution", {})
        if not baseline_ch:
            return []

        if self.channel_col not in data.columns or self.value_col not in data.columns:
            return []

        today_ch = data.groupby(self.channel_col)[self.value_col].sum().to_dict()
        total = sum(today_ch.values())
        if total == 0:
            return []
        today_ch = {k: v / total for k, v in today_ch.items()}

        alerts: list[AnomalyResult] = []
        n = len(data)

        # 基线渠道占比异常
        for channel, baseline_pct in baseline_ch.items():
            today_pct = today_ch.get(channel, 0.0)
            p = float(baseline_pct)
            std = np.sqrt(p * (1 - p) / n) if n > 0 else 0.0
            if std == 0:
                continue
            z = (today_pct - p) / std
            if abs(z) <= self.zscore_threshold:
                continue

            severity = Severity.P0 if abs(z) > self.p0_zscore else Severity.P1
            alerts.append(
                AnomalyResult(
                    detector_name=self.name,
                    anomaly_type="CHANNEL_DRIFT",
                    severity=severity,
                    confidence=min(1.0, abs(z) / (self.p0_zscore * 1.5)),
                    description=(
                        f"渠道占比异常: {channel} 今日 {today_pct:.1%}, "
                        f"基线 {baseline_pct:.1%}, z={z:.2f}"
                    ),
                    suggested_action=f"检查 {channel} 通道是否故障或被风控",
                    score=float(z),
                    metadata={"channel": channel, "baseline_pct": baseline_pct, "today_pct": today_pct},
                    affected_records=[],
                )
            )

        # 新增高占比渠道
        for channel, today_pct in today_ch.items():
            if channel not in baseline_ch and today_pct > self.new_channel_min_pct:
                alerts.append(
                    AnomalyResult(
                        detector_name=self.name,
                        anomaly_type="NEW_CHANNEL",
                        severity=Severity.P1,
                        confidence=0.7,
                        description=(
                            f"新增高占比渠道: {channel} 今日占比 {today_pct:.1%}，基线中未出现"
                        ),
                        suggested_action="检查是否有新渠道接入或数据源混入了测试数据",
                        score=float(today_pct),
                        metadata={"channel": channel, "today_pct": today_pct},
                        affected_records=[],
                    )
                )

        return alerts

    def _get_baseline(self, context: dict[str, Any] | None) -> dict[str, Any] | None:
        if context is None:
            return None
        return context.get("baseline")
