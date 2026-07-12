"""
波动率比率（Volatility Ratio）自适应阈值检测器。

源自 Module A 的 AdaptiveSigmaDetector，通过短期与长期波动率之比 VR
动态调整 Z-Score 乘数。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from core.detectors.base import BaseDetector
from core.models import AnomalyResult, Severity


class VolatilityRatioDetector(BaseDetector):
    """
    基于短期/长期波动率比（VR）的自适应阈值检测器。

    - VR > vr_high（波动放大）：降低 multiplier，更敏感
    - VR < vr_low（波动收窄）：升高 multiplier，更保守
    """

    def __init__(
        self,
        value_col: str = "value",
        time_col: str = "timestamp",
        short_window: int = 5,
        long_window: int = 30,
        vr_high: float = 1.5,
        vr_low: float = 0.5,
        mult_high: float = 2.0,
        mult_low: float = 4.0,
        mult_normal: float = 3.0,
        min_abs_pct: float = 0.01,
        min_z_score: float = 1.5,
        daily_resample: bool = True,
    ) -> None:
        self.value_col = value_col
        self.time_col = time_col
        self.short_window = short_window
        self.long_window = long_window
        self.vr_high = vr_high
        self.vr_low = vr_low
        self.mult_high = mult_high
        self.mult_low = mult_low
        self.mult_normal = mult_normal
        self.min_abs_pct = min_abs_pct
        self.min_z_score = min_z_score
        self.daily_resample = daily_resample

    @property
    def name(self) -> str:
        return "VolatilityRatioDetector"

    def detect(
        self,
        data: pd.DataFrame,
        context: dict[str, Any] | None = None,
    ) -> list[AnomalyResult]:
        if data.empty:
            return []

        df = self._prepare_time(data, self.time_col)
        df[self.value_col] = self._safe_get_series(df, self.value_col)
        df = df.dropna(subset=[self.value_col, self.time_col])
        df = df.sort_values(self.time_col).reset_index(drop=True)

        if self.daily_resample:
            df = self._resample_daily(df)

        if len(df) < self.long_window + 1:
            return []

        values = df[self.value_col].astype(float).values
        timestamps = df[self.time_col].values
        n = len(df)

        short_stds = pd.Series(values).rolling(window=self.short_window, min_periods=self.short_window).std(ddof=0).values
        long_stds = pd.Series(values).rolling(window=self.long_window, min_periods=self.long_window).std(ddof=0).values
        long_means = pd.Series(values).rolling(window=self.long_window, min_periods=self.long_window).mean().values

        anomalies: list[AnomalyResult] = []
        last_date: pd.Timestamp | None = None

        for i in range(self.long_window, n):
            sigma_s = float(short_stds[i])
            sigma_l = float(long_stds[i])
            mean_l = float(long_means[i])
            if sigma_l == 0 or sigma_s == 0 or mean_l == 0:
                continue

            vr = sigma_s / sigma_l
            if vr > self.vr_high:
                multiplier = self.mult_high
            elif vr < self.vr_low:
                multiplier = self.mult_low
            else:
                multiplier = self.mult_normal

            threshold = sigma_s * multiplier
            deviation = abs(values[i] - mean_l)
            min_deviation = max(threshold, mean_l * self.min_abs_pct)
            if deviation < min_deviation:
                continue
            if deviation < self.min_z_score * sigma_l:
                continue

            ts = pd.to_datetime(timestamps[i])
            if ts.tzinfo is None:
                ts = ts.tz_localize("UTC")
            if last_date is not None and ts.date() == last_date.date():
                continue
            last_date = ts

            z_score = deviation / sigma_l
            anomalies.append(
                AnomalyResult(
                    detector_name=self.name,
                    anomaly_type="ADAPTIVE",
                    severity=Severity.P1,
                    confidence=min(1.0, z_score / 5.0),
                    description=(
                        f"自适应阈值异常: 当前值 {values[i]:.6f}, "
                        f"均值 {mean_l:.6f}, VR={vr:.2f}, z={z_score:.2f}"
                    ),
                    suggested_action="根据波动率状态调整监控敏感度",
                    score=float(z_score),
                    metadata={
                        "current_rate": float(values[i]),
                        "rolling_mean": mean_l,
                        "rolling_std": sigma_l,
                        "sigma_short": sigma_s,
                        "volatility_ratio": vr,
                        "adaptive_multiplier": multiplier,
                    },
                    timestamp=ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts,
                )
            )

        return anomalies

    def _resample_daily(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.set_index(self.time_col)[[self.value_col]].resample("D").median().dropna().reset_index()
        return df
