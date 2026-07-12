"""
滚动 Z-Score 异常检测器。

源自 Module A 的 SigmaDetector，抽象为通用时间序列异常检测器。
支持任意数值列和时间列，不再耦合汇率业务字段。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from core.detectors.base import BaseDetector
from core.models import AnomalyResult, Severity


class ZScoreDetector(BaseDetector):
    """
    基于滚动窗口的 Z-Score 检测器。

    在滚动窗口内计算均值与标准差，当当前点偏离超过 multiplier 倍标准差，
    且绝对百分比也超过 min_abs_pct 时，判定为 SPIKE。
    """

    def __init__(
        self,
        value_col: str = "value",
        time_col: str = "timestamp",
        window: int = 30,
        multiplier: float = 3.0,
        min_abs_pct: float = 0.05,
        min_window_points: int = 10,
        daily_resample: bool = False,
    ) -> None:
        self.value_col = value_col
        self.time_col = time_col
        self.window = window
        self.multiplier = multiplier
        self.min_abs_pct = min_abs_pct
        self.min_window_points = min_window_points
        self.daily_resample = daily_resample

    @property
    def name(self) -> str:
        return "ZScoreDetector"

    def detect(
        self,
        data: pd.DataFrame,
        context: dict[str, Any] | None = None,
    ) -> list[AnomalyResult]:
        if data.empty:
            return []

        df = self._prepare_time(data, self.time_col)
        series = self._safe_get_series(df, self.value_col)
        df[self.value_col] = series
        df = df.dropna(subset=[self.value_col, self.time_col])
        df = df.sort_values(self.time_col).reset_index(drop=True)

        if self.daily_resample:
            df = self._resample_daily(df)

        if len(df) < self.min_window_points + 1:
            return []

        values = df[self.value_col].astype(float).values
        timestamps = df[self.time_col].values

        anomalies: list[AnomalyResult] = []
        for i in range(len(df)):
            ts = pd.to_datetime(timestamps[i])
            if ts.tzinfo is None:
                ts = ts.tz_localize("UTC")
            window_start = ts - pd.Timedelta(days=self.window)
            mask = (df[self.time_col] >= window_start) & (df[self.time_col] < ts)
            window_values = values[mask.values]

            if len(window_values) < self.min_window_points:
                continue

            rolling_mean = float(window_values.mean())
            rolling_std = float(window_values.std(ddof=0))
            if rolling_std == 0 or rolling_mean == 0:
                continue

            z_score = (values[i] - rolling_mean) / rolling_std
            if abs(z_score) < self.multiplier:
                continue

            if abs(values[i] - rolling_mean) / rolling_mean < self.min_abs_pct:
                continue

            anomalies.append(
                AnomalyResult(
                    detector_name=self.name,
                    anomaly_type="SPIKE",
                    severity=Severity.P1,
                    confidence=min(1.0, abs(z_score) / (self.multiplier * 2)),
                    description=(
                        f"滚动 Z-Score 异常: 当前值 {values[i]:.6f}, "
                        f"均值 {rolling_mean:.6f}, z={z_score:.2f}"
                    ),
                    suggested_action="检查是否存在短期尖峰或数据源异常",
                    score=float(z_score),
                    metadata={
                        "current_rate": float(values[i]),
                        "rolling_mean": rolling_mean,
                        "rolling_std": rolling_std,
                        "multiplier": self.multiplier,
                        "min_abs_pct": self.min_abs_pct,
                    },
                    timestamp=ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts,
                )
            )

        return anomalies

    def _resample_daily(self, df: pd.DataFrame) -> pd.DataFrame:
        """按日聚合，降低小时级噪声。"""
        df = df.set_index(self.time_col)[[self.value_col]].resample("D").median().dropna().reset_index()
        return df
