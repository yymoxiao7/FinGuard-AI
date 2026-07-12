"""
CUSUM 漂移检测器。

源自 Module A 的 CUSUMDetector，抽象为通用时间序列漂移检测器。
使用全历史 median + MAD 估计稳健基线，对后续序列进行累积和监测。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from core.detectors.base import BaseDetector
from core.models import AnomalyResult, Severity


class CUSUMDetector(BaseDetector):
    """
    基于日级聚合 + 固定长期基线的 CUSUM 漂移检测器。

    当序列连续同向偏离基线并超过阈值时触发 DRIFT 告警。
    """

    def __init__(
        self,
        value_col: str = "value",
        time_col: str = "timestamp",
        drift_threshold: float = 0.0003,
        threshold_multiplier: float = 3.0,
        warmup_points: int = 5,
        min_consecutive_points: int = 1,
        baseline_window: int = 30,
        isolation_window: int = 2,
        min_abs_pct: float = 0.04,
        daily_resample: bool = True,
    ) -> None:
        self.value_col = value_col
        self.time_col = time_col
        self.drift_threshold = drift_threshold
        self.threshold_multiplier = threshold_multiplier
        self.warmup_points = warmup_points
        self.min_consecutive_points = min_consecutive_points
        self.baseline_window = baseline_window
        self.isolation_window = isolation_window
        self.min_abs_pct = min_abs_pct
        self.daily_resample = daily_resample

    @property
    def name(self) -> str:
        return "CUSUMDetector"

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

        if len(df) < self.warmup_points + self.min_consecutive_points + 1:
            return []

        values = df[self.value_col].astype(float).values
        timestamps = df[self.time_col].values

        # 全历史稳健基线：median + MAD
        mu = float(np.median(values))
        mad = float(np.median(np.abs(values - mu)))
        sigma = mad * 1.4826 if mad > 0 else float(np.std(values, ddof=0))
        if sigma == 0:
            return []

        threshold = max(self.threshold_multiplier * sigma, mu * self.min_abs_pct)
        effective_drift = max(self.drift_threshold, mu * 0.015)

        c_pos = 0.0
        c_neg = 0.0
        last_sign = 0
        consecutive_pos = 0
        consecutive_neg = 0
        window_start_pos: int | None = None
        window_start_neg: int | None = None

        raw_anomalies: list[dict[str, Any]] = []

        for i in range(self.warmup_points, len(df)):
            deviation = values[i] - mu
            sign = 1 if deviation > 0 else -1

            if sign != last_sign or abs(deviation) <= 2 * sigma:
                c_pos = 0.0
                c_neg = 0.0
                consecutive_pos = 0
                consecutive_neg = 0
                window_start_pos = None
                window_start_neg = None
                last_sign = sign if abs(deviation) > 2 * sigma else 0

            if c_pos == 0 and deviation > effective_drift:
                window_start_pos = i
            if c_neg == 0 and -deviation > effective_drift:
                window_start_neg = i

            c_pos = max(0.0, c_pos + deviation - effective_drift)
            c_neg = max(0.0, c_neg - deviation - effective_drift)

            consecutive_pos = consecutive_pos + 1 if c_pos > threshold else 0
            consecutive_neg = consecutive_neg + 1 if c_neg > threshold else 0

            triggered = False
            start_idx = None
            if consecutive_pos >= self.min_consecutive_points and window_start_pos is not None:
                triggered = True
                start_idx = window_start_pos
            elif consecutive_neg >= self.min_consecutive_points and window_start_neg is not None:
                triggered = True
                start_idx = window_start_neg

            if triggered and start_idx is not None:
                for j in range(start_idx, i + 1):
                    ts = pd.to_datetime(timestamps[j])
                    if ts.tzinfo is None:
                        ts = ts.tz_localize("UTC")
                    raw_anomalies.append({
                        "timestamp": ts,
                        "current_rate": float(values[j]),
                        "z_score": float((values[j] - mu) / sigma),
                        "rolling_mean": mu,
                        "rolling_std": sigma,
                        "cusum_pos": c_pos,
                        "cusum_neg": c_neg,
                    })

        # 按日期去重
        seen_dates: set = set()
        deduped: list[dict[str, Any]] = []
        for a in raw_anomalies:
            ts = pd.to_datetime(a["timestamp"])
            if ts.date() not in seen_dates:
                seen_dates.add(ts.date())
                deduped.append(a)

        # 过滤孤立单点
        anomalies = self._filter_isolated(deduped)

        return [
            AnomalyResult(
                detector_name=self.name,
                anomaly_type="DRIFT",
                severity=Severity.P1,
                confidence=0.85,
                description=(
                    f"CUSUM 漂移异常: 当前值 {a['current_rate']:.6f}, "
                    f"基线 {a['rolling_mean']:.6f}, z={a['z_score']:.2f}"
                ),
                suggested_action="检查是否存在持续性趋势漂移",
                score=float(a["z_score"]),
                metadata={
                    "current_rate": float(a["current_rate"]),
                    "rolling_mean": a["rolling_mean"],
                    "rolling_std": a["rolling_std"],
                    "cusum_pos": a["cusum_pos"],
                    "cusum_neg": a["cusum_neg"],
                },
                timestamp=a["timestamp"].to_pydatetime() if hasattr(a["timestamp"], "to_pydatetime") else a["timestamp"],
            )
            for a in anomalies
        ]

    def _resample_daily(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.set_index(self.time_col)[[self.value_col]].resample("D").median().dropna().reset_index()
        return df

    def _filter_isolated(self, anomalies: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if len(anomalies) <= 1:
            return anomalies
        dates = [pd.to_datetime(a["timestamp"]).date() for a in anomalies]
        result = []
        for idx, a in enumerate(anomalies):
            current = dates[idx]
            neighbors = [d for d in dates if d != current and abs((d - current).days) <= self.isolation_window]
            if neighbors:
                result.append(a)
        return result
