"""
汇率场景检测策略（配置化版本）。

输入：历史汇率序列 DataFrame，包含 timestamp / rate 等列。
Detector 组合：CUSUM + ZScore + VolatilityRatio。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from core.models import AnomalyResult, OrchestratorResult
from core.strategies.base_config_strategy import BaseConfigStrategy


class ExchangeRateStrategy(BaseConfigStrategy):
    """汇率异常检测策略。"""

    DEFAULT_DATA_ADAPTER = {
        "value_col": "rate",
        "time_col": "timestamp",
    }

    @property
    def name(self) -> str:
        return "exchange_rate"

    def _prepare_data(self, raw_data: Any, data_adapter: dict[str, Any]) -> Any:
        """统一列名为 value / timestamp。"""
        import pandas as pd

        df = super()._prepare_data(raw_data, data_adapter)
        value_col = self._get_adapter_param(data_adapter, "value_col")
        time_col = self._get_adapter_param(data_adapter, "time_col")

        if value_col not in df.columns:
            raise ValueError(f"Missing value column '{value_col}' in exchange rate data")
        if time_col not in df.columns:
            raise ValueError(f"Missing time column '{time_col}' in exchange rate data")

        df = df.rename(columns={value_col: "value", time_col: "timestamp"})
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        return df.dropna(subset=["value", "timestamp"])

    def _aggregate(
        self,
        anomalies: list[AnomalyResult],
        context: dict[str, Any],
    ) -> OrchestratorResult:
        """按日期去重，取最高 severity。"""
        if not anomalies:
            return OrchestratorResult(
                job_id=context.get("job_id", ""),
                strategy_name=self.name,
                anomalies=[],
                summary={"total": 0},
                status="success",
            )

        by_date: dict[str, AnomalyResult] = {}
        for a in anomalies:
            ts = a.timestamp
            if ts is None:
                continue
            date_key = ts.strftime("%Y-%m-%d")
            if date_key not in by_date:
                by_date[date_key] = a
            else:
                existing = by_date[date_key]
                order = {"P2": 0, "P1": 1, "P0": 2}
                if order[a.severity.value] > order[existing.severity.value]:
                    by_date[date_key] = a

        merged = list(by_date.values())
        merged.sort(key=lambda x: x.timestamp or datetime.min)

        by_severity = {"P0": 0, "P1": 0, "P2": 0}
        by_type: dict[str, int] = {}
        for a in merged:
            by_severity[a.severity.value] += 1
            by_type[a.anomaly_type] = by_type.get(a.anomaly_type, 0) + 1

        return OrchestratorResult(
            job_id=context.get("job_id", ""),
            strategy_name=self.name,
            anomalies=merged,
            summary={
                "total": len(merged),
                "by_severity": by_severity,
                "by_type": by_type,
            },
            status="success",
        )
