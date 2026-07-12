"""
报表完整性检测策略（配置化版本）。

输入：订单/报表 DataFrame。
Detector 组合：CompletenessDrift + PSI + MeanShift + ChannelDrift +
              TimePattern + RareCombination + IsolationForest。
"""

from __future__ import annotations

from typing import Any

from core.models import AnomalyResult, OrchestratorResult
from core.strategies.base_config_strategy import BaseConfigStrategy


class ReportIntegrityStrategy(BaseConfigStrategy):
    """报表/数据完整性异常检测策略。"""

    DEFAULT_DATA_ADAPTER = {
        "amount_col": "amount",
        "channel_col": "channel",
        "time_col": "pay_time",
    }

    @property
    def name(self) -> str:
        return "report_integrity"

    def _aggregate(
        self,
        anomalies: list[AnomalyResult],
        context: dict[str, Any],
    ) -> OrchestratorResult:
        """汇总结果，保留所有 anomalies，按 severity 排序。"""
        anomalies = sorted(
            anomalies,
            key=lambda x: ({"P2": 0, "P1": 1, "P0": 2}[x.severity.value], x.confidence),
            reverse=True,
        )
        return super()._aggregate(anomalies, context)
