"""
交叉对账检测策略（配置化版本）。

输入：未匹配/已匹配记录对 DataFrame，包含 amount_a / amount_b 等。
Detector 组合：CaliberCluster + FuzzyMatch + SeverityRank + ArrivalTimePredictor。
"""

from __future__ import annotations

from typing import Any

from core.models import AnomalyResult, OrchestratorResult
from core.strategies.base_config_strategy import BaseConfigStrategy


class CrossReconStrategy(BaseConfigStrategy):
    """交叉对账 ML 检测策略。"""

    DEFAULT_DATA_ADAPTER = {
        "amount_a_col": "amount_a",
        "amount_b_col": "amount_b",
        "channel_col": "channel",
        "currency_col": "currency",
    }

    @property
    def name(self) -> str:
        return "cross_recon"

    def _aggregate(
        self,
        anomalies: list[AnomalyResult],
        context: dict[str, Any],
    ) -> OrchestratorResult:
        """汇总结果。"""
        return super()._aggregate(anomalies, context)
