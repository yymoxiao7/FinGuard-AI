"""
罕见组合检测器。

检测今日出现频率显著高于基线的罕见/低频字段组合。
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from core.detectors.base import BaseDetector
from core.models import AnomalyResult, Severity


class RareCombinationDetector(BaseDetector):
    """检测字段组合的罕见模式。"""

    def __init__(
        self,
        combination_fields: tuple[str, ...] = ("channel", "currency"),
        min_support: float = 0.05,
        rare_threshold: float = 0.05,
        ratio_threshold: float = 3.0,
        top_n: int = 10,
        default_severity: str = "P1",
    ) -> None:
        self.combination_fields = combination_fields
        self.min_support = min_support
        self.rare_threshold = rare_threshold
        self.ratio_threshold = ratio_threshold
        self.top_n = top_n
        self.default_severity = Severity(default_severity)

    @property
    def name(self) -> str:
        return "RareCombinationDetector"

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

        baseline_combo = baseline.get("combination_distribution", {})
        if not baseline_combo:
            return []

        valid_fields = [f for f in self.combination_fields if f in data.columns]
        if not valid_fields:
            return []

        combo_counts = data.groupby(valid_fields, dropna=False).size()
        total_today = len(data)

        rare_alerts = []
        for combo, count in combo_counts.items():
            key = "|".join(str(c) for c in (combo if isinstance(combo, tuple) else [combo]))
            today_support = count / total_today
            baseline_info = baseline_combo.get(key)
            baseline_support = baseline_info.get("support", 0) if baseline_info else 0
            baseline_count = baseline_info.get("count", 0) if baseline_info else 0

            is_rare = False
            if baseline_support < self.rare_threshold and today_support >= self.min_support:
                if baseline_support > 0 and today_support / baseline_support >= self.ratio_threshold:
                    is_rare = True
                elif baseline_info is None:
                    is_rare = True

            if is_rare:
                rare_alerts.append({
                    "key": key,
                    "count": int(count),
                    "support": round(today_support, 4),
                    "baseline_count": baseline_count,
                    "baseline_support": round(baseline_support, 4),
                })

        rare_alerts.sort(key=lambda x: x["count"], reverse=True)
        rare_alerts = rare_alerts[: self.top_n]

        return [
            AnomalyResult(
                detector_name=self.name,
                anomaly_type="RARE_COMBINATION",
                severity=self.default_severity,
                confidence=0.75,
                description=(
                    f"罕见组合异常: {item['key']} 今日 {item['count']} 次 "
                    f"({item['support']:.2%})，基线 {item['baseline_count']} 次 "
                    f"({item['baseline_support']:.2%})"
                ),
                suggested_action="检查该组合是否符合业务规则，可能为测试数据、刷单或数据口径错误",
                score=float(item["support"]),
                metadata={
                    "fields": "|".join(valid_fields),
                    "combination": item["key"],
                    "baseline_count": item["baseline_count"],
                    "today_count": item["count"],
                },
                affected_records=[],
            )
            for item in rare_alerts
        ]

    def _get_baseline(self, context: dict[str, Any] | None) -> dict[str, Any] | None:
        if context is None:
            return None
        return context.get("baseline")
