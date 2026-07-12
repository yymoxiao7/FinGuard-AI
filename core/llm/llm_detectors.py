"""
基于 LLM 的 Detector。

利用大模型的推理能力处理边界模糊的业务场景。
"""

from __future__ import annotations

import json
import logging
from typing import Any

import pandas as pd

from core.detectors.base import BaseDetector
from core.llm.client import LLMClient
from core.llm.prompts import Prompts, load_prompt_from_config
from core.models import AnomalyResult, Severity


logger = logging.getLogger(__name__)


class BaseLLMDetector(BaseDetector):
    """LLM Detector 基类。"""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config or {}
        self.llm = LLMClient.from_project_config(self.config.get("project_config"))


class CaliberLLMDetector(BaseLLMDetector):
    """使用 LLM 推断口径模式。"""

    @property
    def name(self) -> str:
        return "CaliberLLMDetector"

    def detect(
        self,
        data: pd.DataFrame,
        context: dict[str, Any] | None = None,
    ) -> list[AnomalyResult]:
        if data.empty:
            return []

        required = {"amount_a", "amount_b", "channel", "currency"}
        if not required.issubset(data.columns):
            return []

        prompt_template = load_prompt_from_config(self.config, "caliber_infer")
        alerts = []

        for _, row in data.head(5).iterrows():
            try:
                prompt = prompt_template.render(
                    internal_amount=float(row["amount_a"]),
                    channel_amount=float(row["amount_b"]),
                    channel=str(row["channel"]),
                    currency=str(row["currency"]),
                )
                result = self.llm.parse_json(prompt)
                alerts.append(
                    AnomalyResult(
                        detector_name=self.name,
                        anomaly_type="LLM_CALIBER_INFERENCE",
                        severity=Severity.P2,
                        confidence=float(result.get("confidence", 0.5)),
                        description=result.get("explanation", ""),
                        suggested_action=result.get("suggested_action", ""),
                        score=float(result.get("confidence", 0.5)),
                        metadata={
                            "inferred_pattern": result.get("inferred_pattern", ""),
                            "channel": str(row["channel"]),
                            "currency": str(row["currency"]),
                            "amount_a": float(row["amount_a"]),
                            "amount_b": float(row["amount_b"]),
                        },
                        affected_records=[row.to_dict()],
                    )
                )
            except Exception as exc:
                logger.warning(f"Caliber LLM inference failed: {exc}")

        return alerts


class RuleSuggestionDetector(BaseLLMDetector):
    """使用 LLM 根据历史差异建议新增规则。"""

    @property
    def name(self) -> str:
        return "RuleSuggestionDetector"

    def detect(
        self,
        data: pd.DataFrame,
        context: dict[str, Any] | None = None,
    ) -> list[AnomalyResult]:
        if data.empty:
            return []

        sample_size = min(10, len(data))
        samples = data.head(sample_size).to_dict(orient="records")

        try:
            prompt_template = load_prompt_from_config(self.config, "rule_suggestion")
            prompt = prompt_template.render(samples=json.dumps(samples, ensure_ascii=False, default=str))
            result = self.llm.parse_json(prompt)

            suggested_rules = result.get("suggested_rules", [])
            return [
                AnomalyResult(
                    detector_name=self.name,
                    anomaly_type="LLM_RULE_SUGGESTION",
                    severity=Severity.P2,
                    confidence=0.7,
                    description=f"LLM 建议新增规则: {rule.get('name', '')}",
                    suggested_action=rule.get("description", ""),
                    score=0.7,
                    metadata={
                        "rule_name": rule.get("name", ""),
                        "condition": rule.get("condition", ""),
                        "severity": rule.get("severity", "P2"),
                    },
                    affected_records=[],
                )
                for rule in suggested_rules
            ]
        except Exception as exc:
            logger.warning(f"Rule suggestion LLM failed: {exc}")
            return []


class CrossModuleCorrelationDetector(BaseLLMDetector):
    """使用 LLM 判断跨模块异常是否同源。"""

    @property
    def name(self) -> str:
        return "CrossModuleCorrelationDetector"

    def detect(
        self,
        data: pd.DataFrame,
        context: dict[str, Any] | None = None,
    ) -> list[AnomalyResult]:
        module_a_alerts = context.get("module_a_alerts", []) if context else []
        module_b_alerts = context.get("module_b_alerts", []) if context else []
        module_c_alerts = context.get("module_c_alerts", []) if context else []

        if not module_a_alerts and not module_b_alerts and not module_c_alerts:
            return []

        try:
            prompt_template = load_prompt_from_config(self.config, "cross_module_correlation")
            prompt = prompt_template.render(
                module_a_alerts=json.dumps(module_a_alerts, ensure_ascii=False, default=str),
                module_b_alerts=json.dumps(module_b_alerts, ensure_ascii=False, default=str),
                module_c_alerts=json.dumps(module_c_alerts, ensure_ascii=False, default=str),
            )
            result = self.llm.parse_json(prompt)

            is_correlated = bool(result.get("is_correlated", False))
            if not is_correlated:
                return []

            return [
                AnomalyResult(
                    detector_name=self.name,
                    anomaly_type="LLM_CROSS_MODULE_CORRELATION",
                    severity=Severity.P1,
                    confidence=float(result.get("confidence", 0.5)),
                    description=result.get("explanation", ""),
                    suggested_action=result.get("suggested_action", ""),
                    score=float(result.get("confidence", 0.5)),
                    metadata={
                        "root_cause_hypothesis": result.get("root_cause_hypothesis", ""),
                        "is_correlated": is_correlated,
                    },
                    affected_records=[],
                )
            ]
        except Exception as exc:
            logger.warning(f"Cross module correlation LLM failed: {exc}")
            return []
