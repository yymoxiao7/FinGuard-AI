"""
统一异常检测框架：Orchestrator 调度器。

读取 detection_config.yaml，按 Strategy 组装 Detector，执行检测，汇总结果。
"""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any

from core.config_loader import get_strategy_config, load_merged_config
from core.factories import StrategyFactory
from core.models import (
    AlertRule,
    AnomalyResult,
    DetectionConfig,
    OrchestratorResult,
    Severity,
    StrategyConfig,
)
from core.strategies.base import DetectionStrategy


logger = logging.getLogger(__name__)


class Orchestrator:
    """
    统一异常检测调度器。

    典型用法：
        orchestrator = Orchestrator("detection_config.yaml")
        result = orchestrator.run("cross_reconciliation", raw_data, context={...})
    """

    def __init__(
        self,
        config: dict[str, Any] | str | Path | None = None,
    ) -> None:
        """
        Args:
            config: 配置字典、detection_config.yaml 路径，或 None 时自动加载。
        """
        if isinstance(config, (str, Path)):
            self.config = load_merged_config(config)
        elif isinstance(config, dict):
            self.config = config
        else:
            self.config = load_merged_config()

        self.detection_config = self._parse_detection_config(self.config)

    def run(
        self,
        strategy_name: str,
        raw_data: Any,
        context: dict[str, Any] | None = None,
    ) -> OrchestratorResult:
        """
        执行一次完整检测任务。

        Args:
            strategy_name: 策略名称，如 "cross_reconciliation"
            raw_data: 原始输入数据
            context: 可选上下文，可包含 baseline、job_id 等

        Returns:
            OrchestratorResult
        """
        context = context or {}
        if "job_id" not in context:
            context["job_id"] = str(uuid.uuid4())[:8]

        strategy_cfg = get_strategy_config(self.config, strategy_name)
        if strategy_cfg is None:
            logger.error(f"Strategy '{strategy_name}' not found in detection config")
            return OrchestratorResult(
                job_id=context["job_id"],
                strategy_name=strategy_name,
                anomalies=[],
                status="failed",
                summary={"error": f"Strategy '{strategy_name}' not found"},
            )

        parsed_cfg = self._parse_strategy_config(strategy_cfg)
        if not parsed_cfg.enabled:
            logger.info(f"Strategy '{strategy_name}' is disabled")
            return OrchestratorResult(
                job_id=context["job_id"],
                strategy_name=strategy_name,
                anomalies=[],
                status="success",
                summary={"total": 0, "note": "strategy disabled"},
            )

        # 将策略配置注入上下文
        context["strategy_config"] = strategy_cfg
        context["global_config"] = self.config

        # 创建并执行 Strategy
        try:
            strategy = StrategyFactory.create(parsed_cfg.type)
            result = strategy.run(raw_data, context)
        except Exception as exc:
            logger.exception(f"Strategy execution failed: {exc}")
            return OrchestratorResult(
                job_id=context["job_id"],
                strategy_name=strategy_name,
                anomalies=[],
                status="failed",
                summary={"error": f"Strategy execution failed: {exc}"},
            )

        result.job_id = context["job_id"]

        # 告警规则判断
        triggered_alerts = self._evaluate_alert_rules(parsed_cfg.alert_rules, result)
        result.alerts = triggered_alerts

        return result

    def list_strategies(self) -> list[str]:
        """列出配置中所有策略名称。"""
        return [s.name for s in self.detection_config.strategies]

    def _evaluate_alert_rules(
        self,
        rules: list[AlertRule],
        result: OrchestratorResult,
    ) -> list[AlertRule]:
        """评估告警规则。"""
        triggered: list[AlertRule] = []
        for rule in rules:
            if self._match_alert_rule(rule.condition, result):
                triggered.append(rule)
                logger.info(f"Alert rule triggered: {rule.condition} -> {rule.action}")
        return triggered

    @staticmethod
    def _match_alert_rule(condition: str, result: OrchestratorResult) -> bool:
        """简单告警规则匹配。"""
        condition = condition.strip().lower()
        anomalies = result.anomalies

        if condition == "any_anomaly":
            return len(anomalies) > 0
        if condition == "any_p0":
            return any(a.severity == Severity.P0 for a in anomalies)
        if condition == "any_detector_fails":
            return result.status == "partial_failure"
        if condition == "two_of_three_fail":
            return False
        if condition.startswith("psi"):
            try:
                threshold = float(condition.split(" > ")[1])
                psi_scores = [
                    float(a.score or 0)
                    for a in anomalies
                    if a.anomaly_type == "PSI_DRIFT"
                ]
                return any(score > threshold for score in psi_scores)
            except (IndexError, ValueError):
                return False
        if condition.startswith("fuzzy_match_score"):
            try:
                threshold = float(condition.split(" < ")[1])
                scores = [
                    float(a.score or 1.0)
                    for a in anomalies
                    if a.anomaly_type == "FUZZY_MATCH_CANDIDATE"
                ]
                return any(score < threshold for score in scores)
            except (IndexError, ValueError):
                return False
        return False

    @staticmethod
    def _parse_detection_config(config: dict[str, Any]) -> DetectionConfig:
        """解析配置为结构化对象。"""
        version = config.get("version", "1.0")
        strategies = []
        for strategy_cfg in config.get("strategies", []):
            strategies.append(Orchestrator._parse_strategy_config(strategy_cfg))
        return DetectionConfig(
            version=version,
            strategies=strategies,
            global_params=config.get("global_params", {}),
        )

    @staticmethod
    def _parse_strategy_config(strategy_cfg: dict[str, Any]) -> StrategyConfig:
        """解析单个策略配置。"""
        detectors = [
            {
                "type": d.get("type", ""),
                "params": d.get("params", {}),
                "enabled": d.get("enabled", True),
            }
            for d in strategy_cfg.get("detectors", [])
        ]
        alert_rules = [
            AlertRule(
                condition=r.get("condition", ""),
                action=r.get("action", ""),
                params=r.get("params", {}),
            )
            for r in strategy_cfg.get("alert_rules", [])
        ]
        return StrategyConfig(
            name=strategy_cfg.get("name", ""),
            type=strategy_cfg.get("type", strategy_cfg.get("name", "")),
            business_scene=strategy_cfg.get("business_scene", ""),
            description=strategy_cfg.get("description", ""),
            data_adapter=strategy_cfg.get("data_adapter", {"type": "auto"}),
            detectors=detectors,
            alert_rules=alert_rules,
            enabled=strategy_cfg.get("enabled", True),
        )
