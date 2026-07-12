"""
通用 Strategy 基类，封装配置读取、数据准备、Detector 执行、结果聚合。
"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from core.detectors.base import BaseDetector
from core.factories import DetectorFactory
from core.models import AnomalyResult, OrchestratorResult
from core.strategies.base import DetectionStrategy


logger = logging.getLogger(__name__)


class BaseConfigStrategy(DetectionStrategy):
    """
    基于配置的策略基类。

    子类只需定义 name 和默认列名映射，
    通用逻辑（创建 Detector、执行、聚合）由本类处理。
    """

    DEFAULT_DATA_ADAPTER: dict[str, str] = {}

    def run(
        self,
        raw_data: Any,
        context: dict[str, Any] | None = None,
    ) -> OrchestratorResult:
        context = context or {}
        strategy_config = self._get_strategy_config(context)
        data_adapter = strategy_config.get("data_adapter", {})

        # 1. 准备数据
        try:
            data = self._prepare_data(raw_data, data_adapter)
        except Exception as exc:
            logger.exception(f"[{self.name}] Data preparation failed")
            return OrchestratorResult(
                job_id=context.get("job_id", ""),
                strategy_name=self.name,
                anomalies=[],
                status="failed",
                summary={"error": f"Data preparation failed: {exc}"},
            )

        # 2. 创建并执行 Detector
        anomalies: list[AnomalyResult] = []
        detector_status: dict[str, str] = {}

        for detector_cfg in strategy_config.get("detectors", []):
            if not detector_cfg.get("enabled", True):
                continue
            detector = self._create_detector(detector_cfg)
            if detector is None:
                continue
            try:
                results = detector.detect(data, context)
                anomalies.extend(results)
                detector_status[detector.name] = "ok"
                logger.info(f"[{self.name}] Detector {detector.name} found {len(results)} anomalies")
            except Exception as exc:
                logger.exception(f"[{self.name}] Detector {detector_cfg.get('type')} failed: {exc}")
                detector_status[detector_cfg.get("type", "unknown")] = f"failed: {exc}"

        context["detector_status"] = detector_status

        # 3. 聚合
        result = self._aggregate(anomalies, context)
        if any(v.startswith("failed") for v in detector_status.values()):
            result.status = "partial_failure"
        return result

    def _prepare_data(
        self,
        raw_data: Any,
        data_adapter: dict[str, Any],
    ) -> pd.DataFrame:
        """将原始数据转换为 DataFrame。子类可覆盖。"""
        if isinstance(raw_data, pd.DataFrame):
            return raw_data.copy()
        elif isinstance(raw_data, dict):
            return pd.DataFrame(raw_data)
        elif isinstance(raw_data, list):
            return pd.DataFrame(raw_data)
        else:
            raise ValueError(f"Unsupported raw_data type: {type(raw_data)}")

    def _create_detector(
        self,
        detector_cfg: dict[str, Any],
    ) -> BaseDetector | None:
        """根据配置创建 Detector。"""
        try:
            return DetectorFactory.create(
                detector_cfg.get("type", ""),
                detector_cfg.get("params", {}),
            )
        except ImportError as exc:
            logger.warning(
                f"Detector '{detector_cfg.get('type')}' import failed ({exc}), skipping"
            )
            return None
        except Exception as exc:
            logger.exception(f"Failed to create detector {detector_cfg.get('type')}: {exc}")
            return None

    def _aggregate(
        self,
        anomalies: list[AnomalyResult],
        context: dict[str, Any],
    ) -> OrchestratorResult:
        """默认聚合逻辑。子类可覆盖。"""
        by_severity = {"P0": 0, "P1": 0, "P2": 0}
        by_type: dict[str, int] = {}
        for a in anomalies:
            by_severity[a.severity.value] += 1
            by_type[a.anomaly_type] = by_type.get(a.anomaly_type, 0) + 1

        return OrchestratorResult(
            job_id=context.get("job_id", ""),
            strategy_name=self.name,
            anomalies=anomalies,
            summary={
                "total": len(anomalies),
                "by_severity": by_severity,
                "by_type": by_type,
            },
            status="success",
        )

    def _get_adapter_param(self, data_adapter: dict[str, Any], key: str) -> Any:
        """读取 data_adapter 参数，未配置时使用默认值。"""
        return data_adapter.get("params", {}).get(key, self.DEFAULT_DATA_ADAPTER.get(key))
