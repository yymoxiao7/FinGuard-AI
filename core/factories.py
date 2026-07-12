"""
统一异常检测框架：Detector / Strategy 工厂。

根据配置动态创建实例，支持内置类型和自定义 class path。
"""

from __future__ import annotations

import importlib
import logging
from typing import Any

from core.detectors.base import BaseDetector
from core.models import DetectorConfig, StrategyConfig
from core.strategies.base import DetectionStrategy


logger = logging.getLogger(__name__)


class DetectorFactory:
    """Detector 工厂，根据 type 或 class path 创建实例。"""

    BUILTIN_DETECTORS: dict[str, str] = {
        "zscore": "core.detectors.zscore.ZScoreDetector",
        "cusum": "core.detectors.cusum.CUSUMDetector",
        "volatility_ratio": "core.detectors.volatility_ratio.VolatilityRatioDetector",
        "completeness_drift": "core.detectors.completeness_drift.CompletenessDriftDetector",
        "psi": "core.detectors.psi.PSIDetector",
        "mean_shift": "core.detectors.mean_shift.MeanShiftDetector",
        "channel_drift": "core.detectors.channel_drift.ChannelDriftDetector",
        "time_pattern": "core.detectors.time_pattern.TimePatternDetector",
        "rare_combination": "core.detectors.rare_combination.RareCombinationDetector",
        "isolation_forest": "core.detectors.isolation_forest.IsolationForestDetector",
        "caliber_cluster": "core.detectors.caliber_cluster.CaliberClusterDetector",
        "fuzzy_match": "core.detectors.fuzzy_match.FuzzyMatchDetector",
        "severity_rank": "core.detectors.severity_rank.SeverityRankDetector",
        "root_cause_cluster": "core.detectors.root_cause_cluster.RootCauseClusterDetector",
        "arrival_time_predictor": "core.detectors.arrival_time_predictor.ArrivalTimePredictor",
        "caliber_llm": "core.llm.llm_detectors.CaliberLLMDetector",
        "rule_suggestion": "core.llm.llm_detectors.RuleSuggestionDetector",
        "cross_module_correlation": "core.llm.llm_detectors.CrossModuleCorrelationDetector",
    }

    @classmethod
    def create(cls, detector_type: str, params: dict[str, Any] | None = None) -> BaseDetector:
        """
        创建 Detector 实例。

        Args:
            detector_type: 内置 type 名称或完整 class path。
            params: 构造函数参数。

        Returns:
            BaseDetector 实例
        """
        params = params or {}
        class_path = cls.BUILTIN_DETECTORS.get(detector_type, detector_type)
        detector_cls = cls._import_class(class_path)
        return detector_cls(**params)

    @classmethod
    def create_from_config(cls, config: DetectorConfig) -> BaseDetector | None:
        """从 DetectorConfig 创建实例。"""
        if not config.enabled:
            return None
        return cls.create(config.type, config.params)

    @classmethod
    def register_builtin(cls, name: str, class_path: str) -> None:
        """注册新的内置 Detector。"""
        cls.BUILTIN_DETECTORS[name] = class_path

    @staticmethod
    def _import_class(class_path: str) -> type:
        """从字符串路径动态导入类。"""
        if "." not in class_path:
            raise ValueError(f"Invalid class path: {class_path}")
        module_path, class_name = class_path.rsplit(".", 1)
        try:
            module = importlib.import_module(module_path)
        except ImportError as exc:
            raise ImportError(f"Failed to import module {module_path}: {exc}") from exc
        if not hasattr(module, class_name):
            raise AttributeError(f"Module {module_path} has no class {class_name}")
        return getattr(module, class_name)


class StrategyFactory:
    """Strategy 工厂。"""

    BUILTIN_STRATEGIES: dict[str, str] = {
        "exchange_rate": "core.strategies.exchange_rate.ExchangeRateStrategy",
        "report_integrity": "core.strategies.report_integrity.ReportIntegrityStrategy",
        "cross_recon": "core.strategies.cross_recon.CrossReconStrategy",
    }

    @classmethod
    def create(cls, strategy_type: str, params: dict[str, Any] | None = None) -> DetectionStrategy:
        """创建 Strategy 实例。"""
        params = params or {}
        class_path = cls.BUILTIN_STRATEGIES.get(strategy_type, strategy_type)
        strategy_cls = cls._import_class(class_path)
        return strategy_cls(**params)

    @classmethod
    def create_from_config(cls, config: StrategyConfig) -> DetectionStrategy:
        """从 StrategyConfig 创建实例。"""
        return cls.create(config.type)

    @classmethod
    def register_builtin(cls, name: str, class_path: str) -> None:
        """注册新的内置 Strategy。"""
        cls.BUILTIN_STRATEGIES[name] = class_path

    @staticmethod
    def _import_class(class_path: str) -> type:
        """从字符串路径动态导入类。"""
        if "." not in class_path:
            raise ValueError(f"Invalid class path: {class_path}")
        module_path, class_name = class_path.rsplit(".", 1)
        try:
            module = importlib.import_module(module_path)
        except ImportError as exc:
            raise ImportError(f"Failed to import module {module_path}: {exc}") from exc
        if not hasattr(module, class_name):
            raise AttributeError(f"Module {module_path} has no class {class_name}")
        return getattr(module, class_name)
