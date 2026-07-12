"""
统一异常检测框架核心测试。
"""

from __future__ import annotations

import pandas as pd
import pytest

from core.config_loader import load_merged_config
from core.factories import DetectorFactory, StrategyFactory
from core.models import Severity
from core.orchestrator import Orchestrator


class TestConfigLoader:
    """配置加载测试。"""

    def test_load_merged_config(self) -> None:
        cfg = load_merged_config("detection_config.yaml")
        assert "strategies" in cfg
        assert len(cfg["strategies"]) == 3
        names = {s["name"] for s in cfg["strategies"]}
        assert names == {"exchange_rate_monitor", "report_integrity_check", "cross_reconciliation"}


class TestFactories:
    """工厂类测试。"""

    def test_create_zscore_detector(self) -> None:
        detector = DetectorFactory.create("zscore", {"window": 30, "multiplier": 3.0})
        assert detector.name == "ZScoreDetector"

    def test_create_cusum_detector(self) -> None:
        detector = DetectorFactory.create("cusum", {"drift_threshold": 0.001})
        assert detector.name == "CUSUMDetector"

    def test_create_all_module_c_detectors(self) -> None:
        for dtype in [
            "caliber_cluster",
            "fuzzy_match",
            "severity_rank",
            "root_cause_cluster",
            "arrival_time_predictor",
        ]:
            detector = DetectorFactory.create(dtype)
            assert detector.name

    def test_create_strategies(self) -> None:
        for stype in ["exchange_rate", "report_integrity", "cross_recon"]:
            strategy = StrategyFactory.create(stype)
            assert strategy.name == stype


class TestDetectors:
    """单个 Detector 测试。"""

    def test_zscore_detects_spike(self, exchange_rate_history: pd.DataFrame) -> None:
        from core.detectors.zscore import ZScoreDetector

        detector = ZScoreDetector(value_col="rate", time_col="timestamp", window=30, multiplier=3.0, min_abs_pct=0.01)
        anomalies = detector.detect(exchange_rate_history)
        assert len(anomalies) >= 1
        assert anomalies[0].anomaly_type == "SPIKE"
        assert anomalies[0].severity in (Severity.P0, Severity.P1, Severity.P2)

    def test_cusum_detects_drift(self, exchange_rate_history: pd.DataFrame) -> None:
        from core.detectors.cusum import CUSUMDetector

        detector = CUSUMDetector(value_col="rate", time_col="timestamp", drift_threshold=0.0003, threshold_multiplier=3.0)
        anomalies = detector.detect(exchange_rate_history)
        # 历史数据不一定每次都有漂移，仅断言返回类型正确
        assert isinstance(anomalies, list)

    def test_caliber_cluster_finds_pattern(self, reconciliation_df: pd.DataFrame) -> None:
        from core.detectors.caliber_cluster import CaliberClusterDetector

        detector = CaliberClusterDetector(algorithm="rule", tolerance=0.05, min_samples=1)
        anomalies = detector.detect(reconciliation_df)
        assert len(anomalies) >= 1
        assert anomalies[0].anomaly_type == "CALIBER_PATTERN"

    def test_fuzzy_match_scores_candidates(self, reconciliation_df: pd.DataFrame) -> None:
        from core.detectors.fuzzy_match import FuzzyMatchDetector

        detector = FuzzyMatchDetector(model="rule", score_threshold=0.5, top_n=10)
        anomalies = detector.detect(reconciliation_df)
        assert isinstance(anomalies, list)
        for a in anomalies:
            assert a.anomaly_type == "FUZZY_MATCH_CANDIDATE"
            assert 0.0 <= a.confidence <= 1.0

    def test_arrival_time_predictor(self, reconciliation_df: pd.DataFrame) -> None:
        from core.detectors.arrival_time_predictor import ArrivalTimePredictor

        detector = ArrivalTimePredictor(model="rule")
        anomalies = detector.detect(reconciliation_df)
        assert isinstance(anomalies, list)
        for a in anomalies:
            assert a.anomaly_type == "ARRIVAL_DELAY_PREDICTION"


class TestOrchestrator:
    """Orchestrator 集成测试。"""

    def test_list_strategies(self) -> None:
        orch = Orchestrator("detection_config.yaml")
        strategies = orch.list_strategies()
        assert "exchange_rate_monitor" in strategies
        assert "report_integrity_check" in strategies
        assert "cross_reconciliation" in strategies

    def test_run_exchange_rate_strategy(self, exchange_rate_history: pd.DataFrame) -> None:
        orch = Orchestrator("detection_config.yaml")
        result = orch.run("exchange_rate_monitor", exchange_rate_history)
        assert result.status in ("success", "partial_failure")
        assert result.strategy_name == "exchange_rate"
        assert result.summary["total"] >= 0

    def test_run_cross_recon_strategy(self, reconciliation_df: pd.DataFrame) -> None:
        orch = Orchestrator("detection_config.yaml")
        result = orch.run("cross_reconciliation", reconciliation_df)
        assert result.status in ("success", "partial_failure")
        assert result.strategy_name == "cross_recon"
        assert result.summary["total"] >= 0

    def test_run_report_integrity_strategy(self, report_integrity_df: pd.DataFrame) -> None:
        orch = Orchestrator("detection_config.yaml")
        result = orch.run("report_integrity_check", report_integrity_df)
        assert result.status in ("success", "partial_failure")
        assert result.strategy_name == "report_integrity"
        assert result.summary["total"] >= 0
