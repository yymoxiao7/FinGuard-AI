"""
Module A 迁移到统一异常检测框架后的测试。
"""

from __future__ import annotations

import pandas as pd
import pytest

from module_a.anomaly_detector import (
    AdaptiveSigmaDetector,
    CUSUMDetector,
    FixedSigmaDetector,
    MultiSourceAnomalyDetector,
    SigmaDetector,
)


class TestLegacyDetectorWrappers:
    """旧版检测器接口兼容测试。"""

    def test_sigma_detector_returns_legacy_format(self) -> None:
        dates = pd.date_range(end="2024-01-01", periods=60, freq="D")
        rates = [0.14 + i * 0.0001 for i in range(59)] + [0.18]
        history = pd.DataFrame({"timestamp": dates, "rate": rates})

        detector = SigmaDetector(rolling_window_days=30, sigma_multiplier=3.0, min_abs_pct=0.01)
        anomalies = detector.detect("CNY/USD", history)
        assert len(anomalies) >= 1
        assert "timestamp" in anomalies[0]
        assert "current_rate" in anomalies[0]
        assert "anomaly_type" in anomalies[0]

    def test_adaptive_sigma_detector_returns_legacy_format(self) -> None:
        dates = pd.date_range(end="2024-01-01", periods=60, freq="D")
        rates = [0.14 + i * 0.0001 for i in range(59)] + [0.18]
        history = pd.DataFrame({"timestamp": dates, "rate": rates})

        detector = AdaptiveSigmaDetector(long_window=30, min_abs_pct=0.0)
        anomalies = detector.detect("CNY/USD", history)
        assert isinstance(anomalies, list)

    def test_fixed_sigma_detector_returns_legacy_format(self) -> None:
        dates = pd.date_range(end="2024-01-01", periods=60, freq="D")
        rates = [0.14 + i * 0.0001 for i in range(59)] + [0.18]
        history = pd.DataFrame({"timestamp": dates, "rate": rates})

        detector = FixedSigmaDetector(long_window=30, sigma_multiplier=3.0, min_abs_pct=0.0)
        anomalies = detector.detect("CNY/USD", history)
        assert isinstance(anomalies, list)

    def test_cusum_detector_returns_legacy_format(self) -> None:
        dates = pd.date_range(end="2024-01-01", periods=60, freq="D")
        rates = [0.14 + i * 0.0001 for i in range(59)] + [0.18]
        history = pd.DataFrame({"timestamp": dates, "rate": rates})

        detector = CUSUMDetector()
        anomalies = detector.detect("CNY/USD", history)
        assert isinstance(anomalies, list)


class TestMultiSourceAnomalyDetectorMigration:
    """MultiSourceAnomalyDetector 迁移测试。"""

    def test_detect_returns_dataframe(self) -> None:
        dates = pd.date_range(end="2024-01-01", periods=60, freq="D")
        rates = [0.14 + i * 0.0001 for i in range(59)] + [0.18]
        history = pd.DataFrame({"timestamp": dates, "rate": rates})

        cv = pd.DataFrame(
            [
                {
                    "currency_pair": "CNY/USD",
                    "timestamp": pd.Timestamp("2024-01-01", tz="UTC"),
                    "num_sources": 3,
                    "mean_rate": 0.146,
                    "max_diff_pct": 0.002,
                    "consensus": True,
                    "anomaly_type": "CONSENSUS",
                }
            ]
        )

        detector = MultiSourceAnomalyDetector(use_enhanced=True)
        result = detector.detect("CNY/USD", history, cv)
        assert isinstance(result, pd.DataFrame)
        expected_cols = {
            "currency_pair",
            "timestamp",
            "rate",
            "expected_lower",
            "expected_upper",
            "anomaly_level",
            "anomaly_type",
            "root_cause",
            "suggested_action",
            "detector_details",
        }
        assert expected_cols.issubset(set(result.columns))

    def test_detect_only_with_empty_history(self) -> None:
        detector = MultiSourceAnomalyDetector(use_enhanced=True)
        result = detector.detect("CNY/USD", pd.DataFrame(), pd.DataFrame())
        assert isinstance(result, pd.DataFrame)

    def test_mode_fixed_supported(self) -> None:
        detector = MultiSourceAnomalyDetector(mode="fixed")
        assert detector.mode == "fixed"

    def test_mode_enhanced_supported(self) -> None:
        detector = MultiSourceAnomalyDetector(mode="enhanced")
        assert detector.mode == "enhanced"

    def test_unsupported_mode_raises(self) -> None:
        with pytest.raises(ValueError):
            MultiSourceAnomalyDetector(mode="invalid")
