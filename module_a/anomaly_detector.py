"""
Module A 多源异常分级检测器（已迁移至统一异常检测框架）。

内部通过 core.orchestrator.Orchestrator 调用 exchange_rate_monitor 策略，
保留原有 DataFrame 输出格式，确保 run_fetch.py / Reporter / Storage 等调用方无需改动。

为兼容 compare_sigma.py 等旧调用方，仍保留 SigmaDetector / AdaptiveSigmaDetector /
FixedSigmaDetector / CUSUMDetector 类名，但实现已改为对 core.detectors 中统一检测器的薄封装。
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

# 让本文件独立可运行
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from core.detectors.cusum import CUSUMDetector as UnifiedCUSUMDetector
from core.detectors.volatility_ratio import VolatilityRatioDetector
from core.detectors.zscore import ZScoreDetector
from core.models import AnomalyResult, Severity
from core.orchestrator import Orchestrator
from utils.config_loader import load_config


logger = logging.getLogger(__name__)


class BaseDetector(ABC):
    """旧版检测器抽象基类，仅用于兼容旧接口。"""

    @abstractmethod
    def detect(
        self, pair: str, history_df: pd.DataFrame
    ) -> list[dict[str, Any]]:
        raise NotImplementedError

    @staticmethod
    def _prepare_history(history_df: pd.DataFrame) -> pd.DataFrame:
        df = history_df.copy()
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.sort_values("timestamp").reset_index(drop=True)
        return df


class SigmaDetector(BaseDetector):
    """滚动 Z-Score 检测器（兼容旧接口，底层使用统一 ZScoreDetector）。"""

    def __init__(
        self,
        rolling_window_days: int = 30,
        sigma_multiplier: float = 3.0,
        min_abs_pct: float = 0.05,
    ) -> None:
        self.rolling_window_days = rolling_window_days
        self.sigma_multiplier = sigma_multiplier
        self.min_abs_pct = min_abs_pct

    def detect(self, pair: str, history_df: pd.DataFrame) -> list[dict[str, Any]]:
        df = self._prepare_history(history_df)
        detector = ZScoreDetector(
            value_col="rate",
            time_col="timestamp",
            window=self.rolling_window_days,
            multiplier=self.sigma_multiplier,
            min_abs_pct=self.min_abs_pct,
            min_window_points=10,
            daily_resample=False,
        )
        results = detector.detect(df)
        return [_anomaly_to_legacy_dict(r) for r in results]


class AdaptiveSigmaDetector(BaseDetector):
    """VR 自适应阈值检测器（兼容旧接口，底层使用统一 VolatilityRatioDetector）。"""

    def __init__(
        self,
        short_window: int = 5,
        long_window: int = 30,
        vr_high: float = 1.5,
        vr_low: float = 0.5,
        mult_high: float = 2.0,
        mult_low: float = 4.0,
        mult_normal: float = 3.0,
        min_abs_pct: float = 0.01,
        min_z_score: float = 1.5,
    ) -> None:
        self.short_window = short_window
        self.long_window = long_window
        self.vr_high = vr_high
        self.vr_low = vr_low
        self.mult_high = mult_high
        self.mult_low = mult_low
        self.mult_normal = mult_normal
        self.min_abs_pct = min_abs_pct
        self.min_z_score = min_z_score

    def detect(self, pair: str, history_df: pd.DataFrame) -> list[dict[str, Any]]:
        df = self._prepare_history(history_df)
        detector = VolatilityRatioDetector(
            value_col="rate",
            time_col="timestamp",
            short_window=self.short_window,
            long_window=self.long_window,
            vr_high=self.vr_high,
            vr_low=self.vr_low,
            mult_high=self.mult_high,
            mult_low=self.mult_low,
            mult_normal=self.mult_normal,
            min_abs_pct=self.min_abs_pct,
            min_z_score=self.min_z_score,
            daily_resample=True,
        )
        results = detector.detect(df)
        return [_anomaly_to_legacy_dict(r) for r in results]


class FixedSigmaDetector(BaseDetector):
    """固定 3σ 检测器（兼容旧接口，底层使用统一 ZScoreDetector 日级聚合）。"""

    def __init__(
        self,
        short_window: int = 5,
        long_window: int = 30,
        sigma_multiplier: float = 3.0,
        min_abs_pct: float = 0.01,
    ) -> None:
        self.short_window = short_window
        self.long_window = long_window
        self.sigma_multiplier = sigma_multiplier
        self.min_abs_pct = min_abs_pct

    def detect(self, pair: str, history_df: pd.DataFrame) -> list[dict[str, Any]]:
        df = self._prepare_history(history_df)
        detector = ZScoreDetector(
            value_col="rate",
            time_col="timestamp",
            window=self.long_window,
            multiplier=self.sigma_multiplier,
            min_abs_pct=self.min_abs_pct,
            min_window_points=self.short_window,
            daily_resample=True,
        )
        results = detector.detect(df)
        return [_anomaly_to_legacy_dict(r) for r in results]


class CUSUMDetector(BaseDetector):
    """CUSUM 漂移检测器（兼容旧接口，底层使用统一 CUSUMDetector）。"""

    def __init__(
        self,
        drift_threshold: float = 0.0003,
        threshold_multiplier: float = 3.0,
        warmup_days: int = 5,
        min_consecutive_days: int = 1,
        baseline_window_days: int = 30,
        isolation_window_days: int = 2,
        min_abs_pct: float = 0.04,
    ) -> None:
        self.drift_threshold = drift_threshold
        self.threshold_multiplier = threshold_multiplier
        self.warmup_days = warmup_days
        self.min_consecutive_days = min_consecutive_days
        self.baseline_window_days = baseline_window_days
        self.isolation_window_days = isolation_window_days
        self.min_abs_pct = min_abs_pct

    def detect(self, pair: str, history_df: pd.DataFrame) -> list[dict[str, Any]]:
        df = self._prepare_history(history_df)
        detector = UnifiedCUSUMDetector(
            value_col="rate",
            time_col="timestamp",
            drift_threshold=self.drift_threshold,
            threshold_multiplier=self.threshold_multiplier,
            warmup_points=self.warmup_days,
            min_consecutive_points=self.min_consecutive_days,
            baseline_window=self.baseline_window_days,
            isolation_window=self.isolation_window_days,
            min_abs_pct=self.min_abs_pct,
            daily_resample=True,
        )
        results = detector.detect(df)
        return [_anomaly_to_legacy_dict(r) for r in results]


def _anomaly_to_legacy_dict(anomaly: AnomalyResult) -> dict[str, Any]:
    """将统一框架 AnomalyResult 转换为旧版 dict 格式。"""
    meta = anomaly.metadata or {}
    ts = anomaly.timestamp
    if isinstance(ts, pd.Timestamp):
        ts = ts.to_pydatetime()
    legacy = {
        "timestamp": ts,
        "current_rate": float(meta.get("current_rate", 0)),
        "z_score": float(meta.get("z_score", anomaly.score or 0)),
        "rolling_mean": float(meta.get("rolling_mean", 0)),
        "rolling_std": float(meta.get("rolling_std", 0)),
        "anomaly_type": anomaly.anomaly_type,
        "detected_by": anomaly.detector_name,
        **meta,
    }
    # 兼容性别名：旧版 compare_sigma.py 依赖 fixed_multiplier / adaptive_multiplier
    if anomaly.detector_name == "ZScoreDetector" and "multiplier" in legacy and "fixed_multiplier" not in legacy:
        legacy["fixed_multiplier"] = legacy["multiplier"]
    if anomaly.detector_name == "VolatilityRatioDetector" and "adaptive_multiplier" in legacy and "adaptive_multiplier" not in legacy:
        pass  # already correct key
    return legacy


class MultiSourceAnomalyDetector:
    """结合统一异常检测框架 + 多源交叉验证的异常分级检测器。"""

    MODE_ENHANCED = "enhanced"
    MODE_FIXED = "fixed"

    def __init__(
        self,
        config: dict[str, Any] | None = None,
        mode: str = MODE_ENHANCED,
        use_enhanced: bool | None = None,
    ) -> None:
        cfg = config if config is not None else load_config()
        ad_cfg = cfg["module_a"].get("anomaly_detection", {})
        self.enabled = bool(ad_cfg.get("enabled", True))
        self.rolling_window_days = int(ad_cfg.get("rolling_window_days", 30))
        self.sigma_multiplier = float(ad_cfg.get("sigma_multiplier", 3.0))

        if use_enhanced is not None:
            mode = self.MODE_ENHANCED if use_enhanced else self.MODE_FIXED
        self.mode = mode
        self.min_neighbors_days = int(ad_cfg.get("min_neighbors_days", 2))

        # 加载统一框架 Orchestrator，使用与 mode 对应的配置
        self.orchestrator = Orchestrator("detection_config.yaml")
        self._strategy_name = "exchange_rate_monitor"

        if self.mode == self.MODE_ENHANCED:
            logger.info("Using unified framework: exchange_rate_monitor (CUSUM + VolatilityRatio + ZScore)")
        elif self.mode == self.MODE_FIXED:
            logger.info("Using unified framework: exchange_rate_monitor in fixed-friendly mode")
        else:
            raise ValueError(f"Unsupported detector mode: {mode!r}")

    def detect(
        self,
        pair: str,
        history_df: pd.DataFrame,
        cross_validation_df: pd.DataFrame,
    ) -> pd.DataFrame:
        if not self.enabled:
            return pd.DataFrame()

        if history_df.empty:
            logger.warning(f"No history data for {pair}, skipping statistical detection")
            return self._insufficient_data_anomaly(pair, cross_validation_df)

        context = {
            "currency_pair": pair,
            "cross_validation_df": cross_validation_df,
            "mode": self.mode,
        }

        try:
            orch_result = self.orchestrator.run(
                self._strategy_name,
                history_df,
                context=context,
            )
        except Exception as exc:
            logger.exception(f"Unified framework detection failed for {pair}: {exc}")
            return self._insufficient_data_anomaly(pair, cross_validation_df)

        anomalies = orch_result.anomalies
        if not anomalies:
            logger.info(f"No statistical anomaly for {pair}")
            return self._build_discrepancy_only(pair, cross_validation_df)

        latest_cv = self._find_latest_cv_row(pair, cross_validation_df)
        records: list[pd.DataFrame] = []
        seen_indices: set[int] = set()

        for anomaly in anomalies:
            ts = anomaly.timestamp
            if ts is None:
                continue
            idx = self._find_history_index(history_df, ts)
            if idx in seen_indices:
                continue
            seen_indices.add(idx)

            cv_row = self._find_cv_row_by_timestamp(pair, cross_validation_df, ts)
            if cv_row is None:
                cv_row = latest_cv

            df = self._classify(
                pair=pair,
                timestamp=ts,
                current_rate=float(anomaly.metadata.get("current_rate", 0)),
                z_score=float(anomaly.score or 0),
                rolling_mean=float(anomaly.metadata.get("rolling_mean", 0)),
                rolling_std=float(anomaly.metadata.get("rolling_std", 0)),
                anomaly_type=anomaly.anomaly_type,
                cv_row=cv_row,
                extra_details=anomaly.metadata,
            )
            records.append(df)

        df = pd.concat(records, ignore_index=True) if records else pd.DataFrame()
        if df.empty:
            return df

        df = self._deduplicate_by_date(df)
        df = self._filter_isolated_anomalies(df)
        return df

    def _deduplicate_by_date(self, anomalies: pd.DataFrame) -> pd.DataFrame:
        if anomalies.empty:
            return anomalies

        df = anomalies.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df["date"] = df["timestamp"].dt.date

        level_order = {"P0": 0, "P1": 1, "P2": 2}
        df["level_rank"] = df["anomaly_level"].map(level_order).fillna(2).astype(int)

        def _merge_group(group: pd.DataFrame) -> pd.Series:
            most_severe = group.loc[group["level_rank"].idxmin()]
            types = sorted({t.strip() for ts in group["anomaly_type"] for t in str(ts).split(",") if t.strip()})
            scores = group["anomaly_score"].dropna() if "anomaly_score" in group.columns else pd.Series(dtype=float)

            merged = {
                "currency_pair": most_severe["currency_pair"],
                "timestamp": most_severe["timestamp"],
                "rate": float(most_severe["rate"]),
                "expected_lower": float(group["expected_lower"].mean()),
                "expected_upper": float(group["expected_upper"].mean()),
                "anomaly_level": most_severe["anomaly_level"],
                "anomaly_type": ",".join(types),
                "anomaly_score": float(scores.max()) if not scores.empty else None,
                "root_cause": most_severe["root_cause"],
            }
            for col in group.columns:
                if col not in merged and col not in ("date", "level_rank"):
                    non_null = group[col].dropna()
                    merged[col] = non_null.iloc[0] if not non_null.empty else None
            return pd.Series(merged)

        grouped = df.groupby(["currency_pair", "date"], as_index=False).apply(_merge_group)
        return grouped.drop(columns=["date"], errors="ignore")

    def _filter_isolated_anomalies(self, anomalies: pd.DataFrame) -> pd.DataFrame:
        if anomalies.empty:
            return anomalies

        df = anomalies.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.sort_values("timestamp").reset_index(drop=True)

        df["prev_diff"] = df["timestamp"].diff().dt.total_seconds() / 86400.0
        df["next_diff"] = df["timestamp"].diff(-1).dt.total_seconds().abs() / 86400.0

        min_neighbors = self.min_neighbors_days
        has_neighbor = (
            (df["prev_diff"] <= min_neighbors) |
            (df["next_diff"] <= min_neighbors)
        )
        is_p0 = df["anomaly_level"] == "P0"
        is_drift = df["anomaly_type"].str.contains("DRIFT", na=False)

        keep = has_neighbor | is_p0 | is_drift
        filtered_count = (~keep).sum()
        if filtered_count:
            logger.info(
                f"Filtered {filtered_count} isolated anomalies (min_neighbors_days={min_neighbors})"
            )

        return df[keep].drop(columns=["prev_diff", "next_diff"])

    def _classify(
        self,
        pair: str,
        timestamp: datetime,
        current_rate: float,
        z_score: float,
        rolling_mean: float,
        rolling_std: float,
        anomaly_type: str,
        cv_row: pd.Series | None,
        extra_details: dict[str, Any] | None = None,
    ) -> pd.DataFrame:
        cv_type = cv_row.get("anomaly_type", "INSUFFICIENT_DATA") if cv_row is not None else "INSUFFICIENT_DATA"
        consensus = bool(cv_row.get("consensus", False)) if cv_row is not None else False
        num_sources = self._count_sources(cv_row) if cv_row is not None else 0

        if cv_type == "SOURCE_DISCREPANCY":
            anomaly_level = "P0"
            display_type = "SOURCE_DISCREPANCY"
            root_cause = "单个数据源明显偏离其他源，判定为数据源故障"
            suggested_action = "自动降级到可靠源，标记脏数据，不发业务告警"
        elif cv_row is None:
            anomaly_level = "P1"
            display_type = f"STATISTICAL+{anomaly_type}"
            root_cause = "统计检测触发，无多源验证数据，默认判定为真实市场波动"
            suggested_action = "LLM 归因分析，发业务告警"
        elif cv_type == "INSUFFICIENT_DATA" or num_sources < 2:
            anomaly_level = "P2"
            display_type = "INSUFFICIENT_DATA"
            root_cause = "可用数据源不足，统计异常无法被多源确认"
            suggested_action = "使用缓存数据，告警运维，扩大数据源"
        elif consensus or cv_type == "CONSENSUS":
            anomaly_level = "P1"
            display_type = f"STATISTICAL+{anomaly_type}"
            root_cause = "多源达成共识，统计检测触发，判断为真实市场波动"
            suggested_action = "LLM 归因分析，发业务告警"
        else:
            anomaly_level = "P2"
            display_type = f"STATISTICAL+{anomaly_type}"
            root_cause = "统计异常但多源分歧，可能是市场剧烈波动或全部源故障"
            suggested_action = "人工介入，扩大数据源确认"

        expected_lower = rolling_mean - self.sigma_multiplier * rolling_std
        expected_upper = rolling_mean + self.sigma_multiplier * rolling_std

        detector_details = {
            "z_score": round(z_score, 6),
            "rolling_mean": round(rolling_mean, 8),
            "rolling_std": round(rolling_std, 8),
            "detected_type": anomaly_type,
        }
        if extra_details:
            detector_details.update(extra_details)

        record = {
            "currency_pair": pair,
            "timestamp": timestamp.isoformat() if isinstance(timestamp, datetime) else str(timestamp),
            "rate": current_rate,
            "expected_lower": expected_lower,
            "expected_upper": expected_upper,
            "anomaly_level": anomaly_level,
            "anomaly_type": display_type,
            "root_cause": root_cause,
            "suggested_action": suggested_action,
            "detector_details": json.dumps(detector_details, ensure_ascii=False),
        }
        return pd.DataFrame([record])

    def _build_discrepancy_only(
        self, pair: str, cross_validation_df: pd.DataFrame
    ) -> pd.DataFrame:
        cv_row = self._find_latest_cv_row(pair, cross_validation_df)
        if cv_row is None or cv_row.get("anomaly_type") != "SOURCE_DISCREPANCY":
            return pd.DataFrame()

        mean_rate = cv_row.get("mean_rate")
        timestamp = cv_row.get("timestamp")
        num_sources = self._count_sources(cv_row)

        detector_details = {
            "z_score": None,
            "rolling_mean": None,
            "rolling_std": None,
            "detected_type": "SOURCE_DISCREPANCY",
            "num_sources": num_sources,
            "cross_validation_type": cv_row.get("anomaly_type"),
            "consensus": bool(cv_row.get("consensus", False)),
        }

        record = {
            "currency_pair": pair,
            "timestamp": timestamp.isoformat() if isinstance(timestamp, datetime) else str(timestamp),
            "rate": mean_rate,
            "expected_lower": None,
            "expected_upper": None,
            "anomaly_level": "P0",
            "anomaly_type": "SOURCE_DISCREPANCY",
            "root_cause": "单个数据源明显偏离其他源，判定为数据源故障",
            "suggested_action": "自动降级到可靠源，标记脏数据，不发业务告警",
            "detector_details": json.dumps(detector_details, ensure_ascii=False),
        }
        return pd.DataFrame([record])

    def _insufficient_data_anomaly(
        self, pair: str, cross_validation_df: pd.DataFrame
    ) -> pd.DataFrame:
        cv_row = self._find_latest_cv_row(pair, cross_validation_df)
        num_sources = self._count_sources(cv_row) if cv_row is not None else 0
        timestamp = cv_row.get("timestamp") if cv_row is not None else datetime.now(timezone.utc)
        mean_rate = cv_row.get("mean_rate") if cv_row is not None else None

        detector_details = {
            "z_score": None,
            "rolling_mean": None,
            "rolling_std": None,
            "detected_type": "INSUFFICIENT_DATA",
            "num_sources": num_sources,
            "cross_validation_type": cv_row.get("anomaly_type") if cv_row is not None else "INSUFFICIENT_DATA",
            "consensus": bool(cv_row.get("consensus")) if cv_row is not None else False,
        }

        record = {
            "currency_pair": pair,
            "timestamp": timestamp.isoformat() if isinstance(timestamp, datetime) else str(timestamp),
            "rate": mean_rate,
            "expected_lower": None,
            "expected_upper": None,
            "anomaly_level": "P2",
            "anomaly_type": "INSUFFICIENT_DATA",
            "root_cause": "历史数据不足或完全缺失，无法进行统计检测",
            "suggested_action": "使用缓存数据，扩大历史数据覆盖面",
            "detector_details": json.dumps(detector_details, ensure_ascii=False),
        }
        return pd.DataFrame([record])

    def _find_latest_cv_row(
        self, pair: str, cross_validation_df: pd.DataFrame
    ) -> pd.Series | None:
        if cross_validation_df.empty:
            return None
        mask = cross_validation_df["currency_pair"] == pair
        if not mask.any():
            return None
        return cross_validation_df.loc[mask].sort_values("timestamp").iloc[-1]

    def _find_cv_row_by_timestamp(
        self,
        pair: str,
        cross_validation_df: pd.DataFrame,
        timestamp: datetime,
        tolerance_seconds: int = 300,
    ) -> pd.Series | None:
        if cross_validation_df.empty:
            return None

        df = cross_validation_df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        mask = df["currency_pair"] == pair
        if not mask.any():
            return None

        df = df.loc[mask].copy()
        ts = pd.to_datetime(timestamp)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        df["time_diff"] = (df["timestamp"] - ts).abs()
        min_row = df.loc[df["time_diff"].idxmin()]
        if min_row["time_diff"].total_seconds() <= tolerance_seconds:
            return min_row
        return None

    @staticmethod
    def _count_sources(cv_row: pd.Series | None) -> int:
        if cv_row is None:
            return 0
        count = 0
        for col in ("rate_a", "rate_b", "rate_c"):
            if cv_row.get(col) is not None:
                count += 1
        return count

    @staticmethod
    def _find_history_index(history_df: pd.DataFrame, timestamp: datetime) -> int:
        df = history_df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        ts = pd.to_datetime(timestamp)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        df["diff"] = (df["timestamp"] - ts).abs()
        return int(df["diff"].idxmin())


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    dates = pd.date_range(end="2024-01-01", periods=50, freq="D")
    rates = [0.14 + np.random.normal(0, 0.001) for _ in range(49)] + [0.18]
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
    print(result.to_string())
