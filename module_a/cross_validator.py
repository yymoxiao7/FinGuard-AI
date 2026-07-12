"""
Module A 多源汇率交叉验证引擎。

对多个数据源返回的同一币种对汇率进行比对，
识别数据源异常（某个源偏离）与真实市场波动（多源一致但波动大）。
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

import pandas as pd

# 让本文件独立可运行
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.config_loader import load_config


logger = logging.getLogger(__name__)


class CrossValidator:
    """多源汇率交叉验证引擎。"""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = config if config is not None else load_config()
        cv_cfg = cfg["module_a"].get("cross_validation", {})
        self.consensus_threshold = float(cv_cfg.get("consensus_threshold", 0.005))
        self.discrepancy_threshold = float(cv_cfg.get("discrepancy_threshold", 0.01))
        self.min_sources_required = int(cv_cfg.get("min_sources_required", 2))
        self.time_tolerance_seconds = 300  # 5 分钟时间容差

    def validate(
        self, multi_source_data: dict[str, list[dict[str, Any]]]
    ) -> pd.DataFrame:
        """
        对多源汇率数据进行交叉验证。

        Args:
            multi_source_data: {source_name: [rate_record, ...]}

        Returns:
            DataFrame，每行一个 currency_pair 的验证结果。
        """
        if not multi_source_data:
            return pd.DataFrame()

        # 整理为 (currency_pair, source) -> rate 的字典
        pivot: dict[str, dict[str, float]] = {}
        timestamps: dict[str, datetime] = {}

        for source_name, records in multi_source_data.items():
            for record in records:
                pair = record["currency_pair"]
                rate = float(record["rate"])
                pivot.setdefault(pair, {})[source_name] = rate

                ts = self._parse_timestamp(record.get("timestamp"))
                if pair not in timestamps or ts > timestamps[pair]:
                    timestamps[pair] = ts

        rows: list[dict[str, Any]] = []
        sorted_sources = sorted(multi_source_data.keys())

        for pair, rates_by_source in pivot.items():
            row: dict[str, Any] = {
                "currency_pair": pair,
                "timestamp": timestamps.get(pair, datetime.now(timezone.utc)).isoformat(),
            }

            # 记录每个源的汇率
            for i, source in enumerate(sorted_sources):
                label = chr(ord("a") + i)  # a, b, c, ...
                row[f"source_{label}"] = source
                row[f"rate_{label}"] = rates_by_source.get(source)

            available_rates = [
                (src, rate) for src, rate in rates_by_source.items() if rate is not None
            ]
            rate_values = [rate for _, rate in available_rates]
            num_sources = len(rate_values)

            row["num_sources"] = num_sources
            row["mean_rate"] = float(pd.Series(rate_values).mean()) if rate_values else None

            if num_sources >= 2:
                max_rate = max(rate_values)
                min_rate = min(rate_values)
                row["max_diff"] = max_rate - min_rate
                row["max_diff_pct"] = (
                    (max_rate - min_rate) / max_rate if max_rate != 0 else 0.0
                )
            else:
                row["max_diff"] = None
                row["max_diff_pct"] = None

            row["consensus"] = self._has_consensus(num_sources, row["max_diff_pct"])
            row["anomaly_type"] = self.classify_anomaly(pd.Series(row))
            row["anomaly_flag"] = row["anomaly_type"] != "CONSENSUS"

            rows.append(row)

        df = pd.DataFrame(rows)
        return df

    def classify_anomaly(self, row: pd.Series) -> str:
        """
        根据多源比对结果分类异常类型。

        逻辑：
        1. 数据不足（<2 源）-> INSUFFICIENT_DATA
        2. max_diff_pct < consensus_threshold -> CONSENSUS
        3. max_diff_pct >= discrepancy_threshold 且 >=2 源一致、1 源偏离 -> SOURCE_DISCREPANCY
        4. 其他（多源分散或差异大但无法判定单个源）-> REAL_VOLATILITY
        """
        num_sources = row.get("num_sources", 0)
        if num_sources < self.min_sources_required:
            return "INSUFFICIENT_DATA"

        max_diff_pct = row.get("max_diff_pct")
        if max_diff_pct is None:
            return "INSUFFICIENT_DATA"

        if max_diff_pct < self.consensus_threshold:
            return "CONSENSUS"

        if max_diff_pct >= self.discrepancy_threshold:
            # 尝试判断是否有单个源明显偏离
            if self._is_single_source_discrepancy(row):
                return "SOURCE_DISCREPANCY"

        return "REAL_VOLATILITY"

    def _is_single_source_discrepancy(self, row: pd.Series) -> bool:
        """判断是否是单个数据源明显偏离（其他源形成共识）。"""
        rate_cols = [c for c in row.index if c.startswith("rate_")]
        rates: dict[str, float] = {}
        for col in rate_cols:
            source = row.get(col.replace("rate_", "source_"))
            rate = row.get(col)
            if source is not None and rate is not None:
                rates[source] = float(rate)

        if len(rates) < 3:
            return False

        # 找出使其他源差异最小的那个"异常源"
        for suspicious_source in rates:
            others = {s: r for s, r in rates.items() if s != suspicious_source}
            other_values = list(others.values())
            if len(other_values) < 2:
                continue
            max_other = max(other_values)
            min_other = min(other_values)
            other_diff_pct = (
                (max_other - min_other) / max_other if max_other != 0 else 0.0
            )
            if other_diff_pct < self.consensus_threshold:
                return True

        return False

    def _has_consensus(self, num_sources: int, max_diff_pct: float | None) -> bool:
        """判断是否多源达成共识。"""
        if num_sources < self.min_sources_required:
            return False
        if max_diff_pct is None:
            return False
        return max_diff_pct < self.consensus_threshold

    def _parse_timestamp(self, ts: Any) -> datetime:
        """解析时间戳字符串为 datetime。"""
        if ts is None:
            return datetime.now(timezone.utc)
        if isinstance(ts, datetime):
            return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
        try:
            return pd.to_datetime(ts).to_pydatetime()
        except Exception as exc:
            logger.debug(f"Could not parse timestamp {ts}: {exc}")
            return datetime.now(timezone.utc)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # Mock 多源数据
    mock_data = {
        "exchangerate": [
            {"currency_pair": "CNY/USD", "rate": 0.147, "timestamp": "2024-01-01T00:00:00+00:00", "source_api": "exchangerate"},
            {"currency_pair": "CNY/EUR", "rate": 0.129, "timestamp": "2024-01-01T00:00:00+00:00", "source_api": "exchangerate"},
        ],
        "frankfurter": [
            {"currency_pair": "CNY/USD", "rate": 0.1471, "timestamp": "2024-01-01T00:00:00+00:00", "source_api": "frankfurter"},
            {"currency_pair": "CNY/EUR", "rate": 0.1295, "timestamp": "2024-01-01T00:00:00+00:00", "source_api": "frankfurter"},
        ],
        "fawazahmed0": [
            {"currency_pair": "CNY/USD", "rate": 0.1469, "timestamp": "2024-01-01T00:00:00+00:00", "source_api": "fawazahmed0"},
            {"currency_pair": "CNY/EUR", "rate": 0.18, "timestamp": "2024-01-01T00:00:00+00:00", "source_api": "fawazahmed0"},
        ],
    }

    validator = CrossValidator()
    result = validator.validate(mock_data)
    print(result.to_string())
