"""
Module A 历史汇率数据生成器。

基于几何布朗运动为各币种对生成模拟历史数据，
并可选注入跳点、漂移、周期性等异常模式，用于测试检测链路。
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# 让本文件独立可运行
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from module_a.storage import RateStorage
from utils.config_loader import load_config


logger = logging.getLogger(__name__)


BASE_RATES: dict[str, float] = {
    "CNY/USD": 0.1470,
    "CNY/EUR": 0.1290,
    "CNY/JPY": 23.8400,
    "CNY/HKD": 1.1500,
    "CNY/GBP": 0.1100,
}

VOLATILITY: dict[str, float] = {
    "CNY/USD": 0.003,
    "CNY/EUR": 0.004,
    "CNY/JPY": 0.008,
    "CNY/HKD": 0.001,
    "CNY/GBP": 0.005,
}

HOURLY_SLOTS = [9, 12, 15, 18]


class HistoryGenerator:
    """模拟历史汇率生成器。"""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = config if config is not None else load_config()
        self.module_cfg = cfg["module_a"]
        self.db_path = self.module_cfg["sqlite_db"]
        self.data_dir = Path(self.module_cfg["data_dir"])
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.storage = RateStorage(self.db_path)

    def generate(
        self,
        days: int = 30,
        pair_filter: str | None = None,
        inject: bool = False,
        seed: int = 42,
    ) -> tuple[int, list[dict[str, Any]]]:
        """
        生成模拟历史数据。

        Returns:
            (插入总条数, 注入异常记录列表)
        """
        rng = np.random.default_rng(seed)
        pairs = [pair_filter] if pair_filter else list(BASE_RATES.keys())

        injected_anomalies: list[dict[str, Any]] = []
        total_inserted = 0

        for pair in pairs:
            if pair not in BASE_RATES:
                logger.warning(f"Unknown pair: {pair}, skipping")
                continue

            records, pair_injected = self._generate_pair(
                pair, days, rng, inject
            )
            inserted = self._insert_records(records)
            total_inserted += inserted
            injected_anomalies.extend(pair_injected)
            logger.info(f"{pair}: inserted {inserted} records")

        if inject:
            log_path = self.data_dir / "injected_anomalies.json"
            with log_path.open("w", encoding="utf-8") as f:
                json.dump(injected_anomalies, f, ensure_ascii=False, indent=2)
            logger.info(
                f"🎯 Injected {len(injected_anomalies)} anomalies, log: {log_path}"
            )

        return total_inserted, injected_anomalies

    def _generate_pair(
        self,
        pair: str,
        days: int,
        rng: np.random.Generator,
        inject: bool,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """为单个币种对生成历史记录和异常。"""
        base_rate = BASE_RATES[pair]
        volatility = VOLATILITY[pair]
        base, target = pair.split("/", 1)

        end_date = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        start_date = end_date - timedelta(days=days - 1)

        records: list[dict[str, Any]] = []
        injected: list[dict[str, Any]] = []

        current_rate = base_rate
        date = start_date
        while date <= end_date:
            # 日级别几何布朗运动
            daily_return = rng.normal(0, volatility)
            current_rate = current_rate * (1 + daily_return)

            for hour in HOURLY_SLOTS:
                hourly_return = rng.normal(0, volatility * 0.3)
                hourly_rate = current_rate * (1 + hourly_return)

                ts = date.replace(hour=hour, minute=0, second=0)
                records.append(
                    {
                        "currency_pair": pair,
                        "base": base,
                        "target": target,
                        "rate": float(hourly_rate),
                        "timestamp": ts.isoformat(),
                        "source_api": "SIMULATED",
                    }
                )

            date += timedelta(days=1)

        if inject:
            records, injected = self._inject_anomalies(pair, records, rng)

        return records, injected

    def _inject_anomalies(
        self, pair: str, records: list[dict[str, Any]], rng: np.random.Generator
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """向记录中注入已知异常模式。"""
        injected: list[dict[str, Any]] = []
        n_records = len(records)
        if n_records == 0:
            return records, injected

        # 1. 跳点异常 SPIKE：随机选 3 个点，rate * 1.15
        spike_indices = rng.choice(n_records, size=min(3, n_records), replace=False)
        for idx in spike_indices:
            original = records[idx]["rate"]
            records[idx]["rate"] = original * 1.15
            records[idx]["source_api"] = "SIMULATED+SPIKE"
            injected.append(
                {
                    "pair": pair,
                    "type": "SPIKE",
                    "index": int(idx),
                    "timestamp": records[idx]["timestamp"],
                    "original_rate": float(original),
                    "injected_rate": float(records[idx]["rate"]),
                }
            )

        # 2. 漂移异常 DRIFT：随机选 5 个连续日历日，每日所有记录累计增加 4.0%
        # 按日历日分组，确保漂移窗口与日历日对齐
        records_by_day: dict[str, list[dict[str, Any]]] = {}
        for r in records:
            date_key = pd.to_datetime(r["timestamp"]).strftime("%Y-%m-%d")
            records_by_day.setdefault(date_key, []).append(r)

        day_keys = sorted(records_by_day.keys())
        if len(day_keys) >= 5:
            drift_start_day = rng.integers(0, len(day_keys) - 4)
            for day_offset in range(5):
                day_idx = drift_start_day + day_offset
                day_factor = 1 + day_offset * 0.040
                date_key = day_keys[day_idx]
                for r in records_by_day[date_key]:
                    original = r["rate"]
                    r["rate"] = original * day_factor
                    r["source_api"] = "SIMULATED+DRIFT"
                injected.append(
                    {
                        "pair": pair,
                        "type": "DRIFT",
                        "index": records.index(records_by_day[date_key][0]),
                        "timestamp": records_by_day[date_key][0]["timestamp"],
                        "original_rate": float(records_by_day[date_key][0]["rate"] / day_factor),
                        "injected_rate": float(records_by_day[date_key][0]["rate"]),
                    }
                )

        # 3. 周期性异常 PERIODIC：随机选 2 个周末时间点，rate * 1.12
        weekend_indices = [
            i
            for i, r in enumerate(records)
            if pd.to_datetime(r["timestamp"]).weekday() >= 5
        ]
        if weekend_indices:
            chosen = rng.choice(
                weekend_indices, size=min(2, len(weekend_indices)), replace=False
            )
            for idx in chosen:
                original = records[idx]["rate"]
                records[idx]["rate"] = original * 1.12
                records[idx]["source_api"] = "SIMULATED+PERIODIC"
                injected.append(
                    {
                        "pair": pair,
                        "type": "PERIODIC",
                        "index": int(idx),
                        "timestamp": records[idx]["timestamp"],
                        "original_rate": float(original),
                        "injected_rate": float(records[idx]["rate"]),
                    }
                )

        return records, injected

    def _insert_records(self, records: list[dict[str, Any]]) -> int:
        """使用 INSERT OR IGNORE 批量插入记录。"""
        if not records:
            return 0

        inserted = 0
        with self.storage._connect() as conn:
            for record in records:
                try:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO exchange_rates
                        (currency_pair, base_currency, target_currency, rate, timestamp, source_api)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            record["currency_pair"],
                            record["base"],
                            record["target"],
                            record["rate"],
                            record["timestamp"],
                            record["source_api"],
                        ),
                    )
                    if conn.total_changes > 0:
                        inserted += 1
                except sqlite3.Error as exc:
                    logger.warning(f"Failed to insert record: {exc}")
            conn.commit()
        return inserted


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate simulated historical exchange rate data"
    )
    parser.add_argument(
        "--days", type=int, default=30, help="Number of days to generate (default: 30)"
    )
    parser.add_argument(
        "--pair", type=str, default="ALL", help="Pair to generate, e.g. CNY/USD (default: ALL)"
    )
    parser.add_argument(
        "--inject", action="store_true", help="Inject known anomalies"
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed (default: 42)"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        stream=sys.stdout,
    )

    pair_filter = None if args.pair == "ALL" else args.pair
    generator = HistoryGenerator()
    total, injected = generator.generate(
        days=args.days,
        pair_filter=pair_filter,
        inject=args.inject,
        seed=args.seed,
    )

    logger.info(f"✅ Total inserted {total} records")
    if args.inject:
        logger.info(f"🎯 Injected {len(injected)} anomalies")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
