"""
Module A 统一入口。

支持三种模式：
1. 正常爬取（主备自动切换）
2. 多源爬取 + 交叉验证（推荐用于定时任务）
3. 异常分析（基于已有数据做检测）
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
from datetime import datetime

# 让本文件独立可运行
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from module_a.anomaly_detector import MultiSourceAnomalyDetector
from module_a.cross_validator import CrossValidator
from module_a.evaluate_detector import DetectorEvaluator
from module_a.fetcher import FetchError, MultiSourceFetcher
from module_a.reporter import Reporter
from module_a.storage import RateStorage
from utils.config_loader import load_config


def _setup_logging(level: int = logging.INFO) -> None:
    """配置日志格式和级别。"""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        stream=sys.stdout,
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="FinGuard-AI Module A: Multi-source exchange rate monitoring"
    )
    parser.add_argument(
        "--multi-source",
        action="store_true",
        help="Fetch from all enabled sources (default: fallback only)",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Run cross-validation across sources",
    )
    parser.add_argument(
        "--detect-only",
        action="store_true",
        help="Only run anomaly detection on existing data (no fetch)",
    )
    parser.add_argument(
        "--pair",
        type=str,
        default=None,
        help="Filter to a specific pair, e.g. CNY/USD",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not write to database",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Generate LLM reports for unreported anomalies",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=10,
        help="Max number of reports to generate (default: 10)",
    )
    parser.add_argument(
        "--level",
        type=str,
        default=None,
        help="Filter reports to specific anomaly level, e.g. P1",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Evaluate detector against injected anomalies",
    )
    parser.add_argument(
        "--enhance",
        action="store_true",
        help="Use enhanced detector (CUSUM + AdaptiveSigma) when detecting (deprecated, use --mode)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["fixed", "enhanced"],
        default="enhanced",
        help="Detector mode: fixed=3σ only, enhanced=CUSUM+AdaptiveSigma+Sigma (default: enhanced)",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare fixed vs enhanced detector strategies and print comparison table",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    return parser.parse_args(argv)


def _filter_by_pair(
    records: list[dict[str, Any]], pair: str | None
) -> list[dict[str, Any]]:
    """按币种对过滤记录。"""
    if not pair:
        return records
    return [r for r in records if r["currency_pair"] == pair]


def _build_consensus_records(
    cross_df: pd.DataFrame,
) -> list[dict[str, Any]]:
    """从交叉验证结果构建用于写入主表的共识汇率记录。"""
    records: list[dict[str, Any]] = []
    for _, row in cross_df.iterrows():
        pair = row["currency_pair"]
        base, target = pair.split("/", 1)
        ts = row["timestamp"]
        ts_str = ts.isoformat() if isinstance(ts, datetime) else str(ts)
        records.append(
            {
                "currency_pair": pair,
                "base": base,
                "target": target,
                "rate": float(row["mean_rate"]),
                "timestamp": ts_str,
                "source_api": "CONSENSUS",
            }
        )
    return records


def _run_detection(
    storage: RateStorage,
    pairs: list[str],
    cross_df: pd.DataFrame,
    detector: MultiSourceAnomalyDetector,
) -> pd.DataFrame:
    """对所有币种对执行异常检测。"""
    all_anomalies: list[pd.DataFrame] = []
    for pair in pairs:
        history = storage.get_history(pair, days=detector.rolling_window_days)
        anomalies = detector.detect(pair, history, cross_df)
        if not anomalies.empty:
            all_anomalies.append(anomalies)
    if all_anomalies:
        return pd.concat(all_anomalies, ignore_index=True)
    return pd.DataFrame()


def main(argv: list[str] | None = None) -> int:
    """主入口函数。"""
    args = _parse_args(argv)
    _setup_logging(logging.DEBUG if args.verbose else logging.INFO)
    logger = logging.getLogger(__name__)

    start_time = time.time()
    config = load_config()

    data_dir = Path(config["module_a"]["data_dir"])
    data_dir.mkdir(parents=True, exist_ok=True)

    fetcher = MultiSourceFetcher(config)
    validator = CrossValidator(config)
    detector_mode = "enhanced" if args.enhance else args.mode
    detector = MultiSourceAnomalyDetector(config, mode=detector_mode)
    storage = RateStorage(config["module_a"]["sqlite_db"])

    pairs = [f"{fetcher.base}/{t}" for t in fetcher.targets]
    if args.pair:
        pairs = [args.pair]

    cross_df = pd.DataFrame()
    anomalies_df = pd.DataFrame()
    inserted_rates = 0
    skipped_rates = 0
    inserted_cv = 0
    skipped_cv = 0
    inserted_anomalies = 0

    if args.evaluate:
        logger.info("=== Detector Evaluation Mode ===")
        evaluator = DetectorEvaluator(config)
        result = evaluator.evaluate()
        report = evaluator.generate_report(result)
        print(report)
        logger.info(f"Evaluation report written to {evaluator.report_path}")

    elif args.report:
        logger.info("=== Report Generation Mode ===")
        reporter = Reporter(config, storage)
        reports = reporter.generate_pending_reports(
            limit=args.limit, level=args.level
        )

        llm_count = sum(1 for r in reports if r.source == "LLM")
        mock_count = sum(1 for r in reports if r.source == "MOCK")

        if reports:
            logger.info(f"Generated {len(reports)} reports (LLM={llm_count}, Mock={mock_count})")
            for report in reports:
                logger.info(
                    f"  [{report.severity}] {report.currency_pair} @ {report.timestamp}: "
                    f"{report.summary[:100]}... (source={report.source})"
                )
        else:
            logger.info("No reports generated")

    elif args.detect_only:
        logger.info("=== Anomaly Detection Mode ===")
        logger.info(f"Detector mode: {detector_mode}")
        for pair in pairs:
            history = storage.get_history(pair, days=detector.rolling_window_days)
            latest_cv = storage.get_latest_validation(pair)
            cv_df = pd.DataFrame([latest_cv]) if latest_cv else pd.DataFrame()
            anomalies = detector.detect(pair, history, cv_df)
            if not anomalies.empty:
                anomalies_df = pd.concat([anomalies_df, anomalies], ignore_index=True)

        if not anomalies_df.empty:
            logger.info("Detected anomalies:")
            for _, row in anomalies_df.iterrows():
                logger.info(
                    f"  [{row['anomaly_level']}] {row['currency_pair']}: "
                    f"{row['anomaly_type']} - {row['root_cause']}"
                )
            if not args.dry_run:
                inserted_anomalies = storage.insert_anomalies(
                    anomalies_df.to_dict(orient="records")
                )
        else:
            logger.info("No anomalies detected")

    elif args.multi_source:
        logger.info("=== Multi-Source Fetch + Validate Mode ===")
        multi_data = fetcher.fetch_all()

        for source, records in multi_data.items():
            logger.info(f"  {source}: {len(records)} records")

        cross_df = validator.validate(multi_data)
        if not cross_df.empty:
            logger.info("Cross-validation results:")
            display_cols = [
                "currency_pair",
                "source_a",
                "rate_a",
                "source_b",
                "rate_b",
                "source_c",
                "rate_c",
                "max_diff_pct",
                "consensus",
                "anomaly_type",
            ]
            for line in cross_df[display_cols].to_string(index=False).split("\n"):
                logger.info(line)

            if not args.dry_run:
                inserted_cv, skipped_cv = storage.insert_cross_validation(
                    cross_df.to_dict(orient="records")
                )

            # 写入共识汇率：异常为 SOURCE_DISCREPANCY 时也使用共识均值，但标记来源
            consensus_records = _build_consensus_records(cross_df)
            consensus_records = _filter_by_pair(consensus_records, args.pair)
            if consensus_records and not args.dry_run:
                inserted_rates, skipped_rates = storage.insert_rates(consensus_records)

            # 异常检测
            anomalies_df = _run_detection(storage, pairs, cross_df, detector)
            if not anomalies_df.empty:
                logger.info("Anomaly detection results:")
                for _, row in anomalies_df.iterrows():
                    logger.info(
                        f"  [{row['anomaly_level']}] {row['currency_pair']}: "
                        f"{row['anomaly_type']} - {row['suggested_action']}"
                    )
                if not args.dry_run:
                    inserted_anomalies = storage.insert_anomalies(
                        anomalies_df.to_dict(orient="records")
                    )
        else:
            logger.warning("No cross-validation results produced")

    else:
        logger.info("=== Normal Fetch Mode (Fallback) ===")
        try:
            records = fetcher.fetch_with_fallback()
            records = _filter_by_pair(records, args.pair)
            logger.info(f"Fetched {len(records)} rates")
            for r in records:
                logger.info(
                    f"  {r['currency_pair']:12} {r['rate']:12.6f} from {r['source_api']}"
                )
            if records and not args.dry_run:
                inserted_rates, skipped_rates = storage.insert_rates(records)
        except FetchError as exc:
            logger.error(f"Failed to fetch rates: [{exc.error_type}] {exc}")
            return 1

    elapsed = time.time() - start_time
    logger.info("=" * 60)
    logger.info("Run Summary")
    logger.info("=" * 60)
    logger.info(f"Mode             : {'evaluate' if args.evaluate else 'report' if args.report else 'detect-only' if args.detect_only else 'multi-source+validate' if args.multi_source else 'fallback'}")
    logger.info(f"Pairs            : {pairs}")
    if args.multi_source:
        logger.info(f"CV rows inserted : {inserted_cv}")
        logger.info(f"CV rows skipped  : {skipped_cv}")
    if not args.detect_only:
        logger.info(f"Rates inserted   : {inserted_rates}")
        logger.info(f"Rates skipped    : {skipped_rates}")
    logger.info(f"Anomalies found  : {len(anomalies_df)}")
    logger.info(f"Anomalies saved  : {inserted_anomalies}")
    logger.info(f"Elapsed time     : {elapsed:.2f}s")
    logger.info("=" * 60)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
