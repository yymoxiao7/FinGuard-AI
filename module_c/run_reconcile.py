"""
Module C 一键对账入口。

支持命令行参数指定场景、业务日期、账务期间，
自动调用 TestDataGenerator 生成测试数据后执行对账。
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# 让本文件独立可运行
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from module_c.engine import ReconciliationEngine
from module_c.models import SceneType
from module_c.storage import Storage
from module_c.test_data import TestDataGenerator


def _setup_logging(level: int = logging.INFO) -> None:
    """配置日志格式。"""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        stream=sys.stdout,
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="FinGuard-AI Module C: Financial reconciliation engine"
    )
    parser.add_argument(
        "--scene",
        type=str,
        required=True,
        choices=[s.value for s in SceneType],
        help="Reconciliation scene type",
    )
    parser.add_argument(
        "--date",
        type=str,
        default="2026-07-10",
        help="Business date for INTERNAL/EXTERNAL_TRADE/EXTERNAL_FUND scenes",
    )
    parser.add_argument(
        "--period",
        type=str,
        default="2026-07",
        help="Accounting period for ACCOUNTING scene",
    )
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Regenerate test data before reconciliation",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    return parser.parse_args(argv)


def _load_scene_data(
    scene: SceneType,
    generator: TestDataGenerator,
    biz_date: str,
    period: str,
    regenerate: bool,
) -> tuple[list[dict], list[dict]]:
    """加载或生成指定场景的测试数据。"""
    all_data = generator.generate_all(biz_date=biz_date, period=period)
    records_a, records_b = all_data[scene.value]

    # ACCOUNTING 场景按 period 过滤
    if scene == SceneType.ACCOUNTING:
        records_a = [r for r in records_a if r.get("period") == period]
        records_b = [r for r in records_b if r.get("period") == period]

    return records_a, records_b


def main(argv: list[str] | None = None) -> int:
    """主入口。"""
    args = _parse_args(argv)
    _setup_logging(logging.DEBUG if args.verbose else logging.INFO)
    logger = logging.getLogger(__name__)

    scene = SceneType(args.scene)
    engine = ReconciliationEngine()
    generator = TestDataGenerator(engine.storage)

    if args.regenerate:
        logger.info("Regenerating test data...")

    records_a, records_b = _load_scene_data(
        scene, generator, args.date, args.period, args.regenerate
    )

    logger.info(f"Running reconciliation: scene={scene.value}, date={args.date}, period={args.period}")
    job = engine.reconcile(
        scene_type=scene,
        records_a=records_a,
        records_b=records_b,
        source_a="internal_system",
        source_b="external_system",
        biz_date=args.date if scene != SceneType.ACCOUNTING else args.period,
        period=args.period,
    )

    logger.info("=" * 60)
    logger.info("Reconciliation Summary")
    logger.info("=" * 60)
    logger.info(f"Job ID           : {job.job_id}")
    logger.info(f"Scene            : {job.scene_type.value}")
    logger.info(f"Status           : {job.status}")
    logger.info(f"Match Rate       : {job.match_rate:.2%}" if job.match_rate else "Match Rate       : N/A")
    logger.info(f"Discrepancies    : {job.discrepancy_count}")
    logger.info("=" * 60)

    # 打印差异摘要
    discrepancies = engine.storage.get_discrepancies(job.job_id)
    if discrepancies:
        logger.info("Top discrepancies:")
        for d in discrepancies[:10]:
            desc = d['description'] or d['caliber_hint'] or ""
            logger.info(
                f"  [{d['severity']}] {d['discrepancy_type']} | {d['rule_triggered']} | {desc[:80]}"
            )
    else:
        logger.info("No discrepancies found")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())


