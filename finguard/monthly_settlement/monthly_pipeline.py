"""
finguard/monthly_settlement/monthly_pipeline.py

月结主流程编排：数据生成 → 匹配 → 计算 → 预测 → ML检测 → 核对 → 报告。
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from finguard.monthly_settlement import (
    data_generator,
    matcher,
    calculator,
    predictor,
    ml_detector,
    anomaly_detector,
    reconciler,
    report_generator,
)

logger = logging.getLogger(__name__)


def _get_db_path(db_path: str | Path | None = None) -> Path:
    if db_path:
        return Path(db_path)
    return Path(__file__).resolve().parent.parent.parent / "data" / "monthly_settlement.db"


class MonthlySettlementPipeline:
    """月结流水线。"""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = _get_db_path(db_path)

    def run_monthly_settlement(self, month: str, db_path: str | Path | None = None) -> dict[str, Any]:
        """
        执行完整月结流程。

        Returns:
            {
                "month": str,
                "report_path": str,
                "ml_result": dict,
                "anomaly_result": dict,
                "prediction": dict,
                "reconciliation": dict,
            }
        """
        db_path = _get_db_path(db_path)

        # 1. 确保数据存在（如不存在则生成）
        if not db_path.exists():
            logger.info("月结数据库不存在，生成演示数据...")
            data_generator.generate_all(db_path, force=True)

        # 2. 关联匹配
        logger.info(f"[{month}] 执行关联匹配...")
        match_result = matcher.run(month, str(db_path))

        # 3. 财务计算
        logger.info(f"[{month}] 执行财务计算...")
        calc_result = calculator.run(month, str(db_path))

        # 4. L1 预测
        logger.info(f"[{month}] 执行 L1 预测...")
        pred_result = predictor.predict(month, str(db_path))

        # 5. L2 ML 检测
        logger.info(f"[{month}] 执行 ML 异常检测...")
        ml_result = ml_detector.run(month, str(db_path))

        # 6. 异常汇总 + L4 模式发现
        logger.info(f"[{month}] 执行异常汇总...")
        anomaly_result = anomaly_detector.run(month, str(db_path))

        # 7. 核对
        logger.info(f"[{month}] 执行核对...")
        recon_result = reconciler.run(month, str(db_path))

        # 8. 生成报告
        logger.info(f"[{month}] 生成报告...")
        report_data = report_generator.run(month, str(db_path))
        report_path = report_generator.generate_report_file(
            month, report_data, str(db_path)
        )

        return {
            "month": month,
            "report_path": report_path,
            "match_result": match_result,
            "calc_result": calc_result,
            "prediction": pred_result,
            "ml_result": ml_result,
            "anomaly_result": anomaly_result,
            "reconciliation": recon_result,
        }


def run_monthly_settlement(month: str, db_path: str | Path | None = None) -> dict[str, Any]:
    """独立函数入口。"""
    pipeline = MonthlySettlementPipeline(db_path)
    return pipeline.run_monthly_settlement(month, db_path)


if __name__ == "__main__":
    result = run_monthly_settlement("2024-11")
    print(f"月结报告已生成: {result['report_path']}")
    print(f"P0 异常: {result['anomaly_result'].get('p0_count', 0)}")
    print(f"P1 异常: {result['anomaly_result'].get('p1_count', 0)}")
