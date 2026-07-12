"""
Module B 升级入口：生产级数据质量保障演示。

运行流程：
1. 读取已有的 raw_orders / cleaned_orders / daily_summary CSV
2. 可选 --demo-fail 注入 0.01 元差异
3. 逐步执行四步校验（生成 → 清洗 → 标准化 → 汇总）
4. ML 质量扫描（基于历史基线）
5. 保存校验点和血缘到 SQLite
6. 合并规则异常 + ML 异常 → 统一 AI 归因
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from loguru import logger

# 让本文件独立可运行
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from module_b.ai_diagnoser import StepwiseAIDiagnoser
from module_b.checkpoint import Checkpoint
from module_b.lineage import AggregationLineage, FieldLineage
from module_b.lineage_tracker import LineageTracker
from module_b.ml_quality_engine import MLAlert, MLQualityEngine
from module_b.validator import StepwiseValidator
from utils.config_loader import load_config


DATA_DIR = Path("data/module_b")
RAW_CSV = DATA_DIR / "raw_orders.csv"
CLEANED_CSV = DATA_DIR / "cleaned_orders.csv"
SUMMARY_CSV = DATA_DIR / "daily_summary.csv"
DB_PATH = Path("data/module_b/checkpoints.db")


def _load_csv(path: Path, parse_dates: list[str] | None = None) -> pd.DataFrame:
    """加载 CSV，文件不存在时友好报错。"""
    if not path.exists():
        raise FileNotFoundError(
            f"数据文件不存在: {path}\n"
            f"请先运行 python module_b/generator.py 生成基础数据。"
        )
    return pd.read_csv(path, parse_dates=parse_dates, index_col=0)


def _print_checkpoints(checkpoints: list[Checkpoint]) -> None:
    logger.info("=" * 60)
    logger.info("📋 逐步校验点报告")
    logger.info("=" * 60)
    for cp in checkpoints:
        icon = "✅" if cp.status == "PASS" else "⚠️" if cp.status == "WARN" else "❌"
        logger.info(f"{icon} {cp.step_name}: {cp.status}")
        logger.info(f"   输入: {cp.input_rows}行 / ¥{cp.input_amount:,.2f}")
        logger.info(f"   输出: {cp.output_rows}行 / ¥{cp.output_amount:,.2f}")
        logger.info(f"   丢弃: {cp.dropped_rows}行 / ¥{cp.dropped_amount:,.2f}")
        if cp.rules_applied:
            logger.info("   应用规则:")
            for rule in cp.rules_applied:
                logger.info(f"      - {rule}")
        if cp.anomalies:
            for anomaly in cp.anomalies:
                logger.warning(f"   ⚠️ {anomaly}")
        if cp.sample_cases:
            logger.info("   📋 Top样本:")
            for case in cp.sample_cases[:3]:
                logger.info(f"      - {case}")


def _print_ml_alerts(alerts: list[MLAlert]) -> None:
    logger.info("=" * 60)
    logger.info("🤖 ML 质量扫描报告")
    logger.info("=" * 60)
    if not alerts:
        logger.info("✅ ML 扫描: 无异常")
        return

    for alert in alerts:
        icon = "🔴" if alert.severity == "P0" else "🟠" if alert.severity == "P1" else "🟡"
        logger.warning(f"{icon} [{alert.severity}] {alert.alert_type}: {alert.message}")
        if alert.suggestion:
            logger.info(f"   💡 建议: {alert.suggestion}")


def _print_field_lineage(field_lineage: list[FieldLineage]) -> None:
    logger.info("=" * 60)
    logger.info("🔗 字段血缘")
    logger.info("=" * 60)
    for fl in field_lineage:
        cond = f" [{fl.filter_condition}]" if fl.filter_condition else ""
        grp = f" groupby={fl.group_by}" if fl.group_by else ""
        logger.info(
            f"{fl.source_table}.{fl.source_field} --[{fl.transformation}{cond}]--> "
            f"{fl.target_table}.{fl.target_field}{grp}"
        )


def _print_agg_lineage(agg_lineage: list[AggregationLineage]) -> None:
    logger.info("=" * 60)
    logger.info("📊 聚合血缘（Top5）")
    logger.info("=" * 60)
    for al in agg_lineage[:5]:
        logger.info(
            f"{al.result_key}: 来自 {len(al.source_row_indices)} 行, "
            f"规则={al.aggregation_rule}, 金额=¥{al.aggregated_amount:,.2f}"
        )


def _save_lineage_to_sqlite(tracker: LineageTracker, db_path: Path) -> None:
    """将血缘数据独立保存到 SQLite（与 checkpoints 解耦）。"""
    with sqlite3.connect(db_path) as conn:
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS field_lineage (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                target_table TEXT,
                target_field TEXT,
                source_table TEXT,
                source_field TEXT,
                transformation TEXT,
                filter_condition TEXT,
                group_by_json TEXT
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS agg_lineage (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                result_key TEXT,
                source_table TEXT,
                source_filter TEXT,
                source_row_indices_json TEXT,
                aggregation_rule TEXT,
                aggregated_amount REAL,
                aggregated_count INTEGER
            )
        """)

        for fl in tracker.field_lineage:
            cursor.execute(
                """
                INSERT INTO field_lineage
                (target_table, target_field, source_table, source_field,
                 transformation, filter_condition, group_by_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    fl.target_table,
                    fl.target_field,
                    fl.source_table,
                    fl.source_field,
                    fl.transformation,
                    fl.filter_condition,
                    json.dumps(fl.group_by, ensure_ascii=False),
                ),
            )

        for al in tracker.agg_lineage:
            cursor.execute(
                """
                INSERT INTO agg_lineage
                (result_key, source_table, source_filter,
                 source_row_indices_json, aggregation_rule,
                 aggregated_amount, aggregated_count)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    al.result_key,
                    al.source_table,
                    al.source_filter,
                    json.dumps(al.source_row_indices, ensure_ascii=False),
                    al.aggregation_rule,
                    al.aggregated_amount,
                    al.aggregated_count,
                ),
            )

        conn.commit()
    logger.info(f"Saved {len(tracker.field_lineage)} field lineage and {len(tracker.agg_lineage)} agg lineage to {db_path}")


def _build_ai_summary(
    validator: StepwiseValidator,
    ml_alerts: list[MLAlert],
) -> dict[str, Any]:
    """
    合并规则异常和 ML 异常，生成统一的 AI 诊断摘要。
    """
    # 规则异常
    rule_failed = [cp for cp in validator.checkpoints if cp.status in ("FAIL", "WARN")]
    rule_summary = validator.generate_ai_summary() if rule_failed else None

    # ML 异常
    ml_summary = MLQualityEngine.format_for_ai(ml_alerts) if ml_alerts else None

    if not rule_summary and not ml_summary:
        return {"has_issues": False, "summary": "所有校验通过，无异常"}

    return {
        "has_issues": True,
        "rule_issues": rule_summary,
        "ml_issues": ml_summary,
        "combined_suggestion": (
            "规则引擎拦截了确定性错误，ML 引擎发现了潜在模式异常。"
            "建议优先处理规则 FAIL，再复核 ML 的 P0/P1 报警。"
        ),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Module B 生产级数据质量保障演示")
    parser.add_argument(
        "--demo-fail",
        action="store_true",
        help="注入0.01元差异，演示异常链路",
    )
    parser.add_argument(
        "--build-baseline",
        action="store_true",
        help="用当前正常数据建立 ML 历史基线（首次运行需要）",
    )
    args = parser.parse_args(argv)

    # =====================================================================
    # 1. 数据加载
    # =====================================================================
    raw_df = _load_csv(RAW_CSV, parse_dates=["pay_time"])
    cleaned_df = _load_csv(CLEANED_CSV, parse_dates=["pay_time"])
    summary_df = _load_csv(SUMMARY_CSV)

    # 2. 演示模式：注入一个微小的精度异常
    if args.demo_fail:
        summary_df.loc[0, "total_amount"] += 0.01
        logger.warning("⚠️ [DEMO] 已注入 0.01 元差异到 summary_df[0]")

    # 3. 标准化（当前 cleaned 已经是标准化后的，但为了演示逐步校验，显式做一步）
    standardized_df = cleaned_df.copy()

    # =====================================================================
    # 4. 血缘追踪（独立于校验）
    # =====================================================================
    lineage = LineageTracker()
    lineage.record_clean()
    lineage.record_standardize()
    lineage.record_aggregate(summary_df)
    lineage.record_aggregation_lineage(standardized_df, summary_df)

    # =====================================================================
    # 5. 逐步校验（配置驱动）
    # =====================================================================
    validator = StepwiseValidator()

    cp1 = validator.validate_step1_generate(raw_df)
    cp2 = validator.validate_step2_clean(raw_df, cleaned_df)
    cp3 = validator.validate_step3_standardize(cleaned_df, standardized_df)
    cp4 = validator.validate_step4_aggregate(standardized_df, summary_df)

    # 6. 保存 checkpoints 到 SQLite
    validator.save_to_sqlite()

    # 7. 独立保存血缘到 SQLite
    _save_lineage_to_sqlite(lineage, validator.db_path)

    # =====================================================================
    # 8. ML 质量扫描
    # =====================================================================
    config = load_config()
    ml_engine = MLQualityEngine(str(validator.db_path), config.get("module_b"))

    # 8.1 如果需要，先建立基线
    if args.build_baseline:
        logger.info("📝 正在建立 ML 历史基线...")
        ml_engine.build_baseline(cleaned_df)
        logger.info("✅ ML 基线建立完成")
        return  # 建完基线直接退出

    # 8.2 运行 ML 扫描
    ml_alerts = ml_engine.run_daily_check(cleaned_df)

    # =====================================================================
    # 9. 打印报告
    # =====================================================================
    _print_checkpoints(validator.checkpoints)
    _print_ml_alerts(ml_alerts)
    _print_field_lineage(lineage.field_lineage)
    _print_agg_lineage(lineage.agg_lineage)

    # =====================================================================
    # 10. AI 归因（合并规则异常 + ML 异常）
    # =====================================================================
    rule_failed = [cp for cp in validator.checkpoints if cp.status in ("FAIL", "WARN")]
    has_ml_issues = len(ml_alerts) > 0

    if rule_failed or has_ml_issues:
        combined_summary = _build_ai_summary(validator, ml_alerts)

        logger.info("=" * 60)
        logger.info("🤖 统一 AI 诊断摘要")
        logger.info("=" * 60)
        logger.info(json.dumps(combined_summary, indent=2, ensure_ascii=False))

        # 分别诊断规则问题和 ML 问题
        diagnoser = StepwiseAIDiagnoser()

        if rule_failed:
            logger.info("=" * 60)
            logger.info("🧠 AI 规则根因分析")
            logger.info("=" * 60)
            rule_summary = validator.generate_ai_summary()
            report = diagnoser.diagnose(rule_summary)
            logger.info(report)

        if has_ml_issues:
            logger.info("=" * 60)
            logger.info("🧠 AI ML 异常根因分析")
            logger.info("=" * 60)
            ml_for_ai = MLQualityEngine.format_for_ai(ml_alerts)
            # 构造一个兼容 diagnose 接口的摘要
            ml_diagnose_input = {
                "failed_step": "ML质量扫描",
                "check_type": ml_alerts[0].alert_type,
                "expected": ml_alerts[0].expected,
                "actual": ml_alerts[0].actual,
                "diff": ml_alerts[0].diff,
                "affected_rows": 0,
                "top_cases": [a.__dict__ for a in ml_alerts[:3]],
                "lineage_hint": f"ML模型检测到{len(ml_alerts)}个异常: {', '.join(set(a.alert_type for a in ml_alerts))}",
            }
            report = diagnoser.diagnose(ml_diagnose_input)
            logger.info(report)
    else:
        logger.info("✅ 所有校验点通过（规则 + ML），无异常")

    logger.info("=" * 60)
    logger.info(f"💾 元数据已保存到 SQLite: {validator.db_path}")
    logger.info("   checkpoints 表: 校验点")
    logger.info("   field_lineage 表: 字段血缘")
    logger.info("   agg_lineage 表: 聚合血缘")
    logger.info("   ml_baseline 表: ML 历史基线")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
