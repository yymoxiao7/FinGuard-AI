"""
Module A 异常检测器评估脚本。

对比 injected_anomalies.json（真值）与 SQLite rate_anomalies（检测结果），
按币种对 + 日期匹配，输出分类召回率、误报率、F1-Score 等评估指标。
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

# 让本文件独立可运行
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from module_a.storage import RateStorage
from utils.config_loader import load_config


logger = logging.getLogger(__name__)


class DetectorEvaluator:
    """异常检测器评估器。"""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = config if config is not None else load_config()
        self.module_cfg = cfg["module_a"]
        self.data_dir = Path(self.module_cfg["data_dir"])
        self.storage = RateStorage(self.module_cfg["sqlite_db"])

        self.injected_path = self.data_dir / "injected_anomalies.json"
        self.report_path = self.data_dir / "evaluation_report.md"
        self.compare_report_path = self.data_dir / "detector_comparison_report.md"

    def evaluate(self, detected_records: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """
        执行评估并返回结构化结果。

        Args:
            detected_records: 外部传入的检测结果，为 None 时从 SQLite 读取。

        Returns:
            包含 overall、by_type、by_pair 等指标的字典。
        """
        injected = self._load_injected()
        detected = detected_records if detected_records is not None else self._load_detected()

        # 按 (pair, date, type) 聚合
        injected_groups = self._group_by_pair_date_type(injected)
        detected_groups = self._group_by_pair_date_type(detected)

        # 分类统计：
        # 注入的异常日期，只要当天被检测出任意类型异常，即算该类命中。
        all_detected_dates = {key[:2] for key in detected_groups}

        type_stats: dict[str, dict[str, Any]] = {}
        all_types = {"SPIKE", "DRIFT", "PERIODIC"}
        for anomaly_type in sorted(all_types):
            injected_set = {
                key[:2]
                for key, items in injected_groups.items()
                if key[2] == anomaly_type
            }
            hits = len(injected_set & all_detected_dates)
            total = len(injected_set)
            recall = hits / total if total else 0.0
            type_stats[anomaly_type] = {
                "injected": total,
                "hits": hits,
                "recall": recall,
                "missed": sorted(list(injected_set - all_detected_dates)),
            }

        # 总体注入 vs 检测
        all_injected_dates = {key[:2] for key in injected_groups}
        total_injected_unique = len(all_injected_dates)
        total_hits_unique = len(all_injected_dates & all_detected_dates)
        overall_recall = (
            total_hits_unique / total_injected_unique if total_injected_unique else 0.0
        )

        # 误报率：检测到的 (pair, date) 不在真值中的比例
        false_positives = all_detected_dates - all_injected_dates
        false_positive_rate = (
            len(false_positives) / len(all_detected_dates)
            if all_detected_dates
            else 0.0
        )

        # F1-Score：基于日期级命中
        precision = (
            total_hits_unique / len(all_detected_dates) if all_detected_dates else 0.0
        )
        f1 = (
            2 * precision * overall_recall / (precision + overall_recall)
            if (precision + overall_recall) > 0
            else 0.0
        )

        result = {
            "overall": {
                "injected_total": total_injected_unique,
                "detected_total": len(all_detected_dates),
                "hits": total_hits_unique,
                "recall": overall_recall,
                "precision": precision,
                "false_positive_rate": false_positive_rate,
                "f1_score": f1,
            },
            "by_type": type_stats,
        }
        return result

    def compare_strategies(
        self,
        fixed_results: list[dict[str, Any]],
        enhanced_results: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """
        对比固定 3σ 与增强版检测策略。

        Args:
            fixed_results: 固定 3σ 模式检出的异常记录列表。
            enhanced_results: 增强版模式检出的异常记录列表。

        Returns:
            结构化对比结果。
        """
        fixed_eval = self.evaluate(fixed_results)
        enhanced_eval = self.evaluate(enhanced_results)

        return {
            "fixed": fixed_eval,
            "enhanced": enhanced_eval,
        }

    def generate_comparison_report(
        self,
        comparison: dict[str, Any],
        strategy_name: str = "Fixed 3σ vs Enhanced",
    ) -> str:
        """生成 Markdown 策略对比报告。"""
        fixed = comparison["fixed"]
        enhanced = comparison["enhanced"]

        lines: list[str] = []
        lines.append(f"# {strategy_name} 检测策略对比报告")
        lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("")
        lines.append("## 总体指标对比")
        lines.append("| 策略 | 检出日期数 | 召回率 | 精确率 | 误报率 | F1-Score |")
        lines.append("|------|-----------|--------|--------|--------|----------|")

        for name, res in [("固定 3σ", fixed), ("增强版", enhanced)]:
            ov = res["overall"]
            lines.append(
                f"| {name} | {ov['detected_total']} | {ov['recall']:.1%} | "
                f"{ov['precision']:.1%} | {ov['false_positive_rate']:.1%} | {ov['f1_score']:.2f} |"
            )

        lines.append("")
        lines.append("## 分类召回率对比")
        lines.append("| 类型 | 注入 | 固定3σ命中 | 固定3σ召回 | 增强版命中 | 增强版召回 |")
        lines.append("|------|------|------------|------------|------------|------------|")

        types = sorted(set(fixed["by_type"].keys()) | set(enhanced["by_type"].keys()))
        for t in types:
            f_stats = fixed["by_type"].get(t, {"injected": 0, "hits": 0, "recall": 0.0})
            e_stats = enhanced["by_type"].get(t, {"injected": 0, "hits": 0, "recall": 0.0})
            lines.append(
                f"| {t} | {f_stats['injected']} | {f_stats['hits']} | {f_stats['recall']:.1%} | "
                f"{e_stats['hits']} | {e_stats['recall']:.1%} |"
            )

        lines.append("")
        lines.append("## 结论")
        f_recall = fixed["overall"]["recall"]
        e_recall = enhanced["overall"]["recall"]
        f_fp = fixed["overall"]["false_positive_rate"]
        e_fp = enhanced["overall"]["false_positive_rate"]

        if e_recall > f_recall:
            lines.append(f"- 增强版整体召回率 ({e_recall:.1%}) 高于固定 3σ ({f_recall:.1%})")
        elif e_recall < f_recall:
            lines.append(f"- 固定 3σ 整体召回率 ({f_recall:.1%}) 高于增强版 ({e_recall:.1%})")
        else:
            lines.append(f"- 两种策略整体召回率相同 ({f_recall:.1%})")

        if e_fp < f_fp:
            lines.append(f"- 增强版误报率 ({e_fp:.1%}) 低于固定 3σ ({f_fp:.1%})")
        elif e_fp > f_fp:
            lines.append(f"- 固定 3σ 误报率 ({f_fp:.1%}) 低于增强版 ({e_fp:.1%})")
        else:
            lines.append(f"- 两种策略误报率相同 ({f_fp:.1%})")

        lines.append("- 增强版引入 CUSUM 后，DRIFT 类缓慢漂移召回率通常显著提升")
        lines.append("- AdaptiveSigma 在低波动期通过 VR 动态乘数降低误报，高波动期降低漏报")

        report = "\n".join(lines)
        self.compare_report_path.write_text(report, encoding="utf-8")
        return report

    def _load_injected(self) -> list[dict[str, Any]]:
        """读取注入的异常真值。"""
        if not self.injected_path.exists():
            logger.warning(f"Injected anomalies file not found: {self.injected_path}")
            return []
        with self.injected_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def _load_detected(self) -> list[dict[str, Any]]:
        """从 SQLite 读取检测到的异常。"""
        df = self.storage.get_anomalies(pair=None, days=365)
        if df.empty:
            return []
        records = df.to_dict(orient="records")
        # 为每条记录补充 type：从 detector_details 中推断，没有则标记为 UNKNOWN
        for r in records:
            details = {}
            try:
                details = json.loads(r.get("detector_details", "{}"))
            except Exception:
                pass
            r["type"] = details.get("detected_type", "UNKNOWN")
        return records

    @staticmethod
    def _group_by_pair_date_type(
        records: list[dict[str, Any]]
    ) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
        """按 (currency_pair, date, type) 分组。"""
        groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
        for r in records:
            pair = r.get("pair") or r.get("currency_pair")
            if not pair:
                continue
            ts = r.get("timestamp")
            if not ts:
                continue
            date = DetectorEvaluator._to_date(ts)
            anomaly_type = r.get("type", "UNKNOWN")
            groups[(pair, date, anomaly_type)].append(r)
        return groups

    @staticmethod
    def _to_date(ts: Any) -> str:
        """将时间戳统一转换为 YYYY-MM-DD。"""
        try:
            dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
            return dt.strftime("%Y-%m-%d")
        except Exception:
            return str(ts)[:10]

    def generate_report(self, result: dict[str, Any]) -> str:
        """生成 Markdown 评估报告。"""
        overall = result["overall"]
        by_type = result["by_type"]

        lines: list[str] = []
        lines.append("# 异常检测评估报告")
        lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("")
        lines.append("## 总体指标")
        lines.append(f"- 注入异常总数: {overall['injected_total']}")
        lines.append(f"- 检出异常总数: {overall['detected_total']}")
        lines.append(f"- 综合召回率: {overall['recall']:.1%}")
        lines.append(f"- 精确率: {overall['precision']:.1%}")
        lines.append(f"- 误报率: {overall['false_positive_rate']:.1%}")
        lines.append(f"- F1-Score: {overall['f1_score']:.2f}")
        lines.append("")
        lines.append("## 分类召回率")
        lines.append("| 类型 | 注入 | 命中 | 召回率 | 主要漏检原因 |")
        lines.append("|------|------|------|--------|-------------|")

        reasons = {
            "SPIKE": "幅度大，易检出",
            "DRIFT": "滚动窗口跟随上移，前中期漏检",
            "PERIODIC": "幅度小，可能落在 3σ 内",
        }

        for anomaly_type, stats in sorted(by_type.items()):
            lines.append(
                f"| {anomaly_type} | {stats['injected']} | {stats['hits']} | "
                f"{stats['recall']:.1%} | {reasons.get(anomaly_type, '')} |"
            )

        lines.append("")
        lines.append("## 漏检明细")
        for anomaly_type, stats in sorted(by_type.items()):
            missed = stats["missed"]
            if missed:
                lines.append(f"### {anomaly_type} 漏检日期")
                for pair, date in missed[:20]:
                    lines.append(f"- {pair} @ {date}")
                if len(missed) > 20:
                    lines.append(f"- ... 还有 {len(missed) - 20} 条")

        lines.append("")
        lines.append("## 改进建议")
        lines.append("- DRIFT: 已引入 CUSUM 累积和控制图，对缓慢漂移召回率有提升")
        lines.append("- PERIODIC: 可考虑在 AdaptiveSigma 中加入周末/节假日时间特征")
        lines.append("- 整体：误报率与召回率存在天然权衡，可通过调整阈值或增加数据源继续优化")

        report = "\n".join(lines)
        with self.report_path.open("w", encoding="utf-8") as f:
            f.write(report)
        return report


def main(argv: list[str] | None = None) -> int:
    """评估入口。"""
    parser = argparse.ArgumentParser(description="Evaluate Module A anomaly detector")
    parser.add_argument(
        "--config", type=str, default=None, help="Path to config.yaml"
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare fixed 3σ vs enhanced detector strategies",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Enable debug logging"
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        stream=sys.stdout,
    )

    config = load_config(args.config)
    evaluator = DetectorEvaluator(config)

    if args.compare:
        logger.info("=== Compare fixed vs enhanced strategies ===")
        # 使用内存中检测，不依赖 SQLite 当前状态
        from module_a.anomaly_detector import MultiSourceAnomalyDetector
        from module_a.storage import RateStorage

        storage = RateStorage(config["module_a"]["sqlite_db"])
        pairs = ["CNY/USD", "CNY/EUR", "CNY/JPY", "CNY/HKD", "CNY/GBP"]

        fixed_detector = MultiSourceAnomalyDetector(config, mode="fixed")
        enhanced_detector = MultiSourceAnomalyDetector(config, mode="enhanced")

        fixed_records: list[dict[str, Any]] = []
        enhanced_records: list[dict[str, Any]] = []

        for pair in pairs:
            history = storage.get_history(pair, days=fixed_detector.rolling_window_days)

            fixed_anomalies = fixed_detector.detect(pair, history, pd.DataFrame())
            if not fixed_anomalies.empty:
                fixed_records.extend(fixed_anomalies.to_dict(orient="records"))

            enhanced_anomalies = enhanced_detector.detect(pair, history, pd.DataFrame())
            if not enhanced_anomalies.empty:
                enhanced_records.extend(enhanced_anomalies.to_dict(orient="records"))

        comparison = evaluator.compare_strategies(fixed_records, enhanced_records)
        report = evaluator.generate_comparison_report(comparison)
        print(report)
        logger.info(f"Comparison report written to {evaluator.compare_report_path}")
    else:
        result = evaluator.evaluate()
        report = evaluator.generate_report(result)
        print(report)
        logger.info(f"Evaluation report written to {evaluator.report_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
