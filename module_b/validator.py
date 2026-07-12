"""
Module B 逐步校验器（重构版）。

核心职责：
1. 从 YAML 配置加载校验规则，通过 RuleEngine 动态执行。
2. 不再硬编码血缘——血缘由调用方通过 LineageTracker 独立维护。
3. 将校验点保存到 SQLite。
4. 生成给 LLM 的结构化摘要（含 Top3 样本）。

设计原则：
- 校验器只关心「规则是否通过」，不关心「血缘怎么记录」。
- 血缘追踪在数据处理阶段完成，与校验解耦。
"""

from __future__ import annotations

import json
import sqlite3
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
from loguru import logger

import sys
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.config_loader import load_config
from module_b.checkpoint import Checkpoint
from module_b.rule_engine import RuleEngine, RuleResult


TODAY = date.today()


class StepwiseValidator:
    """逐步 ETL 校验器——配置驱动，血缘解耦。"""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.checkpoints: list[Checkpoint] = []

        config = load_config()
        module_b_cfg = config["module_b"]

        # 规则引擎从 YAML 加载配置
        rules_cfg = module_b_cfg.get("validation_rules", {})
        self.rule_engine = RuleEngine(rules_cfg)

        self.db_path = Path(db_path) if db_path else Path(module_b_cfg.get("db_path", "data/module_b/checkpoints.db"))
        self._db_dir = self.db_path.parent
        self._db_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Helpers（保留与数据计算相关的辅助方法）
    # ------------------------------------------------------------------

    def _amount_eq(self, a: float, b: float) -> bool:
        """金额比较，允许配置的浮点误差。"""
        return round(abs(a - b), 3) <= self.rule_engine.amount_tolerance

    def _find_dropped_amount(
        self, raw_df: pd.DataFrame, cleaned_df: pd.DataFrame
    ) -> tuple[float, pd.DataFrame]:
        """
        精确复现 generator.py 的清洗流程，返回：
        - 被丢弃行的金额总和
        - 负金额的被丢弃行 DataFrame（用于 Top3 样本）
        """
        working = raw_df.copy()
        dropped_list: list[pd.DataFrame] = []

        # 步骤1：过滤空 order_id
        empty_id_mask = working["order_id"].isna() | (
            working["order_id"].astype(str).str.strip() == ""
        )
        dropped_list.append(working[empty_id_mask].copy())
        working = working[~empty_id_mask].copy()

        # 步骤2：过滤 amount <= 0
        negative_mask = working["amount"] <= 0
        dropped_list.append(working[negative_mask].copy())
        working = working[~negative_mask].copy()

        # 步骤3：UNKNOWN → FAILED（不丢弃）
        working["status"] = working["status"].replace({"UNKNOWN": "FAILED"})

        # 步骤4：去重
        before_dedup = working.copy()
        working = working.drop_duplicates(keep="first")
        duplicate_mask = ~before_dedup.index.isin(working.index)
        dropped_list.append(before_dedup[duplicate_mask].copy())

        # 步骤5：过滤未来日期
        future_mask = working["pay_time"].dt.date > TODAY
        dropped_list.append(working[future_mask].copy())

        all_dropped = pd.concat(dropped_list, ignore_index=True)
        negative_dropped = all_dropped[all_dropped["amount"] <= 0]
        return float(all_dropped["amount"].sum()), negative_dropped

    def _format_rules(self, rule_results: list[RuleResult]) -> list[str]:
        """将 RuleResult 列表格式化为可读的规则描述。"""
        return [f"{r.rule_type}: {r.description}" + (f" [{r.message}]" if r.message else "") for r in rule_results]

    def _build_status(self, rule_results: list[RuleResult]) -> str:
        """根据规则结果确定 checkpoint 状态。"""
        if not rule_results:
            return "PASS"
        failures = [r for r in rule_results if not r.passed]
        if failures:
            return "FAIL"
        return "PASS"

    def _collect_anomalies(self, rule_results: list[RuleResult]) -> list[str]:
        """收集所有失败的规则消息。"""
        return [r.message for r in rule_results if not r.passed and r.message]

    # ------------------------------------------------------------------
    # Step validators（配置驱动）
    # ------------------------------------------------------------------

    def validate_step1_generate(self, raw_df: pd.DataFrame) -> Checkpoint:
        """Step 1：校验原始数据基线（配置驱动）。"""
        results = self.rule_engine.execute_step(
            "生成原始数据",
            df=raw_df,
        )

        rows = len(raw_df)
        total_amount = float(raw_df["amount"].sum())

        cp = Checkpoint(
            step_name="生成原始数据",
            input_rows=rows,
            output_rows=rows,
            dropped_rows=0,
            input_amount=total_amount,
            output_amount=total_amount,
            dropped_amount=0.0,
            rules_applied=self._format_rules(results),
            anomalies=self._collect_anomalies(results),
            status=self._build_status(results),
        )
        self.checkpoints.append(cp)
        return cp

    def validate_step2_clean(self, raw_df: pd.DataFrame, cleaned_df: pd.DataFrame) -> Checkpoint:
        """Step 2：校验清洗步骤（配置驱动）。"""
        prev_cp = self.checkpoints[-1] if self.checkpoints else None
        if prev_cp and prev_cp.status == "FAIL":
            cp = Checkpoint(
                step_name="清洗",
                input_rows=len(raw_df),
                output_rows=0,
                dropped_rows=0,
                input_amount=float(raw_df["amount"].sum()),
                output_amount=0.0,
                dropped_amount=0.0,
                status="SKIPPED",
                anomalies=["前置步骤失败，本步骤跳过"],
            )
            self.checkpoints.append(cp)
            return cp

        raw_rows = len(raw_df)
        cleaned_rows = len(cleaned_df)
        dropped_rows = raw_rows - cleaned_rows
        raw_sum = float(raw_df["amount"].sum())
        cleaned_sum = float(cleaned_df["amount"].sum())

        dropped_amount_total, negative_dropped = self._find_dropped_amount(raw_df, cleaned_df)

        # 用规则引擎执行配置中的规则
        results = self.rule_engine.execute_step(
            "清洗",
            input_df=raw_df,
            output_df=cleaned_df,
            dropped_rows=dropped_rows,
            dropped_amount=dropped_amount_total,
        )

        status = self._build_status(results)
        anomalies = self._collect_anomalies(results)

        # 金额守恒额外校验（索引差集角度，与规则引擎交叉验证）
        dropped_indices = raw_df.index.difference(cleaned_df.index)
        dropped_df = raw_df.loc[dropped_indices]
        dropped_amount = float(dropped_df["amount"].sum())
        expected_cleaned_sum = raw_sum - dropped_amount
        if not self._amount_eq(expected_cleaned_sum, cleaned_sum):
            msg = (
                f"金额不守恒(索引验证): 预期{expected_cleaned_sum:,.2f}, "
                f"实际{cleaned_sum:,.2f}, 差异{abs(expected_cleaned_sum - cleaned_sum):,.2f}"
            )
            anomalies.append(msg)
            status = "FAIL"

        # 统计各类丢弃原因（用于 rules_applied 展示）
        null_count = raw_df["order_id"].isna().sum() + (raw_df["order_id"].astype(str).str.strip() == "").sum()
        negative_count = (raw_df["amount"] <= 0).sum()
        future_count = (pd.to_datetime(raw_df["pay_time"]).dt.date > pd.Timestamp("today").date()).sum()
        duplicate_count = max(0, dropped_rows - null_count - negative_count - future_count)

        rules = self._format_rules(results)
        rules.extend([
            f"过滤空order_id: {null_count}行",
            f"过滤负金额: {negative_count}行",
            f"过滤未来日期: {future_count}行",
            f"去重: {duplicate_count}行",
        ])

        # Top3 样本
        sample_cases: list[dict[str, Any]] = []
        if not negative_dropped.empty:
            top_negative = negative_dropped.nsmallest(3, "amount").copy()
            top_negative["pay_time"] = top_negative["pay_time"].dt.strftime("%Y-%m-%d %H:%M:%S")
            sample_cases = top_negative[["order_id", "amount", "status", "pay_time", "channel"]].to_dict(orient="records")

        cp = Checkpoint(
            step_name="清洗",
            input_rows=raw_rows,
            output_rows=cleaned_rows,
            dropped_rows=dropped_rows,
            input_amount=raw_sum,
            output_amount=cleaned_sum,
            dropped_amount=dropped_amount_total,
            rules_applied=rules,
            anomalies=anomalies,
            sample_cases=sample_cases,
            status=status,
        )
        self.checkpoints.append(cp)
        return cp

    def validate_step3_standardize(
        self, cleaned_df: pd.DataFrame, standardized_df: pd.DataFrame
    ) -> Checkpoint:
        """Step 3：校验标准化步骤（配置驱动）。"""
        prev_cp = self.checkpoints[-1] if self.checkpoints else None
        if prev_cp and prev_cp.status == "FAIL":
            cp = Checkpoint(
                step_name="标准化",
                input_rows=len(cleaned_df),
                output_rows=0,
                dropped_rows=0,
                input_amount=float(cleaned_df["amount"].sum()),
                output_amount=0.0,
                dropped_amount=0.0,
                status="SKIPPED",
                anomalies=["前置步骤失败，本步骤跳过"],
            )
            self.checkpoints.append(cp)
            return cp

        results = self.rule_engine.execute_step(
            "标准化",
            input_df=cleaned_df,
            output_df=standardized_df,
        )

        cp = Checkpoint(
            step_name="标准化",
            input_rows=len(cleaned_df),
            output_rows=len(standardized_df),
            dropped_rows=0,
            input_amount=float(cleaned_df["amount"].sum()),
            output_amount=float(standardized_df["amount"].sum()),
            dropped_amount=0.0,
            rules_applied=self._format_rules(results),
            anomalies=self._collect_anomalies(results),
            status=self._build_status(results),
        )
        self.checkpoints.append(cp)
        return cp

    def validate_step4_aggregate(
        self, standardized_df: pd.DataFrame, summary_df: pd.DataFrame
    ) -> Checkpoint:
        """Step 4：校验汇总步骤（配置驱动）。"""
        prev_cp = self.checkpoints[-1] if self.checkpoints else None
        if prev_cp and prev_cp.status == "FAIL":
            cp = Checkpoint(
                step_name="汇总",
                input_rows=len(standardized_df),
                output_rows=0,
                dropped_rows=0,
                input_amount=float(standardized_df["amount"].sum()),
                output_amount=0.0,
                dropped_amount=0.0,
                status="SKIPPED",
                anomalies=["前置步骤失败，本步骤跳过"],
            )
            self.checkpoints.append(cp)
            return cp

        results = self.rule_engine.execute_step(
            "汇总",
            input_df=standardized_df,
            output_df=summary_df,
        )

        status = self._build_status(results)
        anomalies = self._collect_anomalies(results)

        cp = Checkpoint(
            step_name="汇总",
            input_rows=len(standardized_df),
            output_rows=len(summary_df),
            dropped_rows=0,
            input_amount=float(standardized_df["amount"].sum()),
            output_amount=float(summary_df["total_amount"].sum()),
            dropped_amount=0.0,
            rules_applied=self._format_rules(results),
            anomalies=anomalies,
            status=status,
        )
        self.checkpoints.append(cp)
        return cp

    # ------------------------------------------------------------------
    # Persistence（只保存 checkpoints，血缘由 LineageTracker 独立保存）
    # ------------------------------------------------------------------

    def save_to_sqlite(self) -> None:
        """将 checkpoints 保存到 SQLite。"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS checkpoints (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    step_name TEXT NOT NULL,
                    input_rows INTEGER,
                    output_rows INTEGER,
                    dropped_rows INTEGER,
                    input_amount REAL,
                    output_amount REAL,
                    dropped_amount REAL,
                    status TEXT,
                    timestamp TEXT,
                    anomalies_json TEXT,
                    sample_cases_json TEXT
                )
            """)

            for cp in self.checkpoints:
                cursor.execute(
                    """
                    INSERT INTO checkpoints
                    (step_name, input_rows, output_rows, dropped_rows,
                     input_amount, output_amount, dropped_amount, status,
                     timestamp, anomalies_json, sample_cases_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cp.step_name,
                        cp.input_rows,
                        cp.output_rows,
                        cp.dropped_rows,
                        cp.input_amount,
                        cp.output_amount,
                        cp.dropped_amount,
                        cp.status,
                        cp.timestamp.isoformat(),
                        json.dumps(cp.anomalies, ensure_ascii=False),
                        json.dumps(cp.sample_cases, ensure_ascii=False),
                    ),
                )

            conn.commit()
        logger.info(f"Saved {len(self.checkpoints)} checkpoints to {self.db_path}")

    # ------------------------------------------------------------------
    # AI summary
    # ------------------------------------------------------------------

    def generate_ai_summary(self) -> dict[str, Any]:
        """生成给 LLM 的结构化摘要。"""
        failed = [cp for cp in self.checkpoints if cp.status in ("FAIL", "WARN")]
        if not failed:
            return {
                "failed_step": "无",
                "check_type": "无",
                "expected": 0.0,
                "actual": 0.0,
                "diff": 0.0,
                "affected_rows": 0,
                "top_cases": [],
                "lineage_hint": "所有校验点通过",
            }

        target = failed[0]
        expected = target.input_amount
        actual = target.output_amount
        diff = round(abs(expected - actual), 2)

        if target.step_name == "汇总":
            lineage_hint = (
                "daily_summary.total_amount 来自 cleaned_orders.amount 的 SUM，"
                "按 date+status 分组。金额不守恒通常由浮点精度或汇总前数据被修改导致。"
            )
        elif target.step_name == "清洗":
            lineage_hint = (
                "cleaned_orders.amount 来自 raw_orders.amount 经 amount>0 过滤。"
                "金额不守恒通常由过滤条件遗漏或负金额处理错误导致。"
            )
        elif target.step_name == "标准化":
            lineage_hint = (
                "standardized_orders 是 cleaned_orders 的透传/映射，不应改变行数和金额。"
            )
        else:
            lineage_hint = "原始数据生成阶段异常，请检查上游数据源。"

        return {
            "failed_step": target.step_name,
            "check_type": target.anomalies[0] if target.anomalies else "未知校验项",
            "expected": expected,
            "actual": actual,
            "diff": diff,
            "affected_rows": target.dropped_rows if target.dropped_rows > 0 else target.output_rows,
            "top_cases": target.sample_cases[:3],
            "lineage_hint": lineage_hint,
        }
