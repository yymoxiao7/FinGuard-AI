"""
Module B 轻量级规则引擎。

从 YAML 配置加载校验规则，按步骤动态执行。
支持扩展：新增规则类型只需在 RuleEngine._handlers 中注册处理方法。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd
from loguru import logger


@dataclass
class RuleResult:
    """单条规则的校验结果。"""

    rule_type: str
    description: str
    passed: bool
    message: str = ""
    details: dict[str, Any] = field(default_factory=dict)


class RuleEngine:
    """配置驱动的规则引擎。"""

    def __init__(self, rules_config: dict[str, Any]) -> None:
        self.steps_config = rules_config.get("steps", [])
        self.amount_tolerance = rules_config.get("amount_tolerance", 0.001)

        # 规则类型 → 处理方法的映射（可扩展）
        self._handlers: dict[str, Callable] = {
            "not_empty": self._check_not_empty,
            "amount_nonzero": self._check_amount_nonzero,
            "amount_not_all_negative": self._check_amount_not_all_negative,
            "row_conservation": self._check_row_conservation,
            "amount_conservation": self._check_amount_conservation,
            "row_invariant": self._check_row_invariant,
            "amount_invariant": self._check_amount_invariant,
            "enum_constraint": self._check_enum_constraint,
            "aggregation_completeness": self._check_aggregation_completeness,
            "sample_top_negative": self._check_sample_top_negative,
        }

    # ------------------------------------------------------------------
    # 公共接口
    # ------------------------------------------------------------------
    def get_step_rules(self, step_name: str) -> list[dict]:
        """从配置中获取指定步骤的规则列表。"""
        for step in self.steps_config:
            if step.get("name") == step_name:
                return step.get("checks", [])
        return []

    def execute_step(self, step_name: str, **context) -> list[RuleResult]:
        """执行指定步骤的所有规则，返回结果列表。"""
        rules = self.get_step_rules(step_name)
        if not rules:
            logger.warning(f"步骤 [{step_name}] 未配置任何规则")

        results: list[RuleResult] = []
        for rule in rules:
            rule_type = rule.get("type", "")
            handler = self._handlers.get(rule_type)
            if handler:
                result = handler(rule, **context)
                results.append(result)
            else:
                results.append(
                    RuleResult(
                        rule_type=rule_type,
                        description=rule.get("description", ""),
                        passed=False,
                        message=f"未知的规则类型: {rule_type}",
                    )
                )
        return results

    @staticmethod
    def all_passed(results: list[RuleResult]) -> bool:
        """检查所有规则是否通过。"""
        return all(r.passed for r in results)

    # ------------------------------------------------------------------
    # 具体规则实现（按 type 路由）
    # ------------------------------------------------------------------

    def _check_not_empty(self, rule: dict, df: pd.DataFrame | None = None, **_) -> RuleResult:
        desc = rule.get("description", "数据非空")
        if df is None or df.empty:
            return RuleResult("not_empty", desc, False, "数据为空")
        return RuleResult("not_empty", desc, True, "", {"rows": len(df)})

    def _check_amount_nonzero(self, rule: dict, df: pd.DataFrame | None = None, **_) -> RuleResult:
        field = rule.get("field", "amount")
        desc = rule.get("description", "金额非零")
        if df is None or field not in df.columns:
            return RuleResult("amount_nonzero", desc, False, f"字段不存在: {field}")
        total = float(df[field].sum())
        if total == 0:
            return RuleResult("amount_nonzero", desc, False, "金额总和为0")
        return RuleResult("amount_nonzero", desc, True, "", {"total_amount": total})

    def _check_amount_not_all_negative(self, rule: dict, df: pd.DataFrame | None = None, **_) -> RuleResult:
        field = rule.get("field", "amount")
        desc = rule.get("description", "金额不全为负")
        if df is None or field not in df.columns:
            return RuleResult("amount_not_all_negative", desc, False, f"字段不存在: {field}")
        if (df[field] <= 0).all():
            return RuleResult("amount_not_all_negative", desc, False, "金额全为负数或0")
        return RuleResult("amount_not_all_negative", desc, True, "")

    def _check_row_conservation(
        self, rule: dict,
        input_df: pd.DataFrame | None = None,
        output_df: pd.DataFrame | None = None,
        dropped_rows: int = 0,
        **_
    ) -> RuleResult:
        desc = rule.get("description", "行数守恒")
        if input_df is None or output_df is None:
            return RuleResult("row_conservation", desc, False, "缺少输入/输出数据")
        input_rows = len(input_df)
        output_rows = len(output_df)
        if input_rows != output_rows + dropped_rows:
            return RuleResult(
                "row_conservation", desc, False,
                f"行数不守恒: 输入{input_rows}, 输出{output_rows}, 丢弃{dropped_rows}",
                {"input_rows": input_rows, "output_rows": output_rows, "dropped_rows": dropped_rows}
            )
        return RuleResult("row_conservation", desc, True, "", {"input_rows": input_rows, "output_rows": output_rows})

    def _check_amount_conservation(
        self, rule: dict,
        input_df: pd.DataFrame | None = None,
        output_df: pd.DataFrame | None = None,
        dropped_amount: float = 0.0,
        **_
    ) -> RuleResult:
        desc = rule.get("description", "金额守恒")
        if input_df is None or output_df is None:
            return RuleResult("amount_conservation", desc, False, "缺少输入/输出数据")
        input_sum = float(input_df["amount"].sum())
        # 汇总步骤：输出字段可能是 total_amount
        output_amount_field = "total_amount" if "total_amount" in output_df.columns else "amount"
        output_sum = float(output_df[output_amount_field].sum())
        diff = abs(input_sum - dropped_amount - output_sum)
        if diff > self.amount_tolerance:
            return RuleResult(
                "amount_conservation", desc, False,
                f"金额不守恒: 差异{diff:,.4f}",
                {"input_amount": input_sum, "output_amount": output_sum, "dropped_amount": dropped_amount, "diff": diff}
            )
        return RuleResult("amount_conservation", desc, True, "", {"diff": diff})

    def _check_row_invariant(
        self, rule: dict,
        input_df: pd.DataFrame | None = None,
        output_df: pd.DataFrame | None = None,
        **_
    ) -> RuleResult:
        desc = rule.get("description", "行数不变")
        if input_df is None or output_df is None:
            return RuleResult("row_invariant", desc, False, "缺少输入/输出数据")
        if len(input_df) != len(output_df):
            return RuleResult(
                "row_invariant", desc, False,
                f"行数改变: 输入{len(input_df)}, 输出{len(output_df)}",
                {"input_rows": len(input_df), "output_rows": len(output_df)}
            )
        return RuleResult("row_invariant", desc, True, "")

    def _check_amount_invariant(
        self, rule: dict,
        input_df: pd.DataFrame | None = None,
        output_df: pd.DataFrame | None = None,
        **_
    ) -> RuleResult:
        desc = rule.get("description", "金额不变")
        if input_df is None or output_df is None:
            return RuleResult("amount_invariant", desc, False, "缺少输入/输出数据")
        input_sum = float(input_df["amount"].sum())
        output_sum = float(output_df["amount"].sum())
        diff = abs(input_sum - output_sum)
        if diff > self.amount_tolerance:
            return RuleResult(
                "amount_invariant", desc, False,
                f"金额改变: 差异{diff:,.4f}",
                {"input_amount": input_sum, "output_amount": output_sum, "diff": diff}
            )
        return RuleResult("amount_invariant", desc, True, "", {"diff": diff})

    def _check_enum_constraint(self, rule: dict, input_df: pd.DataFrame | None = None, output_df: pd.DataFrame | None = None, df: pd.DataFrame | None = None, **_) -> RuleResult:
        field = rule.get("field", "")
        allowed = set(rule.get("allowed_values", []))
        desc = rule.get("description", f"{field}枚举约束")
        # 标准化/清洗步骤：优先检查 output_df（输出才是关注点）
        target_df = output_df if output_df is not None else (df if df is not None else input_df)
        if target_df is None or field not in target_df.columns:
            return RuleResult("enum_constraint", desc, False, f"字段不存在: {field}")
        actual = set(target_df[field].unique())
        invalid = actual - allowed
        if invalid:
            return RuleResult(
                "enum_constraint", desc, False,
                f"非法值: {invalid}",
                {"invalid": list(invalid), "allowed": list(allowed), "actual": list(actual)}
            )
        return RuleResult("enum_constraint", desc, True, "", {"allowed": list(allowed)})

    def _check_aggregation_completeness(
        self, rule: dict,
        input_df: pd.DataFrame | None = None,
        output_df: pd.DataFrame | None = None,
        **_
    ) -> RuleResult:
        group_by = rule.get("group_by", ["date", "status"])
        desc = rule.get("description", "聚合完整性")
        if input_df is None or output_df is None:
            return RuleResult("aggregation_completeness", desc, False, "缺少输入/输出数据")

        working = input_df.copy()
        working["date"] = pd.to_datetime(working["pay_time"]).dt.date
        expected = working.groupby(group_by).ngroups
        actual = len(output_df)
        if expected != actual:
            return RuleResult(
                "aggregation_completeness", desc, False,
                f"期望{expected}组, 实际{actual}组",
                {"expected_groups": expected, "actual_groups": actual}
            )
        return RuleResult("aggregation_completeness", desc, True, "", {"groups": actual})

    def _check_sample_top_negative(
        self, rule: dict, input_df: pd.DataFrame | None = None, output_df: pd.DataFrame | None = None, df: pd.DataFrame | None = None, **_
    ) -> RuleResult:
        field = rule.get("field", "amount")
        limit = rule.get("limit", 3)
        desc = rule.get("description", f"Top{limit}负金额样本")
        target_df = output_df if output_df is not None else (df if df is not None else input_df)
        if target_df is None or field not in target_df.columns:
            return RuleResult("sample_top_negative", desc, True, "", {"note": "字段不存在，跳过采样"})

        # 这里只校验规则配置本身是否合法，实际采样在 validator 层做
        return RuleResult("sample_top_negative", desc, True, "", {"limit": limit, "field": field})
