"""
Module C ACCOUNTING（账务口径）对账规则。

覆盖暂应收 vs 实收的汇总对账场景，
检测记账汇率 vs 结算汇率差异、汇兑损益、手续费差异，并联动 Module A。

业务层级说明：
- 本场景属于**会计期间差异**——月初暂估时用的汇率 vs 月末结算时实际汇率。
- 与 EXTERNAL_FUND 的【资金执行层】汇率差异不同，这里的差异属于财务确认层面的正常波动。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from module_c.models import Discrepancy, DiscrepancyType, FxGainLoss, SceneType, Severity
from module_c.rules.base import Rule, RuleResult


logger = logging.getLogger(__name__)


@dataclass
class AccountingRuleResult(RuleResult):
    """账务规则结构化返回，兼容统一 RuleResult 接口。"""

    discrepancies: list[Discrepancy] = field(default_factory=list)
    fx_records: list[FxGainLoss] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


class _AccountingRuleBase(Rule):
    """账务口径对账规则基类。"""

    @property
    def scene(self) -> SceneType:
        return SceneType.ACCOUNTING


class FxDifferenceRule(_AccountingRuleBase):
    """
    汇率差异规则：记账汇率 vs 结算汇率。

    使用相对差异率（而非绝对差值）进行比较，避免 USD/CNY=7.01 与 USD/CNY=14
    这种差异量级完全不同的场景被同等对待。
    """

    @property
    def name(self) -> str:
        return "FxDifferenceRule"

    def apply(
        self,
        matched: list[tuple[dict[str, Any], dict[str, Any]]],
        unmatched_a: list[dict[str, Any]],
        unmatched_b: list[dict[str, Any]],
        context: dict[str, Any],
    ) -> AccountingRuleResult:
        discrepancies: list[Discrepancy] = []
        tolerance_rate = Decimal(str(context.get("rate_tolerance", "0.001")))
        module_a_link = context.get("module_a_link")

        for rec_a, rec_b in matched:
            rate_accrued = self._get_amount(rec_a, "exchange_rate")
            rate_actual = self._get_amount(rec_b, "exchange_rate_settlement")
            if rate_accrued is None or rate_actual is None:
                continue
            if rate_accrued == Decimal("0"):
                continue

            diff_rate = abs(rate_accrued - rate_actual) / abs(rate_accrued)
            if diff_rate <= tolerance_rate:
                continue

            period = str(rec_a.get("period", ""))
            currency = str(rec_a.get("currency", "")).upper()
            anomaly = None
            if module_a_link and period and currency:
                try:
                    # ACCOUNTING 是月度汇总，必须查询整个账期内的异常
                    anomaly = module_a_link.get_rate_anomaly_by_period(currency, period)
                except Exception as exc:
                    logger.warning(f"Failed to query Module A anomaly: {exc}")

            # 会计期间差异无论是否关联汇率异常，均视为正常波动，最高 P1
            severity = min(
                self._severity_by_ratio(diff_rate),
                Severity.P1,
                key=lambda s: ["P2", "P1", "P0"].index(s.value),
            )

            if anomaly:
                discrepancies.append(
                    self._build_discrepancy(
                        context,
                        DiscrepancyType.RATE_MISMATCH,
                        severity,
                        rec_a,
                        rec_b,
                        rate_anomaly_linked=1,
                        description=(
                            f"【会计期间】记账汇率({rate_accrued}) vs 结算汇率({rate_actual})"
                            f"相对差异 {diff_rate:.2%}，期间存在汇率异常: {anomaly.get('anomaly_type', 'UNKNOWN')}"
                        ),
                    )
                )
            else:
                discrepancies.append(
                    self._build_discrepancy(
                        context,
                        DiscrepancyType.RATE_MISMATCH,
                        severity,
                        rec_a,
                        rec_b,
                        description=(
                            f"【会计期间】记账汇率({rate_accrued}) vs 结算汇率({rate_actual})"
                            f"相对差异 {diff_rate:.2%}"
                        ),
                    )
                )

        # 防御性处理：汇总对账中理论上应全匹配，但若存在未匹配要报警
        discrepancies.extend(self._check_unmatched(unmatched_a, unmatched_b, context))
        return AccountingRuleResult(discrepancies=discrepancies)

    def _check_unmatched(
        self,
        unmatched_a: list[dict[str, Any]],
        unmatched_b: list[dict[str, Any]],
        context: dict[str, Any],
    ) -> list[Discrepancy]:
        """检测汇总对账中的漏收/提前确认。"""
        discrepancies: list[Discrepancy] = []
        for rec in unmatched_a:
            discrepancies.append(
                self._build_discrepancy(
                    context,
                    DiscrepancyType.MISSING,
                    Severity.P0,
                    rec,
                    None,
                    description="【会计期间】暂应收有记录但实收无对应，可能漏收",
                )
            )
        for rec in unmatched_b:
            discrepancies.append(
                self._build_discrepancy(
                    context,
                    DiscrepancyType.MISSING,
                    Severity.P0,
                    None,
                    rec,
                    description="【会计期间】实收有记录但暂应收无对应，可能提前确认",
                )
            )
        return discrepancies


class RealizedGainLossRule(_AccountingRuleBase):
    """
    已实现汇兑损益规则。

    费用归属说明：
    - 纯汇率影响 = 实收本位币金额 - 暂应收本位币金额
    - 已实现汇兑损益 = 纯汇率影响 - 银行手续费
    - 手续费差异由 FeeVarianceRule 单独报告，本规则只报纯汇率影响部分，
      避免与手续费差异重复报警、归属不清。
    """

    @property
    def name(self) -> str:
        return "RealizedGainLossRule"

    def apply(
        self,
        matched: list[tuple[dict[str, Any], dict[str, Any]]],
        unmatched_a: list[dict[str, Any]],
        unmatched_b: list[dict[str, Any]],
        context: dict[str, Any],
    ) -> AccountingRuleResult:
        discrepancies: list[Discrepancy] = []
        fx_records: list[FxGainLoss] = []

        for rec_a, rec_b in matched:
            accrued_amount = self._get_amount(rec_a, "amount_base")
            actual_amount = self._get_amount(rec_b, "amount_received")
            bank_fee = self._get_amount(rec_b, "bank_fee") or Decimal("0")

            if accrued_amount is None or actual_amount is None:
                continue

            # 纯汇率影响（不含手续费）
            pure_fx_impact = actual_amount - accrued_amount
            # 已实现汇兑损益 = 纯汇率影响 - 银行手续费
            realized = pure_fx_impact - bank_fee

            fx_records.append(
                FxGainLoss(
                    period=str(rec_a.get("period", "")),
                    channel=str(rec_a.get("channel", "")),
                    currency=str(rec_a.get("currency", "")),
                    accrued_amount=accrued_amount,
                    actual_amount=actual_amount,
                    fx_difference=pure_fx_impact,
                    bank_fee=bank_fee,
                    realized_gain_loss=realized,
                    status="pending",
                )
            )

            if realized == Decimal("0"):
                continue

            # 按已实现损益相对暂应收金额分级
            severity = self._severity_by_ratio(
                abs(realized) / abs(accrued_amount)
                if accrued_amount != Decimal("0")
                else Decimal("0")
            )
            # 会计期间汇兑损益最高 P1
            severity = min(severity, Severity.P1, key=lambda s: ["P2", "P1", "P0"].index(s.value))

            description = (
                f"【会计期间】汇兑{'收益' if realized > 0 else '损失'} {abs(realized)} "
                f"(纯汇率影响 {pure_fx_impact}, 手续费 {bank_fee})"
            )
            discrepancies.append(
                self._build_discrepancy(
                    context,
                    DiscrepancyType.FX_GAIN_LOSS,
                    severity,
                    rec_a,
                    rec_b,
                    description=description,
                )
            )

        return AccountingRuleResult(discrepancies=discrepancies, fx_records=fx_records)


class FeeVarianceRule(_AccountingRuleBase):
    """手续费差异规则：预估手续费 vs 实际银行手续费。"""

    @property
    def name(self) -> str:
        return "FeeVarianceRule"

    def apply(
        self,
        matched: list[tuple[dict[str, Any], dict[str, Any]]],
        unmatched_a: list[dict[str, Any]],
        unmatched_b: list[dict[str, Any]],
        context: dict[str, Any],
    ) -> AccountingRuleResult:
        discrepancies: list[Discrepancy] = []
        tolerance = Decimal(str(context.get("amount_tolerance", "0.01")))

        for rec_a, rec_b in matched:
            fee_estimated = self._get_amount(rec_a, "estimated_fee")
            fee_actual = self._get_amount(rec_b, "bank_fee")
            if fee_estimated is None or fee_actual is None:
                continue
            diff = abs(fee_estimated - fee_actual)
            if diff <= tolerance:
                continue

            # 手续费差异按相对比例分级
            base = fee_estimated if fee_estimated != Decimal("0") else fee_actual
            ratio = diff / abs(base) if base != Decimal("0") else Decimal("0")
            severity = self._severity_by_ratio(ratio)

            discrepancies.append(
                self._build_discrepancy(
                    context,
                    DiscrepancyType.FEE_MISMATCH,
                    severity,
                    rec_a,
                    rec_b,
                    description=(
                        f"【会计期间】预估手续费({fee_estimated}) vs 实际手续费({fee_actual})差异 {diff}"
                    ),
                )
            )
        return AccountingRuleResult(discrepancies=discrepancies)


