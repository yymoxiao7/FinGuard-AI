"""
Module C EXTERNAL_FUND（外部资金）对账规则。

覆盖渠道应结算金额 vs 银行实际到账的汇总对账场景，
检测结算净额差异、手续费差异、汇率差异，并联动 Module A 的汇率异常。

业务层级说明：
- 本场景属于**资金执行层**——渠道承诺按某汇率/金额结算，银行实际到账的偏差。
- 与 ACCOUNTING 的【会计期间】汇率差异不同，这里的差异属于资金层面的实际差错。
"""

from __future__ import annotations

import logging
from decimal import Decimal
from typing import Any

from module_c.models import Discrepancy, DiscrepancyType, SceneType, Severity
from module_c.rules.base import Rule, RuleResult


logger = logging.getLogger(__name__)


class _ExternalFundRuleBase(Rule):
    """外部资金对账规则基类。"""

    @property
    def scene(self) -> SceneType:
        return SceneType.EXTERNAL_FUND


class SettlementNetRule(_ExternalFundRuleBase):
    """
    结算净额规则：应结算金额 vs 实际到账净额差异。

    资金场景下，差异金额大或比例高均为 P0；差异小且金额低可降级为 P2。
    避免 1 分钱差异也触发 P0，同时确保大额差异不被忽略。
    """

    @property
    def name(self) -> str:
        return "SettlementNetRule"

    def apply(
        self,
        matched: list[tuple[dict[str, Any], dict[str, Any]]],
        unmatched_a: list[dict[str, Any]],
        unmatched_b: list[dict[str, Any]],
        context: dict[str, Any],
    ) -> RuleResult:
        discrepancies: list[Discrepancy] = []
        tolerance = Decimal(str(context.get("amount_tolerance", "0.01")))

        for rec_a, rec_b in matched:
            # 注意：不能用 `or` 短路，因为 Decimal("0") 是 Falsy，
            # 全额退款等合法 0 金额场景会被错误替换。
            expected = self._get_amount(rec_a, "settlement_amount")
            if expected is None:
                expected = self._get_amount(rec_a, "amount")
            actual = self._get_amount(rec_b, "net_amount")
            if actual is None:
                actual = self._get_amount(rec_b, "amount")

            if expected is None or actual is None:
                continue

            # 币种一致性校验：不同币种直接比较金额无意义
            currency_a = str(rec_a.get("currency", "")).upper()
            currency_b = str(rec_b.get("currency", "")).upper()
            if currency_a and currency_b and currency_a != currency_b:
                discrepancies.append(
                    self._build_discrepancy(
                        context,
                        DiscrepancyType.CURRENCY_MISMATCH,
                        Severity.P0,
                        rec_a,
                        rec_b,
                        description=f"【资金执行层】币种不一致: A={currency_a}, B={currency_b}",
                    )
                )
                continue

            diff = abs(expected - actual)
            if diff <= tolerance:
                continue

            severity = self._severity_by_amount_and_ratio(diff, expected)
            discrepancies.append(
                self._build_discrepancy(
                    context,
                    DiscrepancyType.AMOUNT_MISMATCH,
                    severity,
                    rec_a,
                    rec_b,
                    description=f"【资金执行层】结算净额差异: 应结 {expected}, 实到 {actual}, 差异 {diff}",
                )
            )

        # 防御性处理：渠道应结算但银行未到账
        for rec in unmatched_a:
            discrepancies.append(
                self._build_discrepancy(
                    context,
                    DiscrepancyType.MISSING,
                    Severity.P0,
                    rec,
                    None,
                    description="【资金执行层】渠道应结算但银行未到账",
                )
            )
        # 银行已到账但无对应渠道结算记录
        for rec in unmatched_b:
            discrepancies.append(
                self._build_discrepancy(
                    context,
                    DiscrepancyType.MISSING,
                    Severity.P0,
                    None,
                    rec,
                    description="【资金执行层】银行已到账但无对应渠道结算记录",
                )
            )

        return RuleResult(discrepancies=discrepancies)


class FeeMatchRule(_ExternalFundRuleBase):
    """手续费匹配规则。"""

    @property
    def name(self) -> str:
        return "FeeMatchRule"

    def apply(
        self,
        matched: list[tuple[dict[str, Any], dict[str, Any]]],
        unmatched_a: list[dict[str, Any]],
        unmatched_b: list[dict[str, Any]],
        context: dict[str, Any],
    ) -> RuleResult:
        discrepancies: list[Discrepancy] = []
        tolerance = Decimal(str(context.get("amount_tolerance", "0.01")))

        for rec_a, rec_b in matched:
            fee_a = self._get_amount(rec_a, "fee")
            fee_b = self._get_amount(rec_b, "fee")
            if fee_a is None or fee_b is None:
                continue
            diff = abs(fee_a - fee_b)
            if diff <= tolerance:
                continue

            base = fee_a if fee_a != Decimal("0") else fee_b
            ratio = diff / abs(base) if base != Decimal("0") else Decimal("0")
            severity = self._severity_by_ratio(ratio)

            discrepancies.append(
                self._build_discrepancy(
                    context,
                    DiscrepancyType.FEE_MISMATCH,
                    severity,
                    rec_a,
                    rec_b,
                    description=f"【资金执行层】手续费差异: A={fee_a}, B={fee_b}, 差异 {diff}",
                )
            )
        return RuleResult(discrepancies=discrepancies)


class RateDiscrepancyRule(_ExternalFundRuleBase):
    """
    汇率差异规则：渠道承诺结算汇率 vs 银行实际到账汇率。

    业务层级说明：
    - 本规则属于【资金执行层】，检测的是结算执行偏差。
    - 无 Module A 汇率异常时，视为渠道/银行执行差错，severity=P0；
    - 有 Module A 汇率异常时，说明差异可能由市场波动导致，降级为 P1。

    注意：与 ACCOUNTING 的【会计期间】汇率差异不同。ACCOUNTING 是月初暂估
    汇率 vs 月末结算汇率，属于财务确认层面的正常波动，因此无论有无异常均
    为 P1；而 EXTERNAL_FUND 是实际执行偏差，因此无异常时必须按 P0 处理。

    比较方式使用相对差异率（diff / rate_a），避免 USD/CNY=7.0 和 USD/JPY=150
    被同一绝对容差不公平对待。
    """

    @property
    def name(self) -> str:
        return "RateDiscrepancyRule"

    def apply(
        self,
        matched: list[tuple[dict[str, Any], dict[str, Any]]],
        unmatched_a: list[dict[str, Any]],
        unmatched_b: list[dict[str, Any]],
        context: dict[str, Any],
    ) -> RuleResult:
        discrepancies: list[Discrepancy] = []
        tolerance_rate = Decimal(str(context.get("rate_tolerance", "0.001")))
        module_a_link = context.get("module_a_link")

        for rec_a, rec_b in matched:
            rate_a = self._get_amount(rec_a, "exchange_rate")
            rate_b = self._get_amount(rec_b, "exchange_rate")
            if rate_a is None or rate_b is None:
                continue
            if rate_a == Decimal("0"):
                continue

            diff_rate = abs(rate_a - rate_b) / abs(rate_a)
            if diff_rate <= tolerance_rate:
                continue

            biz_date = str(rec_a.get("biz_date", ""))
            currency = str(rec_a.get("currency", "")).upper()
            anomaly = None
            if module_a_link and biz_date and currency:
                try:
                    # 外部资金场景按日查询汇率异常
                    anomaly = module_a_link.get_rate_anomaly(currency, biz_date)
                except Exception as exc:
                    logger.warning(f"Failed to query Module A anomaly: {exc}")

            # 资金执行层：无异常时视为执行差错（P0），有异常时降级为 P1（市场波动）
            if anomaly:
                severity = Severity.P1
                description = (
                    f"【资金执行层】结算汇率相对差异 {diff_rate:.2%}，"
                    f"期间存在 Module A 汇率异常: {anomaly.get('anomaly_type', 'UNKNOWN')}"
                )
            else:
                severity = Severity.P0
                description = (
                    f"【资金执行层】结算汇率相对差异 {diff_rate:.2%}，无关联汇率异常"
                )

            discrepancies.append(
                self._build_discrepancy(
                    context,
                    DiscrepancyType.RATE_MISMATCH,
                    severity,
                    rec_a,
                    rec_b,
                    description=description,
                    rate_anomaly_linked=1 if anomaly else 0,
                )
            )
        return RuleResult(discrepancies=discrepancies)


