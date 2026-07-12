"""
Module C EXTERNAL_TRADE（外部交易）对账规则。

覆盖内部交易流水 vs 渠道回调/日账单的明细对账场景，
检测金额口径差异、状态交叉、漏单、重复回调、时间对齐等问题。
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from module_c.adapter import CaliberAdapter
from module_c.models import Discrepancy, DiscrepancyType, SceneType, Severity
from module_c.rules.base import Rule, RuleResult


logger = logging.getLogger(__name__)


class _ExternalTradeRuleBase(Rule):
    """外部交易对账规则基类。"""

    @property
    def scene(self) -> SceneType:
        return SceneType.EXTERNAL_TRADE

    def _build_discrepancy(
        self,
        context: dict[str, Any],
        discrepancy_type: DiscrepancyType,
        severity: Severity,
        record_a: dict[str, Any] | None,
        record_b: dict[str, Any] | None,
        hint: str = "",
        caliber_adjusted: int = 0,
    ) -> Discrepancy:
        return Discrepancy(
            job_id=context.get("job_id", ""),
            scene_type=self.scene,
            discrepancy_type=discrepancy_type,
            severity=severity,
            record_a=record_a,
            record_b=record_b,
            rule_triggered=self.name,
            ai_summary="",
            ai_root_cause="",
            caliber_adjusted=caliber_adjusted,
            caliber_hint=hint,
        )


class AmountCaliberRule(_ExternalTradeRuleBase):
    """金额口径适配规则：先尝试口径推断，若匹配则降级为 P2。"""

    @property
    def name(self) -> str:
        return "AmountCaliberRule"

    def apply(
        self,
        matched: list[tuple[dict[str, Any], dict[str, Any]]],
        unmatched_a: list[dict[str, Any]],
        unmatched_b: list[dict[str, Any]],
        context: dict[str, Any],
    ) -> RuleResult:
        discrepancies: list[Discrepancy] = []
        adapter: CaliberAdapter = context.get("adapter", CaliberAdapter())
        tolerance = Decimal(str(context.get("amount_tolerance", "0.01")))

        for rec_a, rec_b in matched:
            amount_a = rec_a.get("amount")
            amount_b = rec_b.get("amount")
            if amount_a is None or amount_b is None:
                continue
            try:
                amount_a = Decimal(str(amount_a))
                amount_b = Decimal(str(amount_b))
            except Exception:
                continue

            diff = abs(amount_a - amount_b)
            if diff <= tolerance:
                continue

            # 尝试口径适配
            inferred = adapter.infer(amount_a, amount_b, tolerance)
            if inferred:
                adj_name, adjusted = inferred
                discrepancies.append(
                    self._build_discrepancy(
                        context,
                        DiscrepancyType.CALIBER_MISMATCH,
                        Severity.P2,
                        rec_a,
                        rec_b,
                        f"疑似{adj_name}口径差异（{amount_b} → {adjusted}），请人工确认",
                        caliber_adjusted=1,
                    )
                )
            else:
                discrepancies.append(
                    self._build_discrepancy(
                        context,
                        DiscrepancyType.AMOUNT_MISMATCH,
                        Severity.P1,
                        rec_a,
                        rec_b,
                        f"金额差异 {diff}，未识别口径",
                    )
                )
        return RuleResult(discrepancies=discrepancies)


class StatusCrossRule(_ExternalTradeRuleBase):
    """状态交叉验证规则：渠道成功但内部失败等异常组合。"""

    @property
    def name(self) -> str:
        return "StatusCrossRule"

    def apply(
        self,
        matched: list[tuple[dict[str, Any], dict[str, Any]]],
        unmatched_a: list[dict[str, Any]],
        unmatched_b: list[dict[str, Any]],
        context: dict[str, Any],
    ) -> RuleResult:
        discrepancies: list[Discrepancy] = []
        for rec_a, rec_b in matched:
            status_a = str(rec_a.get("status", "")).strip().upper()
            status_b = str(rec_b.get("status", "")).strip().upper()
            if not status_a or not status_b or status_a == status_b:
                continue
            # 渠道成功但内部失败属于高风险交叉
            high_risk_pairs = {("SUCCESS", "FAILED"), ("SUCCESS", "CANCELLED"), ("PAID", "FAILED")}
            if (status_b, status_a) in high_risk_pairs:
                discrepancies.append(
                    self._build_discrepancy(
                        context,
                        DiscrepancyType.STATUS_MISMATCH,
                        Severity.P0,
                        rec_a,
                        rec_b,
                        f"高风险状态交叉: A={status_a}, B={status_b}",
                    )
                )
            else:
                discrepancies.append(
                    self._build_discrepancy(
                        context,
                        DiscrepancyType.STATUS_MISMATCH,
                        Severity.P1,
                        rec_a,
                        rec_b,
                        f"状态交叉: A={status_a}, B={status_b}",
                    )
                )
        return RuleResult(discrepancies=discrepancies)


class MissingWithToleranceRule(_ExternalTradeRuleBase):
    """漏单规则（带容忍标记）：外部场景漏单先标记为 P1 待回溯。"""

    @property
    def name(self) -> str:
        return "MissingWithToleranceRule"

    def apply(
        self,
        matched: list[tuple[dict[str, Any], dict[str, Any]]],
        unmatched_a: list[dict[str, Any]],
        unmatched_b: list[dict[str, Any]],
        context: dict[str, Any],
    ) -> RuleResult:
        discrepancies: list[Discrepancy] = []
        for rec in unmatched_a:
            discrepancies.append(
                self._build_discrepancy(
                    context,
                    DiscrepancyType.MISSING,
                    Severity.P1,
                    rec,
                    None,
                    "A 侧存在未匹配记录，可能为渠道漏单或延迟回调，待回溯",
                )
            )
        for rec in unmatched_b:
            discrepancies.append(
                self._build_discrepancy(
                    context,
                    DiscrepancyType.MISSING,
                    Severity.P1,
                    None,
                    rec,
                    "B 侧存在未匹配记录，可能为内部漏登记，待回溯",
                )
            )
        return RuleResult(discrepancies=discrepancies)


class DuplicateCallbackRule(_ExternalTradeRuleBase):
    """重复回调规则：渠道侧同一订单多次回调。"""

    @property
    def name(self) -> str:
        return "DuplicateCallbackRule"

    def apply(
        self,
        matched: list[tuple[dict[str, Any], dict[str, Any]]],
        unmatched_a: list[dict[str, Any]],
        unmatched_b: list[dict[str, Any]],
        context: dict[str, Any],
    ) -> RuleResult:
        discrepancies: list[Discrepancy] = []
        all_b = [rec_b for _, rec_b in matched] + unmatched_b
        seen: dict[str, int] = {}
        for rec in all_b:
            fp = rec.get("__fingerprint", "")
            if not fp:
                continue
            seen[fp] = seen.get(fp, 0) + 1

        for rec in all_b:
            fp = rec.get("__fingerprint", "")
            if seen.get(fp, 0) > 1:
                discrepancies.append(
                    self._build_discrepancy(
                        context,
                        DiscrepancyType.DUPLICATE,
                        Severity.P1,
                        None,
                        rec,
                        f"B 侧（渠道）fingerprint 重复回调: {fp}",
                    )
                )
        return RuleResult(discrepancies=discrepancies)


class TimeAlignmentRule(_ExternalTradeRuleBase):
    """时间对齐规则：匹配记录时间差 > 24h。"""

    @property
    def name(self) -> str:
        return "TimeAlignmentRule"

    def apply(
        self,
        matched: list[tuple[dict[str, Any], dict[str, Any]]],
        unmatched_a: list[dict[str, Any]],
        unmatched_b: list[dict[str, Any]],
        context: dict[str, Any],
    ) -> RuleResult:
        discrepancies: list[Discrepancy] = []
        tolerance_hours = context.get("time_tolerance_hours", 24.0)
        tolerance_sec = tolerance_hours * 3600

        for rec_a, rec_b in matched:
            time_a = self._parse_time(rec_a.get("timestamp") or rec_a.get("time"))
            time_b = self._parse_time(rec_b.get("timestamp") or rec_b.get("time"))
            if time_a is None or time_b is None:
                continue
            diff_sec = abs((time_a - time_b).total_seconds())
            if diff_sec > tolerance_sec:
                discrepancies.append(
                    self._build_discrepancy(
                        context,
                        DiscrepancyType.TIME_MISMATCH,
                        Severity.P2,
                        rec_a,
                        rec_b,
                        f"时间差异 {diff_sec/3600:.2f}h，超过 {tolerance_hours}h 容忍",
                    )
                )
        return RuleResult(discrepancies=discrepancies)

    @staticmethod
    def _parse_time(value: Any) -> datetime | None:
        if value is None:
            return None
        if isinstance(value, datetime):
            return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)
        if isinstance(value, str):
            try:
                dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
                return dt.astimezone(timezone.utc)
            except ValueError:
                pass
        return None


