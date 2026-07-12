"""
Module C INTERNAL（内部信息流）对账规则。

覆盖内部交易流水 vs 内部账户流水的明细对账场景，
检测金额差异、状态不一致、漏单、串户、重复、时间漂移等问题。
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from module_c.models import Discrepancy, DiscrepancyType, SceneType, Severity
from module_c.rules.base import Rule, RuleResult


logger = logging.getLogger(__name__)


class _InternalRuleBase(Rule):
    """内部对账规则基类，提供上下文访问辅助。"""

    @property
    def scene(self) -> SceneType:
        return SceneType.INTERNAL

    def _context(self, context: dict[str, Any], key: str, default: Any = None) -> Any:
        return context.get(key, default)

    def _build_discrepancy(
        self,
        context: dict[str, Any],
        discrepancy_type: DiscrepancyType,
        severity: Severity,
        record_a: dict[str, Any] | None,
        record_b: dict[str, Any] | None,
        hint: str = "",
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
            caliber_hint=hint,
        )


class AmountExactRule(_InternalRuleBase):
    """金额精确匹配规则，容忍度 0.00。"""

    @property
    def name(self) -> str:
        return "AmountExactRule"

    def apply(
        self,
        matched: list[tuple[dict[str, Any], dict[str, Any]]],
        unmatched_a: list[dict[str, Any]],
        unmatched_b: list[dict[str, Any]],
        context: dict[str, Any],
    ) -> RuleResult:
        discrepancies: list[Discrepancy] = []
        for rec_a, rec_b in matched:
            amount_a = rec_a.get("amount")
            amount_b = rec_b.get("amount")
            if amount_a is None or amount_b is None:
                continue
            try:
                diff = abs(Decimal(str(amount_a)) - Decimal(str(amount_b)))
            except Exception:
                continue
            # 内部对账金额必须完全一致
            if diff > Decimal("0"):
                discrepancies.append(
                    self._build_discrepancy(
                        context,
                        DiscrepancyType.AMOUNT_MISMATCH,
                        Severity.P0,
                        rec_a,
                        rec_b,
                        f"金额差异 {diff}",
                    )
                )
        return RuleResult(discrepancies=discrepancies)


class StatusMatchRule(_InternalRuleBase):
    """状态一致性规则。"""

    @property
    def name(self) -> str:
        return "StatusMatchRule"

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
            if status_a and status_b and status_a != status_b:
                discrepancies.append(
                    self._build_discrepancy(
                        context,
                        DiscrepancyType.STATUS_MISMATCH,
                        Severity.P0,
                        rec_a,
                        rec_b,
                        f"状态不一致: {status_a} vs {status_b}",
                    )
                )
        return RuleResult(discrepancies=discrepancies)


class MissingRule(_InternalRuleBase):
    """漏单规则：任意一侧存在未匹配记录即视为漏单。"""

    @property
    def name(self) -> str:
        return "MissingRule"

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
                    Severity.P0,
                    rec,
                    None,
                    "A 侧存在未匹配记录",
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
                    "B 侧存在未匹配记录",
                )
            )
        return RuleResult(discrepancies=discrepancies)


class AccountMismatchRule(_InternalRuleBase):
    """串户规则：相同 order_id 但 account_id 不一致。"""

    @property
    def name(self) -> str:
        return "AccountMismatchRule"

    def apply(
        self,
        matched: list[tuple[dict[str, Any], dict[str, Any]]],
        unmatched_a: list[dict[str, Any]],
        unmatched_b: list[dict[str, Any]],
        context: dict[str, Any],
    ) -> RuleResult:
        discrepancies: list[Discrepancy] = []
        for rec_a, rec_b in matched:
            acc_a = str(rec_a.get("account_id", "")).strip()
            acc_b = str(rec_b.get("account_id", "")).strip()
            if acc_a and acc_b and acc_a != acc_b:
                discrepancies.append(
                    self._build_discrepancy(
                        context,
                        DiscrepancyType.ACCOUNT_MISMATCH,
                        Severity.P0,
                        rec_a,
                        rec_b,
                        f"串户: {acc_a} vs {acc_b}",
                    )
                )
        return RuleResult(discrepancies=discrepancies)


class DuplicateRule(_InternalRuleBase):
    """重复规则：同一 fingerprint 在单侧出现多次。"""

    @property
    def name(self) -> str:
        return "DuplicateRule"

    def apply(
        self,
        matched: list[tuple[dict[str, Any], dict[str, Any]]],
        unmatched_a: list[dict[str, Any]],
        unmatched_b: list[dict[str, Any]],
        context: dict[str, Any],
    ) -> RuleResult:
        discrepancies: list[Discrepancy] = []
        all_a = [rec_a for rec_a, _ in matched] + unmatched_a
        all_b = [rec_b for _, rec_b in matched] + unmatched_b

        for side, records in [("A", all_a), ("B", all_b)]:
            seen: dict[str, int] = {}
            for rec in records:
                fp = rec.get("__fingerprint", "")
                if not fp:
                    continue
                seen[fp] = seen.get(fp, 0) + 1

            for rec in records:
                fp = rec.get("__fingerprint", "")
                if seen.get(fp, 0) > 1:
                    if side == "A":
                        discrepancies.append(
                            self._build_discrepancy(
                                context,
                                DiscrepancyType.DUPLICATE,
                                Severity.P0,
                                rec,
                                None,
                                f"A 侧 fingerprint 重复: {fp}",
                            )
                        )
                    else:
                        discrepancies.append(
                            self._build_discrepancy(
                                context,
                                DiscrepancyType.DUPLICATE,
                                Severity.P0,
                                None,
                                rec,
                                f"B 侧 fingerprint 重复: {fp}",
                            )
                        )
        return RuleResult(discrepancies=discrepancies)


class TimeDriftRule(_InternalRuleBase):
    """时间漂移规则：匹配记录时间差 > 5 秒。"""

    @property
    def name(self) -> str:
        return "TimeDriftRule"

    def apply(
        self,
        matched: list[tuple[dict[str, Any], dict[str, Any]]],
        unmatched_a: list[dict[str, Any]],
        unmatched_b: list[dict[str, Any]],
        context: dict[str, Any],
    ) -> RuleResult:
        discrepancies: list[Discrepancy] = []
        tolerance_sec = context.get("time_tolerance_seconds", 5.0)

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
                        Severity.P1,
                        rec_a,
                        rec_b,
                        f"时间漂移 {diff_sec:.2f}s",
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


