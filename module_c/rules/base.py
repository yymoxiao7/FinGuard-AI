"""
Module C 对账规则抽象基类。

所有场景规则继承自 Rule 类，统一通过 apply() 方法返回 RuleResult，
避免 engine 因返回类型不同而出现 isinstance 分支。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from module_c.models import Discrepancy, DiscrepancyType, FxGainLoss, Severity


@dataclass
class RuleResult:
    """
    规则执行结果。

    所有规则统一返回该类型，engine 的循环无需 isinstance 分支：
        discrepancies: 检出的差异列表
        fx_records: 汇兑损益记录（仅 ACCOUNTING 场景使用）
        extra: 扩展字段，供未来新模块使用
    """

    discrepancies: list[Discrepancy] = field(default_factory=list)
    fx_records: list[FxGainLoss] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


class Rule(ABC):
    """对账规则抽象基类。"""

    @property
    @abstractmethod
    def name(self) -> str:
        """规则名称。"""
        raise NotImplementedError

    @property
    @abstractmethod
    def scene(self) -> SceneType:
        """规则所属场景类型，子类必须实现。"""
        raise NotImplementedError

    @abstractmethod
    def apply(
        self,
        matched: list[tuple[dict[str, Any], dict[str, Any]]],
        unmatched_a: list[dict[str, Any]],
        unmatched_b: list[dict[str, Any]],
        context: dict[str, Any],
    ) -> RuleResult:
        """
        执行规则检测。

        Args:
            matched: 已精确匹配的记录对
            unmatched_a: A 侧未匹配记录
            unmatched_b: B 侧未匹配记录
            context: 上下文，通常包含 job_id / scene_type / adapter / config 等

        Returns:
            统一的 RuleResult 对象
        """
        raise NotImplementedError

    def _build_discrepancy(
        self,
        context: dict[str, Any],
        discrepancy_type: DiscrepancyType,
        severity: Severity,
        record_a: dict[str, Any] | None,
        record_b: dict[str, Any] | None,
        description: str = "",
        rate_anomaly_linked: int = 0,
        caliber_adjusted: int = 0,
        caliber_hint: str = "",
    ) -> Discrepancy:
        """统一构建差异对象，子类按需覆盖。"""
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
            rate_anomaly_linked=rate_anomaly_linked,
            caliber_adjusted=caliber_adjusted,
            caliber_hint=caliber_hint,
            description=description,
        )

    @staticmethod
    def _get_amount(record: dict[str, Any], key: str) -> Decimal | None:
        """通用金额字段安全解析，供子规则复用。"""
        value = record.get(key)
        if value is None:
            return None
        try:
            return Decimal(str(value))
        except Exception:
            return None

    @staticmethod
    def _cap_severity(severity: Severity, cap: Severity) -> Severity:
        """
        限制 severity 不超过 cap。

        cap 比 severity 更严重时，返回 cap；否则保持 severity。
        """
        order = {"P2": 0, "P1": 1, "P0": 2}
        return cap if order[severity.value] > order[cap.value] else severity

    @staticmethod
    def _severity_by_ratio(diff_rate: Decimal) -> Severity:
        """按相对差异率分级：>5% P0，1-5% P1，<1% P2。"""
        if diff_rate > Decimal("0.05"):
            return Severity.P0
        if diff_rate > Decimal("0.01"):
            return Severity.P1
        return Severity.P2

    @staticmethod
    def _severity_by_amount_and_ratio(
        diff: Decimal,
        base: Decimal,
        p0_abs: Decimal = Decimal("10000"),
        p1_abs: Decimal = Decimal("1000"),
        p0_ratio: Decimal = Decimal("0.05"),
        p1_ratio: Decimal = Decimal("0.01"),
    ) -> Severity:
        """
        综合绝对金额和相对比例分级。

        资金场景使用：差异金额大或比例高均为 P0；
        差异小且比例低可降级为 P2。
        """
        if base == Decimal("0"):
            return Severity.P0 if diff >= p1_abs else Severity.P1
        ratio = diff / abs(base)
        if ratio > p0_ratio or diff >= p0_abs:
            return Severity.P0
        if ratio > p1_ratio or diff >= p1_abs:
            return Severity.P1
        return Severity.P2
