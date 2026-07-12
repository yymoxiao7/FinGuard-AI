"""
Module C 口径适配层。

当对账双方金额对不上时，尝试用常见财务口径调整进行轻量推断，
例如含税价转不含税、手续费加回/扣除、苹果 30% 抽成等。

重要设计约束：
1. 本层只做**推断和提示**，不会自动平账；
2. 配置文件中只存储调整系数，不存储操作符。
   操作符由代码硬编码，防止 ``tax_exclusive`` 被误配成除法等静默数值错误。
3. 如果匹配成功，差异会降级为 P2 并标记 caliber_adjusted=1。
"""

from __future__ import annotations

import logging
from decimal import Decimal, InvalidOperation
from typing import Any, Tuple

from module_c.config import get_caliber_adjustments


logger = logging.getLogger(__name__)


def _to_decimal(value: Any, default: Decimal | None = None) -> Decimal | None:
    """将任意值安全转换为 Decimal。"""
    if isinstance(value, Decimal):
        return value
    if value is None:
        return default
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return default


class CaliberAdapter:
    """轻量口径推断器。"""

    # 操作符 + 默认系数。操作符是业务语义的一部分，硬编码防止配置误配。
    DEFAULT_ADJUSTMENTS: dict[str, Tuple[str, str]] = {
        "fee_added": ("*", "0.98"),      # 加回 2% 手续费
        "fee_deducted": ("/", "0.98"),   # 扣了 2% 手续费后金额 → 原金额
        "tax_inclusive": ("/", "1.1"),   # 含税价 → 不含税
        "tax_exclusive": ("*", "1.1"),   # 不含税 → 含税
        "apple_30pct": ("/", "0.7"),     # 苹果 30% 抽成后金额 → 原金额
    }

    # 推断时优先尝试的顺序：手续费最常见，其次是税率，最后是渠道特殊抽成
    INFER_ORDER: tuple[str, ...] = (
        "fee_added",
        "fee_deducted",
        "tax_inclusive",
        "tax_exclusive",
        "apple_30pct",
    )

    def __init__(self, adjustments: dict[str, str] | None = None) -> None:
        """
        Args:
            adjustments: 配置中的口径调整系数，key=名称，value=系数字符串。
                         操作符固定取自 DEFAULT_ADJUSTMENTS，配置只覆盖系数。
        """
        cfg_adjustments = adjustments or get_caliber_adjustments()
        self.adjustments: dict[str, Tuple[str, Decimal]] = {}

        # 1. 用默认配置初始化（保证操作符正确）
        for name, (op, factor) in self.DEFAULT_ADJUSTMENTS.items():
            self.adjustments[name] = (op, Decimal(factor))

        # 2. 用配置文件中的系数覆盖，但**保持操作符不变**
        for name, factor_str in cfg_adjustments.items():
            if name not in self.adjustments:
                logger.warning(
                    f"Unknown caliber adjustment '{name}' in config, ignoring. "
                    f"Known: {list(self.DEFAULT_ADJUSTMENTS.keys())}"
                )
                continue
            op, _ = self.adjustments[name]
            try:
                self.adjustments[name] = (op, Decimal(str(factor_str)))
            except (InvalidOperation, ValueError) as exc:
                logger.warning(f"Invalid caliber factor for '{name}': {factor_str}, {exc}")

    def adjust(self, amount: Decimal, name: str) -> Decimal | None:
        """
        对金额应用指定口径调整。

        Args:
            amount: 原始金额
            name: 调整类型名称

        Returns:
            调整后的金额；如果调整类型未知则返回 None。
        """
        if name not in self.adjustments:
            return None
        op, factor = self.adjustments[name]
        if op == "/":
            return (amount / factor).quantize(Decimal("0.0001"))
        return (amount * factor).quantize(Decimal("0.0001"))

    def infer(
        self,
        internal_amount: Decimal,
        channel_amount: Decimal,
        tolerance: Decimal = Decimal("0.01"),
    ) -> Tuple[str, Decimal] | None:
        """
        尝试推断 channel_amount 经过哪种口径调整后能与 internal_amount 匹配。

        Args:
            internal_amount: 内部金额（视为基准）
            channel_amount: 渠道/对方金额
            tolerance: 匹配容忍度，默认 0.01

        Returns:
            (调整类型, 调整后的金额) 或 None。
        """
        for name in self.INFER_ORDER:
            if name not in self.adjustments:
                continue
            adjusted = self.adjust(channel_amount, name)
            if adjusted is None:
                continue
            if abs(adjusted - internal_amount) <= tolerance:
                logger.info(
                    f"Caliber inferred: {name} ({channel_amount} -> {adjusted}), "
                    f"internal={internal_amount}"
                )
                return name, adjusted
        return None

    def infer_record_pair(
        self,
        record_a: dict[str, Any],
        record_b: dict[str, Any],
        amount_key: str = "amount",
        tolerance: Decimal = Decimal("0.01"),
    ) -> Tuple[str, Decimal] | None:
        """
        直接对两条记录的金额字段做口径推断。

        会先检查币种一致性，币种不同则直接返回 None（汇率差异由专门规则处理）。
        """
        amount_a = _to_decimal(record_a.get(amount_key))
        amount_b = _to_decimal(record_b.get(amount_key))
        if amount_a is None or amount_b is None:
            return None

        # 币种一致性校验：不同币种直接比较无意义
        currency_a = str(record_a.get("currency", "")).upper()
        currency_b = str(record_b.get("currency", "")).upper()
        if currency_a and currency_b and currency_a != currency_b:
            logger.debug(
                f"Currency mismatch ({currency_a} vs {currency_b}), skip caliber infer"
            )
            return None

        return self.infer(amount_a, amount_b, tolerance)


