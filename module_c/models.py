"""
Module C 数据模型定义。

使用 dataclass 定义对账任务、结果、差异以及财务暂应收/实收/汇兑损益等实体，
并定义枚举类型统一差异类型、严重级别、场景类型。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Any


class SceneType(str, Enum):
    """对账场景类型。"""

    INTERNAL = "INTERNAL"
    EXTERNAL_TRADE = "EXTERNAL_TRADE"
    EXTERNAL_FUND = "EXTERNAL_FUND"
    ACCOUNTING = "ACCOUNTING"


class DiscrepancyType(str, Enum):
    """差异类型枚举。"""

    AMOUNT_MISMATCH = "AMOUNT_MISMATCH"           # 金额不匹配
    STATUS_MISMATCH = "STATUS_MISMATCH"           # 状态不匹配
    MISSING = "MISSING"                           # 漏单/缺失
    DUPLICATE = "DUPLICATE"                       # 重复
    ACCOUNT_MISMATCH = "ACCOUNT_MISMATCH"         # 串户
    TIME_MISMATCH = "TIME_MISMATCH"               # 时间不匹配
    CALIBER_MISMATCH = "CALIBER_MISMATCH"         # 口径差异
    FEE_MISMATCH = "FEE_MISMATCH"                 # 手续费差异
    RATE_MISMATCH = "RATE_MISMATCH"               # 汇率差异
    CURRENCY_MISMATCH = "CURRENCY_MISMATCH"       # 币种不一致
    FX_GAIN_LOSS = "FX_GAIN_LOSS"                 # 汇兑损益


class Severity(str, Enum):
    """差异严重级别。"""

    P0 = "P0"  # 高风险：需要立即处理
    P1 = "P1"  # 中风险：需要跟进
    P2 = "P2"  # 低风险：观察或提示


@dataclass
class ReconciliationJob:
    """对账任务实体。"""

    job_id: str
    scene_type: SceneType
    source_a: str
    source_b: str
    biz_date: str
    status: str = "pending"
    match_rate: Decimal | None = None
    discrepancy_count: int = 0
    error_message: str = ""
    created_at: datetime = field(default_factory=datetime.utcnow)
    completed_at: datetime | None = None


@dataclass
class ReconciliationResult:
    """对账结果实体（单边记录对齐状态）。"""

    result_id: int | None = None
    job_id: str = ""
    side: str = ""  # 'A' 或 'B'
    record_id: str = ""
    match_status: str = "unmatched"  # matched / unmatched / fuzzy_matched
    fingerprint: str = ""
    matched_pair_id: int | None = None
    match_score: Decimal | None = None


@dataclass
class Discrepancy:
    """差异明细实体。"""

    discrepancy_id: int | None = None
    job_id: str = ""
    scene_type: SceneType = SceneType.INTERNAL
    discrepancy_type: DiscrepancyType = DiscrepancyType.AMOUNT_MISMATCH
    severity: Severity = Severity.P1
    record_a: dict[str, Any] | None = None
    record_b: dict[str, Any] | None = None
    rule_triggered: str = ""
    ai_summary: str = ""
    ai_root_cause: str = ""
    rate_anomaly_linked: int = 0
    caliber_adjusted: int = 0
    caliber_hint: str = ""       # 仅用于口径适配场景的提示
    description: str = ""        # 通用差异描述（汇率差异、手续费差异等）
    created_at: datetime = field(default_factory=datetime.utcnow)


@dataclass
class AccruedRevenue:
    """暂应收（月初估）实体。"""

    id: int | None = None
    period: str = ""           # 如 2026-07
    channel: str = ""          # 渠道
    currency: str = ""         # 币种
    amount_original: Decimal = Decimal("0")
    amount_base: Decimal = Decimal("0")      # 本位币金额
    exchange_rate: Decimal = Decimal("0")    # 记账汇率
    biz_date: str = ""
    created_at: datetime = field(default_factory=datetime.utcnow)


@dataclass
class ActualRevenue:
    """实收（到账）实体。"""

    id: int | None = None
    period: str = ""
    channel: str = ""
    currency: str = ""
    amount_received: Decimal = Decimal("0")          # 实际到账本位币金额
    exchange_rate_settlement: Decimal = Decimal("0") # 结算汇率
    bank_fee: Decimal = Decimal("0")                 # 银行手续费
    arrival_date: str = ""
    created_at: datetime = field(default_factory=datetime.utcnow)


@dataclass
class FxGainLoss:
    """汇兑损益实体。"""

    id: int | None = None
    period: str = ""
    channel: str = ""
    currency: str = ""
    accrued_amount: Decimal = Decimal("0")
    actual_amount: Decimal = Decimal("0")
    fx_difference: Decimal = Decimal("0")
    bank_fee: Decimal = Decimal("0")
    realized_gain_loss: Decimal = Decimal("0")
    status: str = "pending"  # pending / confirmed / adjusted
    created_at: datetime = field(default_factory=datetime.utcnow)


