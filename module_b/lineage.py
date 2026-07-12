"""
Module B 血缘数据模型。

定义两种血缘：
- FieldLineage：字段级别的来源和变换
- AggregationLineage：聚合结果级别的原始行溯源
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class FieldLineage:
    """字段血缘：记录每个字段从哪来、经过什么变换。"""

    target_table: str
    target_field: str
    source_table: str
    source_field: str
    transformation: str  # FILTER, MAP, SUM, COUNT, GROUPBY, PASSTHROUGH
    filter_condition: Optional[str] = None
    group_by: Optional[list[str]] = field(default=None)


@dataclass
class AggregationLineage:
    """聚合血缘：记录每个汇总结果来自哪些原始行。"""

    result_key: str
    source_table: str
    source_filter: str
    aggregation_rule: str
    source_row_indices: list[int] = field(default_factory=list)
    aggregated_amount: float = 0.0
    aggregated_count: int = 0
