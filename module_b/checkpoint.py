"""
Module B 校验点数据模型。

定义 ETL 每个加工步骤后的校验结果结构，
用于记录行数/金额守恒、异常信息和 TopN 样本。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class Checkpoint:
    """单个 ETL 步骤的校验点。"""

    step_name: str
    input_rows: int
    output_rows: int
    dropped_rows: int
    input_amount: float
    output_amount: float
    dropped_amount: float
    rules_applied: list[str] = field(default_factory=list)
    anomalies: list[str] = field(default_factory=list)
    sample_cases: list[dict[str, Any]] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.now)
    status: str = "PASS"  # PASS / WARN / FAIL / SKIPPED
