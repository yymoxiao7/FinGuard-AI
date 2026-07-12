"""
统一异常检测框架数据模型。

所有 Detector、Strategy、Orchestrator 共享这些数据结构，
解决模块A/B/C输出格式不一致的问题。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class Severity(str, Enum):
    """异常严重级别。"""

    P0 = "P0"  # 高风险：需要立即处理
    P1 = "P1"  # 中风险：需要跟进
    P2 = "P2"  # 低风险：观察或提示


@dataclass
class AnomalyResult:
    """
    单个检测器返回的异常结果。

    统一格式，所有 Detector 无论算法如何都返回该结构，
    便于 Orchestrator 汇总、去重、分级。
    """

    detector_name: str
    anomaly_type: str
    severity: Severity
    confidence: float = 0.0
    description: str = ""
    suggested_action: str = ""
    score: float | None = None
    affected_records: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: datetime | None = None

    def __post_init__(self) -> None:
        """参数校验。"""
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0.0, 1.0], got {self.confidence}")
        if self.severity not in (Severity.P0, Severity.P1, Severity.P2):
            raise ValueError(f"invalid severity: {self.severity}")


@dataclass
class AlertRule:
    """告警规则。"""

    condition: str
    action: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class DetectorConfig:
    """单个 Detector 的配置。"""

    type: str
    params: dict[str, Any] = field(default_factory=dict)
    enabled: bool = True


@dataclass
class DataAdapterConfig:
    """数据适配器配置。"""

    type: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class StrategyConfig:
    """策略配置。"""

    name: str
    type: str
    business_scene: str
    description: str
    data_adapter: dict[str, Any] = field(default_factory=dict)
    detectors: list[dict[str, Any]] = field(default_factory=list)
    alert_rules: list[dict[str, Any]] = field(default_factory=list)
    enabled: bool = True


@dataclass
class DetectionConfig:
    """解析后的检测配置。"""

    version: str
    strategies: list[StrategyConfig] = field(default_factory=list)
    global_params: dict[str, Any] = field(default_factory=dict)


@dataclass
class OrchestratorResult:
    """
    一次完整检测任务的汇总结果。

    Attributes:
        job_id: 任务唯一标识
        strategy_name: 使用的策略名称
        anomalies: 所有 Detector 发现的异常列表
        summary: 汇总统计信息
        status: 执行状态（success / partial_failure / failed）
    """

    job_id: str
    strategy_name: str
    anomalies: list[AnomalyResult] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)
    status: str = "success"
    alerts: list[AlertRule] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.status not in ("success", "partial_failure", "failed"):
            raise ValueError(f"invalid status: {self.status}")
        if not self.summary:
            self.summary = self._build_summary()

    def _build_summary(self) -> dict[str, Any]:
        """基于 anomalies 构建默认汇总。"""
        by_severity: dict[str, int] = {"P0": 0, "P1": 0, "P2": 0}
        by_type: dict[str, int] = {}
        for a in self.anomalies:
            by_severity[a.severity.value] += 1
            by_type[a.anomaly_type] = by_type.get(a.anomaly_type, 0) + 1
        return {
            "total": len(self.anomalies),
            "by_severity": by_severity,
            "by_type": by_type,
        }


class FrameworkError(Exception):
    """统一异常检测框架基础异常。"""

    pass


class DetectorError(FrameworkError):
    """Detector 执行异常。"""

    pass


class StrategyError(FrameworkError):
    """Strategy 执行异常。"""

    pass
