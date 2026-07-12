"""
统一异常检测框架：Strategy 抽象基类（配置化版本）。

业务层（Strategy）定义"什么场景用什么 Detector 组合"，
负责数据预准备、执行 Detector、结果聚合。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from core.models import OrchestratorResult


class DetectionStrategy(ABC):
    """
    检测策略抽象基类。

    子类必须实现：
        - name: 策略名称
        - run(raw_data, context): 执行完整检测流程并返回 OrchestratorResult
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """策略唯一名称。"""
        raise NotImplementedError

    @abstractmethod
    def run(
        self,
        raw_data: Any,
        context: dict[str, Any] | None = None,
    ) -> OrchestratorResult:
        """
        执行完整检测流程。

        Args:
            raw_data: 原始输入数据
            context: 可选上下文，包含 strategy_config、baseline、job_id 等

        Returns:
            OrchestratorResult
        """
        raise NotImplementedError

    def _get_strategy_config(self, context: dict[str, Any] | None) -> dict[str, Any]:
        """从上下文中获取本策略的配置。"""
        if context is None:
            return {}
        return context.get("strategy_config", {})

    def _get_global_config(self, context: dict[str, Any] | None) -> dict[str, Any]:
        """从上下文中获取全局配置。"""
        if context is None:
            return {}
        return context.get("global_config", {})

    def _get_config_value(
        self,
        config: dict[str, Any] | None,
        key: str,
        default: Any,
    ) -> Any:
        """安全读取配置值。"""
        if config is None:
            return default
        return config.get(key, default)
