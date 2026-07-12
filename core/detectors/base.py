"""
统一异常检测框架：Detector 抽象基类。

功能层（Detector）只实现算法逻辑，不关心业务场景。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd

from core.models import AnomalyResult, Severity


class BaseDetector(ABC):
    """
    所有异常检测器的抽象基类。

    子类必须实现：
        - name: 检测器名称
        - detect(data, context): 对输入 DataFrame 执行检测，返回 AnomalyResult 列表
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """检测器唯一名称。"""
        raise NotImplementedError

    @abstractmethod
    def detect(
        self,
        data: pd.DataFrame,
        context: dict[str, Any] | None = None,
    ) -> list[AnomalyResult]:
        """
        执行异常检测。

        Args:
            data: 输入数据，必须是 pandas DataFrame。列名由 Strategy 决定。
            context: 可选上下文，例如配置参数、历史基线、额外元数据等。

        Returns:
            AnomalyResult 列表。无异常时返回空列表。
        """
        raise NotImplementedError

    def _get_context_value(
        self,
        context: dict[str, Any] | None,
        key: str,
        default: Any,
    ) -> Any:
        """安全读取上下文中的配置值。"""
        if context is None:
            return default
        return context.get(key, default)

    def _safe_get_series(
        self,
        data: pd.DataFrame,
        col: str,
        numeric: bool = True,
    ) -> pd.Series:
        """
        安全获取 DataFrame 中的列。

        Args:
            data: 输入数据
            col: 列名
            numeric: 是否转换为数值类型

        Raises:
            ValueError: 列不存在时
        """
        if col not in data.columns:
            raise ValueError(f"Column '{col}' not found in data, columns={list(data.columns)}")
        series = data[col].copy()
        if numeric:
            series = pd.to_numeric(series, errors="coerce")
        return series

    @staticmethod
    def _prepare_time(data: pd.DataFrame, time_col: str) -> pd.DataFrame:
        """将时间列统一转换为 UTC datetime。"""
        df = data.copy()
        if time_col in df.columns:
            df[time_col] = pd.to_datetime(df[time_col], utc=True, errors="coerce")
        return df

    @staticmethod
    def _cap_severity(severity: Severity, cap: Severity) -> Severity:
        """限制 severity 不超过 cap（cap 更严重或相等时返回 cap）。"""
        order = {"P2": 0, "P1": 1, "P0": 2}
        return cap if order[severity.value] > order[cap.value] else severity
