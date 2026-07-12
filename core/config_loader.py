"""
统一异常检测框架配置加载器。

支持读取独立的 detection_config.yaml，也支持与主 config.yaml 合并。
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any

import yaml


logger = logging.getLogger(__name__)


DEFAULT_DETECTION_CONFIG_PATHS = [
    "detection_config.yaml",
    "config/detection_config.yaml",
    "conf/detection_config.yaml",
]


def load_detection_config(path: str | Path | None = None) -> dict[str, Any]:
    """
    加载检测策略配置。

    Args:
        path: 显式指定的配置文件路径。为 None 时按默认路径查找。

    Returns:
        配置字典，至少包含 strategies 键。

    Raises:
        FileNotFoundError: 找不到任何配置文件时。
        yaml.YAMLError: YAML 解析失败时。
    """
    if path is not None:
        config_path = Path(path)
        if not config_path.exists():
            raise FileNotFoundError(f"Detection config not found: {config_path}")
        return _load_yaml(config_path)

    # 自动查找默认路径
    for candidate in DEFAULT_DETECTION_CONFIG_PATHS:
        candidate_path = Path(candidate)
        if candidate_path.exists():
            logger.info(f"Loaded detection config from {candidate_path}")
            return _load_yaml(candidate_path)

    raise FileNotFoundError(
        f"No detection config found in {DEFAULT_DETECTION_CONFIG_PATHS}"
    )


def load_merged_config(
    detection_config_path: str | Path | None = None,
    project_config_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    合并 detection_config.yaml 和项目主 config.yaml。

    合并规则：
    - detection_config 作为主体
    - 主 config.yaml 中的 anomaly_detection_framework、siliconflow、module_x 等作为补充
    - 若 key 冲突，以 detection_config 为准

    Args:
        detection_config_path: 检测策略配置文件路径
        project_config_path: 项目主配置文件路径，为 None 时自动查找 config.yaml

    Returns:
        合并后的配置字典
    """
    detection_cfg = load_detection_config(detection_config_path)
    merged = copy.deepcopy(detection_cfg)

    if project_config_path is None:
        project_config_path = _find_project_config()

    if project_config_path and Path(project_config_path).exists():
        project_cfg = _load_yaml(Path(project_config_path))
        # 将项目级配置放到 project 命名空间下，避免覆盖 detection 配置
        merged["project_config"] = project_cfg
        # 合并 anomaly_detection_framework 段
        if "anomaly_detection_framework" in project_cfg:
            _merge_dict(
                merged.setdefault("anomaly_detection_framework", {}),
                project_cfg["anomaly_detection_framework"],
            )

    return merged


def _load_yaml(path: Path) -> dict[str, Any]:
    """读取 YAML 文件。"""
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping, got {type(data).__name__}")
    return data


def _find_project_config() -> Path | None:
    """在项目根目录查找 config.yaml。"""
    candidates = ["config.yaml", "conf/config.yaml", "project_config.yaml"]
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return path
    return None


def _merge_dict(base: dict[str, Any], override: dict[str, Any]) -> None:
    """递归合并字典，override 优先级更高。"""
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _merge_dict(base[key], value)
        else:
            base[key] = value


def get_strategy_config(config: dict[str, Any], strategy_name: str) -> dict[str, Any] | None:
    """从配置中查找指定策略。"""
    strategies = config.get("strategies", [])
    for strategy in strategies:
        if strategy.get("name") == strategy_name:
            return strategy
    return None


def list_strategies(config: dict[str, Any]) -> list[str]:
    """列出所有配置的策略名称。"""
    return [s.get("name", "") for s in config.get("strategies", []) if s.get("name")]
