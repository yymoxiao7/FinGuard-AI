"""
配置加载工具，统一读取项目根目录下的 config.yaml。
"""

from pathlib import Path
from typing import Any

import yaml


def load_config(config_path: str | Path | None = "config.yaml") -> dict[str, Any]:
    """
    读取 YAML 配置文件。

    Args:
        config_path: 配置文件路径，默认为项目根目录的 config.yaml。

    Returns:
        解析后的配置字典。

    Raises:
        FileNotFoundError: 配置文件不存在时抛出友好异常。
        yaml.YAMLError: YAML 格式解析失败时抛出。
    """
    if config_path is None:
        config_path = "config.yaml"
    path = Path(config_path)
    if not path.is_absolute():
        # 以项目根目录（本文件所在位置向上两级）为基准
        project_root = Path(__file__).resolve().parent.parent
        path = project_root / path

    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        config: dict[str, Any] = yaml.safe_load(f)

    return config
