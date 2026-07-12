"""
Module C 配置加载器。

从项目根目录的 config.yaml 读取 module_c 配置段，
提供单例访问接口，供 storage、engine、ai_diagnoser 等模块使用。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# 让本文件独立可运行
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.config_loader import load_config


_config_cache: dict[str, Any] | None = None


def get_config() -> dict[str, Any]:
    """
    返回 Module C 配置字典（单例）。

    首次调用时从项目 config.yaml 加载并缓存。
    如果 module_c 段缺失，返回空字典，由调用方处理默认值。
    """
    global _config_cache
    if _config_cache is None:
        full_config = load_config()
        _config_cache = full_config.get("module_c", {})
    return _config_cache


def get_module_a_db_path() -> Path:
    """返回 Module A SQLite 数据库路径（用于汇率异常联动）。"""
    cfg = get_config()
    path_str = cfg.get("module_a_db_path", "data/module_a/exchange_rates.db")
    return _PROJECT_ROOT / path_str


def get_db_path() -> Path:
    """返回 Module C SQLite 数据库路径。"""
    cfg = get_config()
    path_str = cfg.get("db_path", "data/module_c/reconciliation.db")
    return _PROJECT_ROOT / path_str


def get_ai_config() -> dict[str, Any]:
    """返回 AI 归因相关配置。"""
    cfg = get_config()
    ai_cfg = cfg.get("ai", {})
    # 如果 api_key 为空，回退到顶层 siliconflow.api_key
    if not ai_cfg.get("api_key"):
        full_config = load_config()
        ai_cfg["api_key"] = full_config.get("siliconflow", {}).get("api_key", "")
        ai_cfg.setdefault("model", full_config.get("siliconflow", {}).get("model", "deepseek-ai/DeepSeek-V3"))
        ai_cfg.setdefault("base_url", full_config.get("siliconflow", {}).get("base_url", "https://api.siliconflow.cn/v1"))
    return ai_cfg


def get_tolerance(scene: str) -> dict[str, Any]:
    """返回指定场景的容忍度配置。"""
    cfg = get_config()
    tolerances = cfg.get("tolerances", {})
    return tolerances.get(scene.lower(), {})


def get_caliber_adjustments() -> dict[str, str]:
    """返回口径适配的调整系数配置（字符串形式，由 Decimal 解析）。"""
    cfg = get_config()
    return cfg.get("caliber_adjustments", {})


def get_severity_thresholds() -> dict[str, Any]:
    """返回差异分级阈值配置（资金场景使用）。"""
    cfg = get_config()
    return cfg.get("severity_thresholds", {})


