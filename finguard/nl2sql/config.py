"""
finguard/nl2sql/config.py

NL2SQL 模块配置。
"""
from __future__ import annotations

import os
from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# 数据目录
DATA_DIR = PROJECT_ROOT / "data"

# 默认数据库路径（用于 NL2SQL 演示）
DB_PATH = DATA_DIR / "finance.db"

# LLM 配置（兼容 core/llm/client.py 的读取逻辑）
LLM_API_KEY = (
    os.environ.get("KIMI_API_KEY")
    or os.environ.get("SILICONFLOW_API_KEY")
    or os.environ.get("OPENAI_API_KEY")
    or os.environ.get("DEEPSEEK_API_KEY")
    or ""
)

LLM_BASE_URL = (
    os.environ.get("KIMI_BASE_URL")
    or os.environ.get("SILICONFLOW_BASE_URL")
    or os.environ.get("DEEPSEEK_BASE_URL")
    or "https://api.siliconflow.cn/v1"
)

LLM_MODEL = (
    os.environ.get("KIMI_MODEL")
    or os.environ.get("SILICONFLOW_MODEL")
    or os.environ.get("NL2SQL_MODEL")
    or "deepseek-ai/DeepSeek-V3"
)

# SQL 安全限制
FORBIDDEN_KEYWORDS = {"drop", "delete", "update", "truncate", "alter", "insert"}
ALLOWED_AGGREGATIONS = {"sum", "count", "avg", "max", "min"}
