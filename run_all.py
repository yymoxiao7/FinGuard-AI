"""
FinGuard-AI 统一入口脚本（后续可扩展为运行全部模块）。
当前仅输出项目信息，作为骨架占位。
"""

from loguru import logger

from utils.config_loader import load_config


def main() -> None:
    config = load_config()
    project = config.get("project", {})
    logger.info(f"Project: {project.get('name')} v{project.get('version')}")
    logger.info("Run individual modules via python module_*/<file>.py")


if __name__ == "__main__":
    main()
