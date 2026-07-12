"""
Module B：订单数据 ETL 模拟器。

生成原始订单、注入脏数据、执行清洗、按日期与状态聚合，
最终输出三张 CSV 到 data/module_b/。
"""

from __future__ import annotations

import argparse
import random
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from faker import Faker
from loguru import logger

# 将项目根目录加入 Python 路径，确保直接运行本文件时能导入 utils
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.config_loader import load_config


faker = Faker("zh_CN")


CURRENCIES = ["CNY", "USD"]
CURRENCY_WEIGHTS = [0.9, 0.1]

STATUSES = ["SUCCESS", "FAILED", "REFUND", "PENDING"]
CHANNELS = ["ALIPAY", "WECHAT", "UNIONPAY"]

TODAY = date.today()
START_DATE = TODAY - timedelta(days=30)

# ML 异常场景配置
ML_SCENARIOS = [
    "normal",
    "channel_drop",
    "amount_cluster",
    "time_pattern",
    "night_burst",  # alias for time_pattern
    "completeness_drop",
    "distribution_drift",
    "isolation_forest",
    "rare_combination",
    "mixed",
]


# 场景别名，保持向后兼容
SCENARIO_ALIASES = {"night_burst": "time_pattern"}


def _random_pay_time(future: bool = False) -> datetime:
    """生成一个支付时间。future=True 时返回未来 1~10 天的时间。"""
    if future:
        days_ahead = random.randint(1, 10)
        target_date = TODAY + timedelta(days=days_ahead)
    else:
        delta_days = (TODAY - START_DATE).days
        target_date = START_DATE + timedelta(days=random.randint(0, delta_days))

    return datetime.combine(
        target_date,
        datetime.min.time().replace(
            hour=random.randint(0, 23),
            minute=random.randint(0, 59),
            second=random.randint(0, 59),
        ),
    )


def generate_raw_orders(config: dict[str, Any], scenario: str = "normal") -> pd.DataFrame:
    """
    生成原始订单数据，注入脏数据（数据质量问题），
    并根据 scenario 注入 ML 级别的业务异常。
    """
    module_b_cfg = config["module_b"]
    raw_rows = int(module_b_cfg["raw_rows"])
    dirty_cfg = module_b_cfg["dirty_data"]

    null_order_id_count = int(dirty_cfg["null_order_id"])
    negative_amount_count = int(dirty_cfg["negative_amount"])
    invalid_status_count = int(dirty_cfg["invalid_status"])
    duplicate_count = int(dirty_cfg["duplicates"])
    future_date_count = int(dirty_cfg["future_date"])

    records: list[dict[str, Any]] = []
    base_rows = raw_rows - duplicate_count
    for _ in range(base_rows):
        records.append(
            {
                "order_id": faker.unique.uuid4(),
                "amount": round(random.uniform(10.0, 10000.0), 2),
                "currency": random.choices(CURRENCIES, weights=CURRENCY_WEIGHTS, k=1)[0],
                "status": random.choice(STATUSES),
                "pay_time": _random_pay_time(future=False),
                "channel": random.choice(CHANNELS),
                "device_id": faker.unique.uuid4(),  # 用于字段完整性检测
            }
        )

    df = pd.DataFrame(records)
    faker.unique.clear()

    # ---- 注入脏数据（数据质量问题，用于测试清洗逻辑） ----
    future_date_count = int(dirty_cfg["future_date"])

    null_indices = df.sample(n=null_order_id_count, random_state=42).index
    replacements = random.choices(["", None], k=null_order_id_count)
    df.loc[null_indices, "order_id"] = replacements

    negative_indices = df.drop(index=null_indices).sample(n=negative_amount_count, random_state=7).index
    df.loc[negative_indices, "amount"] = -df.loc[negative_indices, "amount"].abs()

    invalid_status_indices = (
        df.drop(index=null_indices.union(negative_indices))
        .sample(n=invalid_status_count, random_state=13)
        .index
    )
    df.loc[invalid_status_indices, "status"] = "UNKNOWN"

    future_indices = (
        df.drop(index=null_indices.union(negative_indices).union(invalid_status_indices))
        .sample(n=future_date_count, random_state=99)
        .index
    )
    df.loc[future_indices, "pay_time"] = [_random_pay_time(future=True) for _ in range(future_date_count)]

    dirty_indices = null_indices.union(negative_indices).union(invalid_status_indices).union(future_indices)
    duplicate_indices = df.drop(index=dirty_indices).sample(n=duplicate_count, random_state=21).index
    duplicated_rows = df.loc[duplicate_indices].copy()
    df = pd.concat([df, duplicated_rows], ignore_index=True)
    df = df.sample(frac=1.0, random_state=2024).reset_index(drop=True)

    # ---- 注入 ML 业务异常（用于测试 ML 检测） ----
    if scenario != "normal":
        df = _inject_ml_anomalies(df, scenario)

    return df


def _inject_ml_anomalies(df: pd.DataFrame, scenario: str) -> pd.DataFrame:
    """
    根据场景注入 ML 级别的业务异常。
    这些异常不会被清洗逻辑过滤，需要 ML 引擎发现。
    """
    scenario = SCENARIO_ALIASES.get(scenario, scenario)
    df = df.copy()
    n = len(df)

    if scenario == "channel_drop":
        # 模拟某渠道断流：删除 90% 的 ALIPAY 交易
        target_channel = "ALIPAY"
        mask = df["channel"] == target_channel
        drop_indices = df[mask].sample(frac=0.9, random_state=88).index
        df = df.drop(drop_indices).reset_index(drop=True)
        logger.warning(f"[ML场景:channel_drop] 删除了 {len(drop_indices)} 条 {target_channel} 交易")

    elif scenario == "amount_cluster":
        # 模拟刷单：将 50% 交易金额改为 100.00（提高集中度，确保 PSI 触发）
        target_count = int(n * 0.5)
        target_indices = df.sample(n=target_count, random_state=66).index
        df.loc[target_indices, "amount"] = 100.00
        logger.warning(f"[ML场景:amount_cluster] 将 {target_count} 条记录金额改为 100.00")

    elif scenario == "time_pattern":
        # 模拟时序模式异常：将 50% 交易时间改为凌晨 2-4 点
        target_count = int(n * 0.5)
        target_indices = df.sample(n=target_count, random_state=55).index
        for idx in target_indices:
            original = df.loc[idx, "pay_time"]
            new_hour = random.randint(2, 4)
            df.loc[idx, "pay_time"] = original.replace(hour=new_hour, minute=random.randint(0, 59))
        logger.warning(f"[ML场景:time_pattern] 将 {target_count} 条记录时间改为凌晨 2-4 点")

    elif scenario == "distribution_drift":
        # 模拟整体金额分布漂移：将 70% 交易金额整体放大 2~3 倍
        target_count = int(n * 0.7)
        target_indices = df.sample(n=target_count, random_state=77).index
        multipliers = np.random.uniform(2.0, 3.0, size=target_count)
        df.loc[target_indices, "amount"] = (df.loc[target_indices, "amount"] * multipliers).round(2)
        logger.warning(f"[ML场景:distribution_drift] 将 {target_count} 条记录金额放大 2-3 倍")

    elif scenario == "isolation_forest":
        # 模拟单条记录异常：注入少量多维度极端异常样本
        target_count = max(5, int(n * 0.005))  # 0.5%，至少 5 条
        target_indices = df.sample(n=target_count, random_state=99).index
        # 金额远超历史范围 + 凌晨 + 罕见渠道币种 + 异常状态
        df.loc[target_indices, "amount"] = 99999.99
        df.loc[target_indices, "channel"] = "UNIONPAY"
        df.loc[target_indices, "currency"] = "USD"
        df.loc[target_indices, "status"] = "REFUND"
        for idx in target_indices:
            original = df.loc[idx, "pay_time"]
            df.loc[idx, "pay_time"] = original.replace(hour=3, minute=random.randint(0, 59))
        logger.warning(f"[ML场景:isolation_forest] 注入 {target_count} 条多维度极端异常记录")

    elif scenario == "rare_combination":
        # 模拟罕见组合：注入逻辑上很少同时出现的组合
        target_count = max(20, int(n * 0.02))  # 2%，至少 20 条
        target_indices = df.sample(n=target_count, random_state=101).index
        df.loc[target_indices, "channel"] = "WECHAT"
        df.loc[target_indices, "currency"] = "USD"
        df.loc[target_indices, "amount"] = 88.88
        logger.warning(f"[ML场景:rare_combination] 注入 {target_count} 条 WECHAT+USD+88.88 罕见组合")

    elif scenario == "completeness_drop":
        # 模拟字段缺失：将 40% 的 device_id 设为 None
        target_count = int(n * 0.4)
        target_indices = df.sample(n=target_count, random_state=44).index
        df.loc[target_indices, "device_id"] = None
        logger.warning(f"[ML场景:completeness_drop] 将 {target_count} 条记录 device_id 设为 None")

    elif scenario == "mixed":
        # 混合多种异常
        # 1. 渠道断流（50% ALIPAY）
        mask = df["channel"] == "ALIPAY"
        drop_indices = df[mask].sample(frac=0.5, random_state=77).index
        df = df.drop(drop_indices).reset_index(drop=True)
        logger.warning(f"[ML场景:mixed] 删除 {len(drop_indices)} 条 ALIPAY 交易")

        # 2. 金额集中（20% → 99.99）
        target_indices = df.sample(n=int(len(df) * 0.2), random_state=33).index
        df.loc[target_indices, "amount"] = 99.99
        logger.warning(f"[ML场景:mixed] 将 {len(target_indices)} 条记录金额改为 99.99")

        # 3. device_id 缺失（30%）
        target_indices = df.sample(n=int(len(df) * 0.3), random_state=22).index
        df.loc[target_indices, "device_id"] = None
        logger.warning(f"[ML场景:mixed] 将 {len(target_indices)} 条记录 device_id 设为 None")

    return df


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """清洗原始订单数据。"""
    original_count = len(df)
    logger.debug(f"Start cleaning: {original_count} rows")

    # 复制，避免修改原始数据
    cleaned = df.copy()

    # 过滤 order_id 为空
    cleaned = cleaned[cleaned["order_id"].notna()]
    cleaned = cleaned[cleaned["order_id"].astype(str).str.strip() != ""]

    # 过滤 amount <= 0
    cleaned = cleaned[cleaned["amount"] > 0]

    # 标准化 status：UNKNOWN -> FAILED，PENDING 保留
    cleaned["status"] = cleaned["status"].replace({"UNKNOWN": "FAILED"})

    # 去重：所有字段相同，保留第一行
    cleaned = cleaned.drop_duplicates(keep="first")

    # 过滤 pay_time > 今天
    cleaned = cleaned[cleaned["pay_time"].dt.date <= TODAY]

    logger.debug(f"End cleaning: {len(cleaned)} rows (dropped {original_count - len(cleaned)})")
    return cleaned


def aggregate_daily(df: pd.DataFrame) -> pd.DataFrame:
    """按日期 + 状态聚合订单。"""
    df = df.copy()
    df["date"] = pd.to_datetime(df["pay_time"]).dt.date

    summary = (
        df.groupby(["date", "status"])
        .agg(total_amount=("amount", "sum"), order_count=("order_id", "count"))
        .reset_index()
    )

    summary["total_amount"] = summary["total_amount"].round(2)
    summary = summary.sort_values(["date", "status"]).reset_index(drop=True)
    return summary


def save_csv(df: pd.DataFrame, path: Path) -> None:
    """保存 DataFrame 为 CSV，自动创建父目录。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=True, encoding="utf-8")
    logger.info(f"Saved to {path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Module B 数据生成器")
    parser.add_argument(
        "--scenario",
        choices=ML_SCENARIOS,
        default="normal",
        help=(
            "ML 异常场景注入 (normal/channel_drop/amount_cluster/time_pattern/"
            "distribution_drift/isolation_forest/rare_combination/completeness_drop/mixed)"
        ),
    )
    parser.add_argument(
        "--build-baseline",
        action="store_true",
        help="生成用于 ML 基线的正常数据（不注入 ML 异常）",
    )
    args = parser.parse_args(argv)

    try:
        config = load_config()
        output_dir = Path(config["module_b"]["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)

        # 如果是构建基线，强制使用 normal 场景
        scenario = "normal" if args.build_baseline else args.scenario

        # 1. 生成原始数据
        raw_df = generate_raw_orders(config, scenario=scenario)
        raw_amount = raw_df["amount"].sum()
        logger.info(f"Generated raw_orders: {len(raw_df)} rows, total amount: {raw_amount:,.2f}")

        # 2. 清洗
        cleaned_df = clean_orders(raw_df)
        cleaned_amount = cleaned_df["amount"].sum()
        logger.info(f"After cleaning: {len(cleaned_df)} rows, total amount: {cleaned_amount:,.2f}")

        # 3. 聚合
        summary_df = aggregate_daily(cleaned_df)
        logger.info(f"Daily summary: {len(summary_df)} rows")

        # 4. 保存
        save_csv(raw_df, output_dir / "raw_orders.csv")
        save_csv(cleaned_df, output_dir / "cleaned_orders.csv")
        save_csv(summary_df, output_dir / "daily_summary.csv")

    except Exception as exc:
        logger.exception(f"Module B generator failed: {exc}")
        raise


if __name__ == "__main__":
    main()
