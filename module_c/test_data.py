"""
Module C 测试数据生成器。

为四种对账场景生成测试数据并写入 SQLite，
支持 run_reconcile.py 一键跑通全部对账流程。
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

# 让本文件独立可运行
_PROJECT_ROOT = __import__("pathlib").Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from module_c.config import get_db_path
from module_c.models import AccruedRevenue, ActualRevenue, SceneType
from module_c.storage import Storage


logger = logging.getLogger(__name__)


class TestDataGenerator:
    """Module C 测试数据生成器。"""

    __test__ = False  # 防止 pytest 将其识别为测试类

    def __init__(self, storage: Storage | None = None) -> None:
        self.storage = storage or Storage(get_db_path())

    def generate_all(self, biz_date: str = "2026-07-10", period: str = "2026-07") -> dict[str, Any]:
        """生成全部四种场景的测试数据。"""
        return {
            SceneType.INTERNAL.value: self._generate_internal(biz_date),
            SceneType.EXTERNAL_TRADE.value: self._generate_external_trade(biz_date),
            SceneType.EXTERNAL_FUND.value: self._generate_external_fund(biz_date),
            SceneType.ACCOUNTING.value: self._generate_accounting(period),
        }

    def _generate_internal(self, biz_date: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """生成 INTERNAL 场景测试数据：100 笔交易流水 + 100 笔账户流水。"""
        records_a: list[dict[str, Any]] = []
        records_b: list[dict[str, Any]] = []
        base_time = datetime.fromisoformat(f"{biz_date}T10:00:00").replace(tzinfo=timezone.utc)

        for i in range(100):
            order_id = f"ORD{str(i).zfill(5)}"
            amount = Decimal("100.00") + Decimal(i) * Decimal("0.10")
            currency = "CNY"
            account_id = f"ACC{i % 10}"
            status = "SUCCESS"
            ts = (base_time + timedelta(seconds=i)).isoformat()
            rec = {
                "record_id": order_id,
                "order_id": order_id,
                "amount": str(amount),
                "currency": currency,
                "account_id": account_id,
                "status": status,
                "timestamp": ts,
            }
            records_a.append(rec)
            records_b.append(rec.copy())

        # 插入差异
        # 1. 2 笔金额不符
        records_b[10]["amount"] = str(Decimal(records_b[10]["amount"]) + Decimal("10.00"))
        records_b[20]["amount"] = str(Decimal(records_b[20]["amount"]) - Decimal("5.00"))

        # 2. 1 笔漏单：B 侧删除一条
        del records_b[30]

        # 3. 1 笔串户：修改 B 侧 account_id
        records_b[40]["account_id"] = "ACC99"

        # 4. 1 笔重复：B 侧添加一条重复记录
        records_b.append(records_b[50].copy())

        logger.info(f"Generated INTERNAL test data: {len(records_a)} A / {len(records_b)} B")
        return records_a, records_b

    def _generate_external_trade(self, biz_date: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """生成 EXTERNAL_TRADE 场景测试数据：100 笔内部交易 + 95 笔渠道回调。"""
        records_a: list[dict[str, Any]] = []
        records_b: list[dict[str, Any]] = []
        base_time = datetime.fromisoformat(f"{biz_date}T10:00:00").replace(tzinfo=timezone.utc)

        for i in range(100):
            order_id = f"EXT{str(i).zfill(5)}"
            amount = Decimal("50.00") + Decimal(i) * Decimal("0.05")
            currency = "CNY"
            status = "SUCCESS"
            ts = (base_time + timedelta(minutes=i)).isoformat()
            rec = {
                "record_id": order_id,
                "order_id": order_id,
                "amount": str(amount),
                "currency": currency,
                "status": status,
                "timestamp": ts,
            }
            records_a.append(rec)
            # B 侧模拟 5 笔漏单：i=95-99 不生成
            if i < 95:
                records_b.append(rec.copy())

        # 1. 3 笔金额口径差异（含税 vs 不含税）：B 侧金额 = A 侧 * 1.1
        for idx in [5, 15, 25]:
            records_b[idx]["amount"] = str(Decimal(records_b[idx]["amount"]) * Decimal("1.1"))

        # 2. 2 笔时间差异：超过 24h
        records_b[60]["timestamp"] = (base_time + timedelta(hours=30)).isoformat()
        records_b[70]["timestamp"] = (base_time - timedelta(hours=25)).isoformat()

        # 3. 2 笔状态差异
        records_b[80]["status"] = "FAILED"
        records_b[82]["status"] = "CANCELLED"

        logger.info(f"Generated EXTERNAL_TRADE test data: {len(records_a)} A / {len(records_b)} B")
        return records_a, records_b

    def _generate_external_fund(self, biz_date: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """生成 EXTERNAL_FUND 场景测试数据：10 天 × 3 渠道 × 2 币种。"""
        records_a: list[dict[str, Any]] = []
        records_b: list[dict[str, Any]] = []
        base_date = datetime.fromisoformat(f"{biz_date}T00:00:00").replace(tzinfo=timezone.utc)
        channels = ["ALIPAY", "WECHAT", "APPLE_IAP"]
        currencies = ["CNY", "USD"]

        for day in range(10):
            biz = (base_date - timedelta(days=9 - day)).strftime("%Y-%m-%d")
            for channel in channels:
                for currency in currencies:
                    settlement_amount = Decimal("10000.00") + Decimal(day) * Decimal("100")
                    fee = Decimal("20.00")
                    exchange_rate = Decimal("7.20") if currency == "USD" else Decimal("1.00")
                    rec_a = {
                        "record_id": f"{channel}_{currency}_{biz}",
                        "channel": channel,
                        "biz_date": biz,
                        "currency": currency,
                        "settlement_amount": str(settlement_amount),
                        "fee": str(fee),
                        "exchange_rate": str(exchange_rate),
                        "settlement_type": "NET",
                    }
                    rec_b = rec_a.copy()
                    rec_b["net_amount"] = rec_b.pop("settlement_amount")
                    records_a.append(rec_a)
                    records_b.append(rec_b)

        # 插入差异
        # 1. 2 笔结算净额差异
        records_b[0]["net_amount"] = str(Decimal(records_b[0]["net_amount"]) - Decimal("100.00"))
        records_b[10]["net_amount"] = str(Decimal(records_b[10]["net_amount"]) + Decimal("50.00"))

        # 2. 1 笔汇率差异（USD）
        records_b[1]["exchange_rate"] = "7.35"

        logger.info(f"Generated EXTERNAL_FUND test data: {len(records_a)} A / {len(records_b)} B")
        return records_a, records_b

    def _generate_accounting(self, period: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """生成 ACCOUNTING 场景测试数据：指定 period × 3 渠道 × 2 币种。"""
        records_a: list[dict[str, Any]] = []
        records_b: list[dict[str, Any]] = []
        channels = ["ALIPAY", "WECHAT", "APPLE_IAP"]
        currencies = ["CNY", "USD"]

        # 暂应收 / 实收记录需要持久化到表
        accrued_records: list[AccruedRevenue] = []
        actual_records: list[ActualRevenue] = []

        for channel in channels:
            for currency in currencies:
                amount_original = Decimal("50000.00")
                exchange_rate_accrued = Decimal("7.15") if currency == "USD" else Decimal("1.00")
                amount_base = (amount_original * exchange_rate_accrued).quantize(Decimal("0.0001"))

                accrued_records.append(
                    AccruedRevenue(
                        period=period,
                        channel=channel,
                        currency=currency,
                        amount_original=amount_original,
                        amount_base=amount_base,
                        exchange_rate=exchange_rate_accrued,
                    )
                )

                # 实收：USD 结算汇率略有差异，产生汇兑损益
                exchange_rate_settlement = exchange_rate_accrued
                if currency == "USD":
                    exchange_rate_settlement = Decimal("7.25")
                amount_received = (amount_original * exchange_rate_settlement).quantize(Decimal("0.0001"))
                bank_fee = Decimal("80.00") if period != "2026-07" else Decimal("120.00")  # 7 月手续费差异

                actual_records.append(
                    ActualRevenue(
                        period=period,
                        channel=channel,
                        currency=currency,
                        amount_received=amount_received,
                        exchange_rate_settlement=exchange_rate_settlement,
                        bank_fee=bank_fee,
                    )
                )

        # 为了 engine.reconcile 的通用接口，同时返回 record dict 列表
        records_a = [
            {
                "record_id": f"{r.period}_{r.channel}_{r.currency}",
                "period": r.period,
                "channel": r.channel,
                "currency": r.currency,
                "amount_base": str(r.amount_base),
                "exchange_rate": str(r.exchange_rate),
                "estimated_fee": str(Decimal("100.00")),
            }
            for r in accrued_records
        ]
        records_b = [
            {
                "record_id": f"{r.period}_{r.channel}_{r.currency}",
                "period": r.period,
                "channel": r.channel,
                "currency": r.currency,
                "amount_received": str(r.amount_received),
                "exchange_rate_settlement": str(r.exchange_rate_settlement),
                "bank_fee": str(r.bank_fee),
            }
            for r in actual_records
        ]

        self.storage.save_accrued(accrued_records)
        self.storage.save_actual(actual_records)

        logger.info(f"Generated ACCOUNTING test data: {len(records_a)} A / {len(records_b)} B")
        return records_a, records_b


def main(argv: list[str] | None = None) -> int:
    """测试数据生成入口。"""
    parser = argparse.ArgumentParser(description="Generate Module C test data")
    parser.add_argument("--date", type=str, default="2026-07-10", help="业务日期")
    parser.add_argument("--period", type=str, default="2026-07", help="账务期间")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        stream=sys.stdout,
    )

    generator = TestDataGenerator()
    generator.generate_all(biz_date=args.date, period=args.period)
    logger.info("✅ All Module C test data generated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


