"""
Module C 与 Module A（汇率哨兵）的联动层。

查询 Module A SQLite 中的 rate_anomalies 表，
为 EXTERNAL_FUND 和 ACCOUNTING 场景提供汇率异常上下文。
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any


logger = logging.getLogger(__name__)


def _load_base_currency() -> str:
    """从 config.yaml 读取本位币，默认 CNY。"""
    try:
        from module_c.config import get_config

        cfg = get_config()
        # 优先读 module_c.base_currency，再回退 module_a.fetch.base_currency
        return cfg.get("base_currency") or "CNY"
    except Exception as exc:
        logger.warning(f"Failed to load base_currency from config: {exc}, fallback to CNY")
        return "CNY"


class ModuleALink:
    """Module A 汇率异常查询封装。"""

    def __init__(self, db_path: str | Path, base_currency: str | None = None) -> None:
        self.db_path = Path(db_path)
        self.base_currency = (base_currency or _load_base_currency()).upper()

    def _make_pair(self, currency: str) -> str:
        """构建 currency_pair（本位币/目标币），Module A 存储的是 BASE/XXX。"""
        return f"{self.base_currency}/{currency.upper()}"

    def _expand_date_window(self, check_date: str, days: int = 1) -> tuple[str, str]:
        """
        将查询日期前后各扩展 N 天。

        汇率异常的影响可能跨天（如周五异常延续到下周一结算），
        因此查询窗口不局限于单天。

        支持输入格式：YYYY-MM-DD 或 ISO8601（如 2026-07-01T00:00:00+00:00）。
        """
        date_str = check_date[:10] if check_date else ""
        try:
            dt = datetime.strptime(date_str, "%Y-%m-%d")
        except ValueError as exc:
            logger.warning(f"Invalid check_date '{check_date}': {exc}")
            # 退化为原单天查询
            return f"{date_str}T00:00:00", f"{date_str}T23:59:59"

        start = (dt - timedelta(days=days)).strftime("%Y-%m-%dT00:00:00")
        end = (dt + timedelta(days=days)).strftime("%Y-%m-%dT23:59:59")
        return start, end

    def get_rate_anomalies(
        self,
        currency: str,
        check_date: str,
        window_days: int = 1,
    ) -> list[dict[str, Any]]:
        """
        查询指定币种在指定日期前后窗口内所有汇率异常记录。

        Args:
            currency: 币种代码，如 "USD"
            check_date: 日期字符串，如 "2026-07-10"
            window_days: 前后扩展天数，默认 1（即查 check_date-1 到 check_date+1）

        Returns:
            异常记录列表，每个字典包含 anomaly_type / anomaly_level / root_cause 等；
            若无异常则返回空列表。
        """
        if not self.db_path.exists():
            logger.warning(f"Module A database not found: {self.db_path}")
            return []

        pair = self._make_pair(currency)
        start, end = self._expand_date_window(check_date, window_days)

        try:
            with sqlite3.connect(str(self.db_path)) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    """
                    SELECT anomaly_type, anomaly_level, root_cause, detector_details
                    FROM rate_anomalies
                    WHERE currency_pair = ?
                      AND timestamp >= ?
                      AND timestamp <= ?
                    ORDER BY timestamp DESC
                    """,
                    (pair, start, end),
                ).fetchall()
        except sqlite3.Error as exc:
            logger.warning(f"Failed to query Module A anomaly for {pair}@{check_date}: {exc}")
            return []

        return [
            {
                "currency_pair": pair,
                "anomaly_type": row["anomaly_type"],
                "anomaly_level": row["anomaly_level"],
                "root_cause": row["root_cause"],
                "detector_details": row["detector_details"],
            }
            for row in rows
        ]

    def get_rate_anomalies_by_period(
        self,
        currency: str,
        period: str,
    ) -> list[dict[str, Any]]:
        """
        查询指定币种在某个月份（period，如 2026-07）内的所有汇率异常记录。

        ACCOUNTING 场景是月度汇总对账，汇率异常可能发生在月内任何一天，
        因此需要覆盖整个账期。
        """
        if not self.db_path.exists():
            logger.warning(f"Module A database not found: {self.db_path}")
            return []

        pair = self._make_pair(currency)
        start = f"{period}-01T00:00:00"
        try:
            dt = datetime.strptime(f"{period}-01", "%Y-%m-%d")
            if dt.month == 12:
                next_month = dt.replace(year=dt.year + 1, month=1, day=1)
            else:
                next_month = dt.replace(month=dt.month + 1, day=1)
            month_end = (next_month - timedelta(days=1)).strftime("%Y-%m-%d")
        except ValueError:
            month_end = f"{period}-31"
        end = f"{month_end}T23:59:59"

        try:
            with sqlite3.connect(str(self.db_path)) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    """
                    SELECT anomaly_type, anomaly_level, root_cause, detector_details
                    FROM rate_anomalies
                    WHERE currency_pair = ?
                      AND timestamp >= ?
                      AND timestamp <= ?
                    ORDER BY timestamp DESC
                    """,
                    (pair, start, end),
                ).fetchall()
        except sqlite3.Error as exc:
            logger.warning(f"Failed to query Module A anomaly for {pair}@{period}: {exc}")
            return []

        return [
            {
                "currency_pair": pair,
                "anomaly_type": row["anomaly_type"],
                "anomaly_level": row["anomaly_level"],
                "root_cause": row["root_cause"],
                "detector_details": row["detector_details"],
            }
            for row in rows
        ]

    def get_rate_anomaly_by_period(
        self,
        currency: str,
        period: str,
    ) -> dict[str, Any] | None:
        """查询指定币种在某个月份内最新一条汇率异常记录。"""
        anomalies = self.get_rate_anomalies_by_period(currency, period)
        return anomalies[0] if anomalies else None

    def get_rate_anomaly(
        self,
        currency: str,
        check_date: str,
        window_days: int = 1,
    ) -> dict[str, Any] | None:
        """
        查询指定币种在指定日期前后窗口内最新一条汇率异常记录。

        保留此方法以兼容外部资金等按日查询场景；如需全量异常类型请使用 get_rate_anomalies。
        """
        anomalies = self.get_rate_anomalies(currency, check_date, window_days)
        return anomalies[0] if anomalies else None
