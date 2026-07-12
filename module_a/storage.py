"""
Module A SQLite 时序存储层。

负责汇率数据的持久化：自动建表、插入汇率记录、查询最新汇率和历史数据。
所有数据库连接通过上下文管理器管理，确保异常时自动回滚。
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

# 让本文件独立可运行
import sys

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.config_loader import load_config


logger = logging.getLogger(__name__)


class RateStorage:
    """汇率 SQLite 存储管理器。"""

    def __init__(self, db_path: str | Path | None = None) -> None:
        if db_path is None:
            config = load_config()
            db_path = config["module_a"]["sqlite_db"]

        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_tables()

    def _init_tables(self) -> None:
        """初始化所有数据库表和索引。"""
        with self._connect() as conn:
            self._init_exchange_rates_table(conn)
            self._init_cross_validation_table(conn)
            self._init_anomaly_table(conn)
            conn.commit()
        logger.debug(f"Initialized all tables at {self.db_path}")

    def _init_exchange_rates_table(self, conn: sqlite3.Connection) -> None:
        """创建 exchange_rates 表和索引。"""
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS exchange_rates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                currency_pair TEXT NOT NULL,
                base_currency TEXT NOT NULL,
                target_currency TEXT NOT NULL,
                rate REAL NOT NULL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                source_api TEXT,
                fetched_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(currency_pair, timestamp)
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_time ON exchange_rates(timestamp)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_pair ON exchange_rates(currency_pair)")

    def _init_cross_validation_table(self, conn: sqlite3.Connection) -> None:
        """创建 cross_validation_results 表和索引。"""
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS cross_validation_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                currency_pair TEXT NOT NULL,
                timestamp DATETIME NOT NULL,
                source_a TEXT,
                rate_a REAL,
                source_b TEXT,
                rate_b REAL,
                source_c TEXT,
                rate_c REAL,
                mean_rate REAL,
                max_diff_pct REAL,
                consensus BOOLEAN,
                anomaly_type TEXT,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(currency_pair, timestamp)
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_cv_time ON cross_validation_results(timestamp)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_cv_pair ON cross_validation_results(currency_pair)"
        )

    def _init_anomaly_table(self, conn: sqlite3.Connection) -> None:
        """创建 rate_anomalies 表、索引，并迁移报告相关列。"""
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS rate_anomalies (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                currency_pair TEXT NOT NULL,
                timestamp DATETIME NOT NULL,
                rate REAL,
                expected_lower REAL,
                expected_upper REAL,
                anomaly_level TEXT,
                anomaly_type TEXT,
                root_cause TEXT,
                suggested_action TEXT,
                detector_details TEXT,
                report_summary TEXT,
                reported_at DATETIME,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(currency_pair, timestamp)
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_anomaly_pair ON rate_anomalies(currency_pair)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_anomaly_time ON rate_anomalies(created_at)"
        )
        self._migrate_anomaly_table(conn)

    @staticmethod
    def _migrate_anomaly_table(conn: sqlite3.Connection) -> None:
        """为已存在的 rate_anomalies 表增加报告相关列。"""
        columns = {row[1] for row in conn.execute("PRAGMA table_info(rate_anomalies)")}
        if "report_summary" not in columns:
            conn.execute("ALTER TABLE rate_anomalies ADD COLUMN report_summary TEXT")
            logger.debug("Migrated rate_anomalies: added report_summary")
        if "reported_at" not in columns:
            conn.execute("ALTER TABLE rate_anomalies ADD COLUMN reported_at DATETIME")
            logger.debug("Migrated rate_anomalies: added reported_at")

    def _connect(self) -> sqlite3.Connection:
        """建立数据库连接，启用 row factory。"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def insert_rates(self, records: list[dict[str, Any]]) -> tuple[int, int]:
        """
        批量插入汇率记录。

        Args:
            records: 汇率记录字典列表，字段需包含 currency_pair/base/target/rate
                     /timestamp/source_api。

        Returns:
            (成功插入数, 重复跳过数)
        """
        inserted = 0
        skipped = 0

        with self._connect() as conn:
            for record in records:
                try:
                    conn.execute(
                        """
                        INSERT INTO exchange_rates
                        (currency_pair, base_currency, target_currency, rate, timestamp, source_api)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            record["currency_pair"],
                            record["base"],
                            record["target"],
                            record["rate"],
                            record["timestamp"],
                            record.get("source_api", ""),
                        ),
                    )
                    inserted += 1
                except sqlite3.IntegrityError:
                    skipped += 1
                    logger.debug(
                        f"Duplicate rate skipped: {record['currency_pair']} @ {record['timestamp']}"
                    )
            conn.commit()

        logger.info(f"Inserted {inserted} rates, skipped {skipped} duplicates")
        return inserted, skipped

    def get_latest(self, pair: str) -> dict[str, Any] | None:
        """
        获取指定币种对的最新汇率。

        Args:
            pair: 如 "CNY/USD"。

        Returns:
            最新记录字典，不存在时返回 None。
        """
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM exchange_rates
                WHERE currency_pair = ?
                ORDER BY timestamp DESC, id DESC
                LIMIT 1
                """,
                (pair,),
            ).fetchone()

        if row is None:
            return None
        return dict(row)

    def get_history(
        self, pair: str, days: int = 30
    ) -> pd.DataFrame:
        """
        获取指定币种对最近 N 天的历史汇率。

        Args:
            pair: 如 "CNY/USD"。
            days: 最近多少天，默认 30。

        Returns:
            包含 timestamp、rate、source_api 等列的 DataFrame。
        """
        with self._connect() as conn:
            df = pd.read_sql_query(
                """
                SELECT * FROM exchange_rates
                WHERE currency_pair = ?
                  AND timestamp >= datetime('now', ?)
                ORDER BY timestamp ASC
                """,
                conn,
                params=(pair, f"-{days} days"),
            )

        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df

    def insert_cross_validation(
        self, records: list[dict[str, Any]]
    ) -> tuple[int, int]:
        """
        批量插入多源交叉验证结果。

        Returns:
            (成功插入数, 重复跳过数)
        """
        inserted = 0
        skipped = 0

        with self._connect() as conn:
            for record in records:
                try:
                    conn.execute(
                        """
                        INSERT INTO cross_validation_results
                        (currency_pair, timestamp, source_a, rate_a, source_b, rate_b,
                         source_c, rate_c, mean_rate, max_diff_pct, consensus, anomaly_type)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            record.get("currency_pair"),
                            record.get("timestamp"),
                            record.get("source_a"),
                            record.get("rate_a"),
                            record.get("source_b"),
                            record.get("rate_b"),
                            record.get("source_c"),
                            record.get("rate_c"),
                            record.get("mean_rate"),
                            record.get("max_diff_pct"),
                            record.get("consensus"),
                            record.get("anomaly_type"),
                        ),
                    )
                    inserted += 1
                except sqlite3.IntegrityError:
                    skipped += 1
                    logger.debug(
                        f"Duplicate cross-validation skipped: {record.get('currency_pair')} @ {record.get('timestamp')}"
                    )
            conn.commit()

        logger.info(f"Inserted {inserted} cross-validation rows, skipped {skipped}")
        return inserted, skipped

    def get_latest_validation(self, pair: str) -> dict[str, Any] | None:
        """获取指定币种对最新的交叉验证结果。"""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM cross_validation_results
                WHERE currency_pair = ?
                ORDER BY timestamp DESC, id DESC
                LIMIT 1
                """,
                (pair,),
            ).fetchone()
        return dict(row) if row else None

    def get_validation_history(
        self, pair: str, days: int = 30
    ) -> pd.DataFrame:
        """获取指定币种对最近 N 天的交叉验证历史。"""
        with self._connect() as conn:
            df = pd.read_sql_query(
                """
                SELECT * FROM cross_validation_results
                WHERE currency_pair = ?
                  AND timestamp >= datetime('now', ?)
                ORDER BY timestamp ASC
                """,
                conn,
                params=(pair, f"-{days} days"),
            )
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df

    def insert_anomalies(self, records: list[dict[str, Any]]) -> int:
        """批量插入异常检测结果，返回插入数。"""
        if not records:
            return 0

        inserted = 0
        with self._connect() as conn:
            for record in records:
                ts = record.get("timestamp")
                if isinstance(ts, pd.Timestamp):
                    ts = ts.isoformat()
                elif isinstance(ts, datetime):
                    ts = ts.isoformat()

                conn.execute(
                    """
                    INSERT INTO rate_anomalies
                    (currency_pair, timestamp, rate, expected_lower, expected_upper,
                     anomaly_level, anomaly_type, root_cause, suggested_action, detector_details)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(currency_pair, timestamp) DO UPDATE SET
                        rate=excluded.rate,
                        expected_lower=excluded.expected_lower,
                        expected_upper=excluded.expected_upper,
                        anomaly_level=excluded.anomaly_level,
                        anomaly_type=excluded.anomaly_type,
                        root_cause=excluded.root_cause,
                        suggested_action=excluded.suggested_action,
                        detector_details=excluded.detector_details,
                        created_at=CURRENT_TIMESTAMP
                    """,
                    (
                        record.get("currency_pair"),
                        ts,
                        record.get("rate"),
                        record.get("expected_lower"),
                        record.get("expected_upper"),
                        record.get("anomaly_level"),
                        record.get("anomaly_type"),
                        record.get("root_cause"),
                        record.get("suggested_action"),
                        record.get("detector_details"),
                    ),
                )
                inserted += 1
            conn.commit()

        logger.info(f"Inserted/updated {inserted} anomaly records")
        return inserted

    def get_unreported_anomalies(
        self, limit: int = 10, level: str | None = None
    ) -> list[dict[str, Any]]:
        """查询尚未生成报告的异常记录。"""
        with self._connect() as conn:
            if level:
                rows = conn.execute(
                    """
                    SELECT * FROM rate_anomalies
                    WHERE reported_at IS NULL AND anomaly_level = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (level, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM rate_anomalies
                    WHERE reported_at IS NULL
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [dict(row) for row in rows]

    def update_anomaly_report(
        self, anomaly_id: int, summary: str, source: str
    ) -> None:
        """更新异常记录的简报和报告时间。"""
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE rate_anomalies
                SET report_summary = ?, reported_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """,
                (summary, anomaly_id),
            )
            conn.commit()
        logger.debug(f"Updated anomaly {anomaly_id} report (source={source})")

    def get_anomalies(
        self, pair: str | None = None, days: int = 7
    ) -> pd.DataFrame:
        """获取最近 N 天的异常记录。"""
        with self._connect() as conn:
            if pair:
                df = pd.read_sql_query(
                    """
                    SELECT * FROM rate_anomalies
                    WHERE currency_pair = ?
                      AND created_at >= datetime('now', ?)
                    ORDER BY created_at DESC
                    """,
                    conn,
                    params=(pair, f"-{days} days"),
                )
            else:
                df = pd.read_sql_query(
                    """
                    SELECT * FROM rate_anomalies
                    WHERE created_at >= datetime('now', ?)
                    ORDER BY created_at DESC
                    """,
                    conn,
                    params=(f"-{days} days",),
                )
        if "created_at" in df.columns:
            df["created_at"] = pd.to_datetime(df["created_at"])
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df

    def close(self) -> None:
        """显式关闭存储（当前连接为每次新建，此方法保留用于兼容性）。"""
        logger.debug("RateStorage.close() called (no persistent connection to close)")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    storage = RateStorage()

    # 简单自测：插入一条 mock 数据并查询
    mock_records = [
        {
            "currency_pair": "CNY/USD",
            "base": "CNY",
            "target": "USD",
            "rate": 0.138,
            "timestamp": "2024-01-01T00:00:00+00:00",
            "source_api": "test",
        }
    ]
    inserted, skipped = storage.insert_rates(mock_records)
    logger.info(f"Inserted: {inserted}, skipped: {skipped}")

    latest = storage.get_latest("CNY/USD")
    logger.info(f"Latest: {latest}")

    history = storage.get_history("CNY/USD", days=30)
    logger.info(f"History rows: {len(history)}")
