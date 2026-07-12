"""
Module C SQLite 存储层封装。

提供对账任务、结果、差异以及财务暂应收/实收/汇兑损益表的 CRUD 操作，
所有金额字段在 Python 层使用 Decimal，写入时转为字符串保持精度。
"""

from __future__ import annotations

import json
import logging
import sqlite3
from contextlib import contextmanager
from decimal import Decimal
from pathlib import Path
from typing import Any, Generator

from module_c.models import (
    AccruedRevenue,
    ActualRevenue,
    Discrepancy,
    FxGainLoss,
    ReconciliationJob,
    ReconciliationResult,
)


logger = logging.getLogger(__name__)


class Storage:
    """Module C SQLite 存储封装。"""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_tables()
        self._ensure_columns()

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        """数据库连接上下文管理器，自动提交/回滚。"""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_tables(self) -> None:
        """初始化所有表结构（CREATE TABLE IF NOT EXISTS）。"""
        ddl = """
        CREATE TABLE IF NOT EXISTS reconciliation_jobs (
            job_id TEXT PRIMARY KEY,
            scene_type TEXT CHECK(scene_type IN ('INTERNAL', 'EXTERNAL_TRADE', 'EXTERNAL_FUND', 'ACCOUNTING')),
            source_a TEXT NOT NULL,
            source_b TEXT NOT NULL,
            biz_date TEXT NOT NULL,
            status TEXT CHECK(status IN ('pending', 'running', 'completed', 'failed')),
            match_rate REAL,
            discrepancy_count INTEGER,
            error_message TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            completed_at TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS reconciliation_results (
            result_id INTEGER PRIMARY KEY AUTOINCREMENT,
            job_id TEXT NOT NULL,
            side TEXT CHECK(side IN ('A', 'B')),
            record_id TEXT NOT NULL,
            match_status TEXT CHECK(match_status IN ('matched', 'unmatched', 'fuzzy_matched')),
            fingerprint TEXT NOT NULL,
            matched_pair_id INTEGER,
            match_score REAL,
            FOREIGN KEY (job_id) REFERENCES reconciliation_jobs(job_id)
        );

        CREATE TABLE IF NOT EXISTS reconciliation_discrepancies (
            discrepancy_id INTEGER PRIMARY KEY AUTOINCREMENT,
            job_id TEXT NOT NULL,
            scene_type TEXT NOT NULL,
            discrepancy_type TEXT NOT NULL,
            severity TEXT CHECK(severity IN ('P0', 'P1', 'P2')),
            record_a TEXT,
            record_b TEXT,
            rule_triggered TEXT NOT NULL,
            ai_summary TEXT,
            ai_root_cause TEXT,
            rate_anomaly_linked INTEGER DEFAULT 0,
            caliber_adjusted INTEGER DEFAULT 0,
            caliber_hint TEXT,
            description TEXT,        -- 通用差异描述
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS accrued_revenue (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            period TEXT NOT NULL,
            channel TEXT NOT NULL,
            currency TEXT NOT NULL,
            amount_original TEXT,
            amount_base TEXT,
            exchange_rate TEXT,
            biz_date TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS actual_revenue (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            period TEXT NOT NULL,
            channel TEXT NOT NULL,
            currency TEXT NOT NULL,
            amount_received TEXT,
            exchange_rate_settlement TEXT,
            bank_fee TEXT,
            arrival_date TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS fx_gain_loss (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            period TEXT NOT NULL,
            channel TEXT NOT NULL,
            currency TEXT NOT NULL,
            accrued_amount TEXT,
            actual_amount TEXT,
            fx_difference TEXT,
            bank_fee TEXT,
            realized_gain_loss TEXT,
            status TEXT CHECK(status IN ('pending', 'confirmed', 'adjusted')),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
        with self._connect() as conn:
            conn.executescript(ddl)
        logger.info(f"Initialized Module C tables at {self.db_path}")

    def _ensure_columns(self) -> None:
        """兼容旧表结构：动态补充新增列。"""
        with self._connect() as conn:
            job_cols = {row[1] for row in conn.execute("PRAGMA table_info(reconciliation_jobs)")}
            if "error_message" not in job_cols:
                conn.execute("ALTER TABLE reconciliation_jobs ADD COLUMN error_message TEXT")
                logger.info("Migrated reconciliation_jobs: added error_message column")

            disc_cols = {row[1] for row in conn.execute("PRAGMA table_info(reconciliation_discrepancies)")}
            if "description" not in disc_cols:
                conn.execute("ALTER TABLE reconciliation_discrepancies ADD COLUMN description TEXT")
                logger.info("Migrated reconciliation_discrepancies: added description column")

    # ------------------------------------------------------------------
    # Job
    # ------------------------------------------------------------------
    def create_job(self, job: ReconciliationJob) -> None:
        """创建对账任务。"""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO reconciliation_jobs
                (job_id, scene_type, source_a, source_b, biz_date, status, match_rate, discrepancy_count, error_message, created_at, completed_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job.job_id,
                    job.scene_type.value,
                    job.source_a,
                    job.source_b,
                    job.biz_date,
                    job.status,
                    float(job.match_rate) if job.match_rate is not None else None,
                    job.discrepancy_count,
                    job.error_message or None,
                    job.created_at.isoformat(),
                    job.completed_at.isoformat() if job.completed_at else None,
                ),
            )

    def update_job(self, job: ReconciliationJob) -> None:
        """更新对账任务状态与结果。"""
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE reconciliation_jobs
                SET status = ?, match_rate = ?, discrepancy_count = ?, error_message = ?, completed_at = ?
                WHERE job_id = ?
                """,
                (
                    job.status,
                    float(job.match_rate) if job.match_rate is not None else None,
                    job.discrepancy_count,
                    job.error_message or None,
                    job.completed_at.isoformat() if job.completed_at else None,
                    job.job_id,
                ),
            )

    def get_job(self, job_id: str) -> ReconciliationJob | None:
        """根据 job_id 查询对账任务。"""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM reconciliation_jobs WHERE job_id = ?", (job_id,)
            ).fetchone()
        if not row:
            return None
        return ReconciliationJob(
            job_id=row["job_id"],
            scene_type=row["scene_type"],
            source_a=row["source_a"],
            source_b=row["source_b"],
            biz_date=row["biz_date"],
            status=row["status"],
            match_rate=Decimal(str(row["match_rate"])) if row["match_rate"] is not None else None,
            discrepancy_count=row["discrepancy_count"] or 0,
            error_message=row["error_message"] or "",
            created_at=datetime.fromisoformat(row["created_at"]),
            completed_at=datetime.fromisoformat(row["completed_at"]) if row["completed_at"] else None,
        )

    # ------------------------------------------------------------------
    # Result
    # ------------------------------------------------------------------
    def save_result(self, result: ReconciliationResult) -> int:
        """保存单条对账结果，返回自增 ID。"""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO reconciliation_results
                (job_id, side, record_id, match_status, fingerprint, matched_pair_id, match_score)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.job_id,
                    result.side,
                    result.record_id,
                    result.match_status,
                    result.fingerprint,
                    result.matched_pair_id,
                    float(result.match_score) if result.match_score is not None else None,
                ),
            )
            return int(cur.lastrowid)

    def save_results(self, results: list[ReconciliationResult]) -> None:
        """批量保存对账结果。"""
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO reconciliation_results
                (job_id, side, record_id, match_status, fingerprint, matched_pair_id, match_score)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        r.job_id,
                        r.side,
                        r.record_id,
                        r.match_status,
                        r.fingerprint,
                        r.matched_pair_id,
                        float(r.match_score) if r.match_score is not None else None,
                    )
                    for r in results
                ],
            )

    # ------------------------------------------------------------------
    # Discrepancy
    # ------------------------------------------------------------------
    def save_discrepancy(self, discrepancy: Discrepancy) -> int:
        """保存单条差异，返回自增 ID。"""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO reconciliation_discrepancies
                (job_id, scene_type, discrepancy_type, severity, record_a, record_b,
                 rule_triggered, ai_summary, ai_root_cause, rate_anomaly_linked,
                 caliber_adjusted, caliber_hint, description, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    discrepancy.job_id,
                    discrepancy.scene_type.value,
                    discrepancy.discrepancy_type.value,
                    discrepancy.severity.value,
                    json.dumps(discrepancy.record_a, ensure_ascii=False, default=str) if discrepancy.record_a else None,
                    json.dumps(discrepancy.record_b, ensure_ascii=False, default=str) if discrepancy.record_b else None,
                    discrepancy.rule_triggered,
                    discrepancy.ai_summary,
                    discrepancy.ai_root_cause,
                    discrepancy.rate_anomaly_linked,
                    discrepancy.caliber_adjusted,
                    discrepancy.caliber_hint,
                    discrepancy.description,
                    discrepancy.created_at.isoformat(),
                ),
            )
            return int(cur.lastrowid)

    def save_discrepancies(self, discrepancies: list[Discrepancy]) -> None:
        """批量保存差异。"""
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO reconciliation_discrepancies
                (job_id, scene_type, discrepancy_type, severity, record_a, record_b,
                 rule_triggered, ai_summary, ai_root_cause, rate_anomaly_linked,
                 caliber_adjusted, caliber_hint, description, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        d.job_id,
                        d.scene_type.value,
                        d.discrepancy_type.value,
                        d.severity.value,
                        json.dumps(d.record_a, ensure_ascii=False, default=str) if d.record_a else None,
                        json.dumps(d.record_b, ensure_ascii=False, default=str) if d.record_b else None,
                        d.rule_triggered,
                        d.ai_summary,
                        d.ai_root_cause,
                        d.rate_anomaly_linked,
                        d.caliber_adjusted,
                        d.caliber_hint,
                        d.description,
                        d.created_at.isoformat(),
                    )
                    for d in discrepancies
                ],
            )

    def get_discrepancies(self, job_id: str) -> list[dict[str, Any]]:
        """查询指定 job 的所有差异。"""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM reconciliation_discrepancies WHERE job_id = ? ORDER BY discrepancy_id",
                (job_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Accrued / Actual / FX
    # ------------------------------------------------------------------
    def save_accrued(self, records: list[AccruedRevenue]) -> None:
        """批量保存暂应收记录。"""
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO accrued_revenue
                (period, channel, currency, amount_original, amount_base, exchange_rate, biz_date)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        r.period,
                        r.channel,
                        r.currency,
                        str(r.amount_original),
                        str(r.amount_base),
                        str(r.exchange_rate),
                        r.biz_date,
                    )
                    for r in records
                ],
            )

    def save_actual(self, records: list[ActualRevenue]) -> None:
        """批量保存实收记录。"""
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO actual_revenue
                (period, channel, currency, amount_received, exchange_rate_settlement, bank_fee, arrival_date)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        r.period,
                        r.channel,
                        r.currency,
                        str(r.amount_received),
                        str(r.exchange_rate_settlement),
                        str(r.bank_fee),
                        r.arrival_date,
                    )
                    for r in records
                ],
            )

    def save_fx_gain_loss(self, records: list[FxGainLoss]) -> None:
        """批量保存汇兑损益记录。"""
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO fx_gain_loss
                (period, channel, currency, accrued_amount, actual_amount, fx_difference,
                 bank_fee, realized_gain_loss, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        r.period,
                        r.channel,
                        r.currency,
                        str(r.accrued_amount),
                        str(r.actual_amount),
                        str(r.fx_difference),
                        str(r.bank_fee),
                        str(r.realized_gain_loss),
                        r.status,
                    )
                    for r in records
                ],
            )

    def query_accrued(self, period: str | None = None) -> list[dict[str, Any]]:
        """查询暂应收记录。"""
        sql = "SELECT * FROM accrued_revenue"
        params: tuple[Any, ...] = ()
        if period:
            sql += " WHERE period = ?"
            params = (period,)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def query_actual(self, period: str | None = None) -> list[dict[str, Any]]:
        """查询实收记录。"""
        sql = "SELECT * FROM actual_revenue"
        params: tuple[Any, ...] = ()
        if period:
            sql += " WHERE period = ?"
            params = (period,)
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]


