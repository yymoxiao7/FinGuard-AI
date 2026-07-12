"""
Module C 迁移到统一异常检测框架后的测试。
"""

from __future__ import annotations

import pytest

from module_c.engine import ReconciliationEngine
from module_c.models import SceneType
from module_c.storage import Storage
from module_c.test_data import TestDataGenerator


class TestReconciliationEngineMigration:
    """ReconciliationEngine ML 集成测试。"""

    def test_internal_scene_runs_with_ml(self, tmp_path) -> None:
        engine = ReconciliationEngine()
        generator = TestDataGenerator(engine.storage)
        all_data = generator.generate_all(biz_date="2026-07-10", period="2026-07")
        records_a, records_b = all_data[SceneType.INTERNAL.value]

        job = engine.reconcile(
            scene_type=SceneType.INTERNAL,
            records_a=records_a,
            records_b=records_b,
            source_a="internal_system",
            source_b="external_system",
            biz_date="2026-07-10",
        )
        assert job.status == "completed"
        assert job.discrepancy_count >= 0

    def test_external_fund_scene_runs_with_ml(self, tmp_path) -> None:
        engine = ReconciliationEngine()
        generator = TestDataGenerator(engine.storage)
        all_data = generator.generate_all(biz_date="2026-07-10", period="2026-07")
        records_a, records_b = all_data[SceneType.EXTERNAL_FUND.value]

        job = engine.reconcile(
            scene_type=SceneType.EXTERNAL_FUND,
            records_a=records_a,
            records_b=records_b,
            source_a="internal_system",
            source_b="bank_statement",
            biz_date="2026-07-10",
        )
        assert job.status == "completed"
        assert job.discrepancy_count >= 0

    def test_accounting_scene_runs_with_ml(self, tmp_path) -> None:
        engine = ReconciliationEngine()
        generator = TestDataGenerator(engine.storage)
        all_data = generator.generate_all(biz_date="2026-07-10", period="2026-07")
        records_a, records_b = all_data[SceneType.ACCOUNTING.value]

        job = engine.reconcile(
            scene_type=SceneType.ACCOUNTING,
            records_a=records_a,
            records_b=records_b,
            source_a="accrued_system",
            source_b="actual_system",
            biz_date="2026-07",
            period="2026-07",
        )
        assert job.status == "completed"
        assert job.discrepancy_count >= 0

    def test_build_reconciliation_df(self) -> None:
        engine = ReconciliationEngine()
        matched = [
            (
                {"order_id": "ORD001", "amount": 100.0, "channel": "ALIPAY", "currency": "CNY", "pay_time": "2026-07-10T10:00:00", "status": "SUCCESS"},
                {"order_id": "ORD001", "amount": 100.0, "channel": "ALIPAY", "currency": "CNY", "pay_time": "2026-07-10T10:00:00", "status": "SUCCESS"},
            )
        ]
        df = engine._build_reconciliation_df(
            SceneType.INTERNAL,
            "2026-07-10",
            matched,
            [],
            [],
            [],
        )
        assert len(df) == 1
        assert df.iloc[0]["amount_a"] == 100.0
        assert df.iloc[0]["amount_b"] == 100.0

    def test_anomaly_to_discrepancy(self) -> None:
        from core.models import AnomalyResult, Severity
        from module_c.models import DiscrepancyType, Severity as ModuleSeverity

        engine = ReconciliationEngine()
        anomaly = AnomalyResult(
            detector_name="CaliberClusterDetector",
            anomaly_type="CALIBER_PATTERN",
            severity=Severity.P2,
            confidence=0.8,
            description="测试口径模式",
            suggested_action="人工确认",
        )
        d = engine._anomaly_to_discrepancy("TEST-JOB", SceneType.EXTERNAL_TRADE, anomaly)
        assert d is not None
        assert d.discrepancy_type == DiscrepancyType.CALIBER_MISMATCH
        assert d.severity == ModuleSeverity.P2
        assert d.rule_triggered == "ML:CaliberClusterDetector"
