#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tests/test_monthly_settlement.py — 月结模块测试

覆盖：
  1. 数据生成器
  2. 关联匹配
  3. 财务计算
  4. L1 预测
  5. ML 检测
  6. 异常汇总
  7. 核对
  8. 报告生成
  9. 完整 pipeline
"""
from __future__ import annotations

import sys
import os
import unittest
import tempfile
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from finguard.monthly_settlement import (
    data_generator,
    matcher,
    calculator,
    predictor,
    ml_detector,
    anomaly_detector,
    reconciler,
    report_generator,
    monthly_pipeline,
)


class TestMonthlySettlement(unittest.TestCase):
    """月结各子模块测试。"""

    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.mkdtemp(prefix="finguard_monthly_test_")
        cls.db_path = Path(cls.tmp_dir) / "monthly_settlement_test.db"
        data_generator.generate_all(cls.db_path, force=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp_dir, ignore_errors=True)

    def test_data_generator(self):
        self.assertTrue(self.db_path.exists())

    def test_matcher(self):
        result = matcher.run("2024-11", str(self.db_path))
        self.assertGreater(result["txn_count"], 0)
        self.assertGreaterEqual(result["matched_count"], 0)
        self.assertIn("channel_stats", result)

    def test_calculator(self):
        matcher.run("2024-11", str(self.db_path))
        result = calculator.run("2024-11", str(self.db_path))
        self.assertIn("updated", result)
        self.assertGreater(result["updated"], 0)

    def test_predictor(self):
        matcher.run("2024-11", str(self.db_path))
        calculator.run("2024-11", str(self.db_path))
        result = predictor.predict("2024-11", str(self.db_path))
        self.assertIn("month", result)
        self.assertIn("count_range", result)
        self.assertIn("amount_range", result)
        self.assertIn("match_rate_expected", result)

    def test_ml_detector(self):
        matcher.run("2024-11", str(self.db_path))
        calculator.run("2024-11", str(self.db_path))
        result = ml_detector.run("2024-11", str(self.db_path))
        self.assertIn("updated", result)
        self.assertIn("high_confidence", result)
        self.assertIn("low_confidence", result)

    def test_anomaly_detector(self):
        matcher.run("2024-11", str(self.db_path))
        calculator.run("2024-11", str(self.db_path))
        predictor.predict("2024-11", str(self.db_path))
        ml_detector.run("2024-11", str(self.db_path))
        result = anomaly_detector.run("2024-11", str(self.db_path))
        self.assertIn("anomalies", result)

    def test_reconciler(self):
        matcher.run("2024-11", str(self.db_path))
        calculator.run("2024-11", str(self.db_path))
        result = reconciler.run("2024-11", str(self.db_path), "2024-10")
        self.assertIn("checks", result)

    def test_report_generator(self):
        matcher.run("2024-11", str(self.db_path))
        calculator.run("2024-11", str(self.db_path))
        report_data = report_generator.run("2024-11", str(self.db_path))
        self.assertIn("month", report_data)
        self.assertEqual(report_data["month"], "2024-11")

    def test_full_pipeline(self):
        result = monthly_pipeline.run_monthly_settlement("2024-11", str(self.db_path))
        self.assertIn("report_path", result)
        self.assertTrue(Path(result["report_path"]).exists())


def run_tests():
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(TestMonthlySettlement))
    runner = unittest.TextTestRunner(verbosity=2)
    return runner.run(suite).wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
