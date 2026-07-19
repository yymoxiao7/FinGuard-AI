#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tests/test_router.py — finguard/router 测试

覆盖：
  1. 月份提取
  2. 意图路由（general / nl2sql / monthly）
  3. 会话历史管理
"""
from __future__ import annotations

import sys
import os
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from finguard.router.query_router import QueryRouter, _extract_month_from_query
from finguard.router.app import reset_session, get_history


class TestMonthExtraction(unittest.TestCase):
    """月份提取规则测试。"""

    def test_full_year_month(self):
        self.assertEqual(_extract_month_from_query("2024年11月月结报告"), "2024-11")

    def test_dash_format(self):
        self.assertEqual(_extract_month_from_query("2024-11 收入"), "2024-11")

    def test_only_month(self):
        self.assertEqual(_extract_month_from_query("11月数据"), "2024-11")

    def test_last_month(self):
        self.assertEqual(_extract_month_from_query("上个月"), "2024-10")

    def test_this_month(self):
        self.assertEqual(_extract_month_from_query("本月"), "2024-11")


class TestQueryRouter(unittest.TestCase):
    """QueryRouter 路由测试。"""

    @classmethod
    def setUpClass(cls):
        cls.router = QueryRouter(
            db_path=str(PROJECT_ROOT / "data" / "finance.db"),
            rag_persist_dir="/tmp/finguard_router_test_rag",
        )

    def test_route_general_greeting(self):
        result = self.router.route("你好", session_id="test_general")
        self.assertEqual(result["intent"], "general")
        self.assertIn("FinGuard-AI", result["answer"])

    def test_route_nl2sql(self):
        result = self.router.route("苹果渠道2024年11月收入是多少", session_id="test_nl2sql")
        self.assertEqual(result["intent"], "nl2sql")
        self.assertIn("data", result)
        self.assertIn("sources", result)
        self.assertTrue(len(result["answer"]) > 0)

    def test_route_monthly(self):
        result = self.router.route("生成2024年11月月结报告", session_id="test_monthly")
        self.assertEqual(result["intent"], "monthly")
        self.assertIn("report_path", result["data"])
        self.assertIn("p0_count", result["data"])

    def test_session_history(self):
        sid = "test_history"
        self.router.route("你好", session_id=sid)
        self.router.route("苹果渠道收入", session_id=sid)
        history = self.router.session_mgr.get_history(sid, turns=5)
        self.assertGreaterEqual(len(history), 2)


class TestAppFunctions(unittest.TestCase):
    """app.py 对外函数测试。"""

    def test_reset_and_get_history(self):
        sid = "test_app_session"
        reset_session(sid)
        history = get_history(sid)
        self.assertEqual(history, [])


def run_tests():
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(TestMonthExtraction))
    suite.addTests(loader.loadTestsFromTestCase(TestQueryRouter))
    suite.addTests(loader.loadTestsFromTestCase(TestAppFunctions))
    runner = unittest.TextTestRunner(verbosity=2)
    return runner.run(suite).wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
