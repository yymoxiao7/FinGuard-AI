#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tests/test_nl2sql.py — NL2SQL 模块测试

覆盖：
  1. Schema 构建
  2. 表检索
  3. SQL 生成（mock）
  4. SQL 校验（禁止关键字拦截）
  5. SQL 执行
  6. 完整 pipeline
"""
from __future__ import annotations

import sys
import os
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from finguard.nl2sql.schema_manager import build_schema_registry, get_all_ddl
from finguard.nl2sql.table_retrieval import retrieve_tables
from finguard.nl2sql.sql_generator import generate_sql
from finguard.nl2sql.sql_validator import validate_sql
from finguard.nl2sql.sql_executor import SQLExecutor
from finguard.nl2sql.pipeline import NL2SQLPipeline


DB_PATH = PROJECT_ROOT / "data" / "finance.db"


class TestSchemaManager(unittest.TestCase):
    """Schema 管理测试。"""

    def test_build_registry(self):
        registry = build_schema_registry(DB_PATH)
        self.assertIn("tables", registry)
        self.assertGreater(len(registry["tables"]), 0)

    def test_get_all_ddl(self):
        registry = build_schema_registry(DB_PATH)
        ddl = get_all_ddl(registry)
        self.assertIn("CREATE TABLE", ddl)


class TestTableRetrieval(unittest.TestCase):
    """表检索测试。"""

    def test_retrieve_revenue(self):
        registry = build_schema_registry(DB_PATH)
        tables = retrieve_tables("苹果渠道收入是多少", registry)
        table_names = [t["table"] for t in tables]
        self.assertIn("revenue", table_names)

    def test_retrieve_orders(self):
        registry = build_schema_registry(DB_PATH)
        tables = retrieve_tables("订单量统计", registry)
        table_names = [t["table"] for t in tables]
        self.assertIn("orders", table_names)


class TestSQLGenerator(unittest.TestCase):
    """SQL 生成测试。"""

    def test_mock_revenue_sql(self):
        result = generate_sql("苹果渠道收入", "", [])
        self.assertTrue(result["success"])
        self.assertIn("SELECT", result["sql"].upper())
        self.assertIn("apple", result["sql"])

    def test_mock_orders_sql(self):
        result = generate_sql("订单总数", "", [])
        self.assertTrue(result["success"])
        self.assertIn("SELECT", result["sql"].upper())
        self.assertIn("orders", result["sql"])


class TestSQLValidator(unittest.TestCase):
    """SQL 校验测试。"""

    def test_valid_select(self):
        result = validate_sql("SELECT * FROM revenue", ["revenue"])
        self.assertTrue(result["valid"])

    def test_block_delete(self):
        result = validate_sql("DELETE FROM revenue", ["revenue"])
        self.assertFalse(result["valid"])
        self.assertIn("DELETE", result["error"])

    def test_block_non_select(self):
        result = validate_sql("UPDATE revenue SET amount=0", ["revenue"])
        self.assertFalse(result["valid"])


class TestSQLExecutor(unittest.TestCase):
    """SQL 执行测试。"""

    def test_execute_query(self):
        executor = SQLExecutor(DB_PATH)
        result = executor.execute("SELECT COUNT(*) as cnt FROM revenue")
        self.assertTrue(result["success"])
        self.assertEqual(len(result["rows"]), 1)
        self.assertIn("cnt", result["columns"])


class TestNL2SQLPipeline(unittest.TestCase):
    """完整 pipeline 测试。"""

    @classmethod
    def setUpClass(cls):
        cls.pipeline = NL2SQLPipeline(db_path=str(DB_PATH))
        cls.pipeline.train_schema()

    def test_run_revenue_question(self):
        result = self.pipeline.run("苹果渠道收入是多少")
        self.assertTrue(result["sql_generated"].get("success"))
        self.assertTrue(result["execution"].get("success"))
        self.assertGreater(len(result["execution"]["rows"]), 0)

    def test_run_with_output(self):
        output = self.pipeline.run_with_output("收入是多少")
        self.assertIsInstance(output, str)
        self.assertGreater(len(output), 0)


def run_tests():
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    for cls in [
        TestSchemaManager,
        TestTableRetrieval,
        TestSQLGenerator,
        TestSQLValidator,
        TestSQLExecutor,
        TestNL2SQLPipeline,
    ]:
        suite.addTests(loader.loadTestsFromTestCase(cls))
    runner = unittest.TextTestRunner(verbosity=2)
    return runner.run(suite).wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
