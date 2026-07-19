"""
finguard/nl2sql/pipeline.py

NL2SQL 主流程：意图 → 表检索 → SQL 生成 → 校验 → 执行 → 核验。
"""
from __future__ import annotations

from typing import Any

from finguard.nl2sql.config import DB_PATH
from finguard.nl2sql.schema_manager import build_schema_registry, get_all_ddl
from finguard.nl2sql.table_retrieval import retrieve_tables
from finguard.nl2sql.sql_generator import generate_sql
from finguard.nl2sql.sql_validator import validate_sql
from finguard.nl2sql.sql_executor import SQLExecutor
from finguard.nl2sql.post_query_verifier import PostQueryVerifier


class NL2SQLPipeline:
    """NL2SQL 流水线。"""

    def __init__(self, db_path: str | None = None) -> None:
        self.db_path = db_path or str(DB_PATH)
        self.registry: dict[str, Any] = {}
        self.schema_text = ""
        self.executor = SQLExecutor(self.db_path)
        self.verifier = PostQueryVerifier()

    def train_schema(self, registry: dict[str, Any] | None = None) -> None:
        """加载 Schema（模拟 Vanna 的 train 语义）。"""
        self.registry = registry or build_schema_registry(self.db_path)
        self.schema_text = get_all_ddl(self.registry)

    def run(self, question: str) -> dict[str, Any]:
        """
        执行完整 NL2SQL 流程。

        Returns:
            {
                "sql_generated": {"success": bool, "sql": str, ...},
                "execution": {"success": bool, "rows": list, ...},
                "verification": {"success": bool, "formatted_output": str, ...},
                "tables": list,
            }
        """
        # 1. 表检索
        tables = retrieve_tables(question, self.registry)

        # 2. SQL 生成
        sql_gen = generate_sql(question, self.schema_text, tables)

        # 3. SQL 校验
        allowed_tables = [t["table"] for t in tables]
        validation = validate_sql(sql_gen.get("sql", ""), allowed_tables)

        if not validation["valid"]:
            return {
                "sql_generated": {**sql_gen, "success": False, "error": validation["error"]},
                "execution": {"success": False, "rows": [], "columns": [], "error": validation["error"]},
                "verification": {"success": False, "formatted_output": "", "confidence": 0.0},
                "tables": tables,
            }

        # 4. SQL 执行
        exec_result = self.executor.execute(sql_gen["sql"])

        # 5. 查后核验
        verify_result = self.verifier.verify(
            question=question,
            sql=sql_gen["sql"],
            result_rows=exec_result.get("rows", []),
            result_columns=exec_result.get("columns", []),
        )

        return {
            "sql_generated": {**sql_gen, "success": True, "error": ""},
            "execution": exec_result,
            "verification": verify_result,
            "tables": tables,
        }

    def run_with_output(self, question: str) -> str:
        """直接返回格式化后的自然语言结果。"""
        result = self.run(question)
        if not result["sql_generated"].get("success"):
            return f"SQL 生成失败: {result['sql_generated'].get('error', '未知错误')}"
        if not result["execution"].get("success"):
            return f"SQL 执行失败: {result['execution'].get('error', '未知错误')}"
        return result["verification"].get("formatted_output", "")
