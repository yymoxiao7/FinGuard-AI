"""
schema_manager.py — Step 0: Schema 准备

1. 连接 SQLite，PRAGMA table_info 读取表结构
2. 格式化为标准 CREATE TABLE DDL
3. 输出 schema_registry.json（记录已注册表、字段注释状态）
4. 同时输出纯文本 schema 供 LLM/Vanna 使用
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from finguard.nl2sql.config import DATA_DIR, DB_PATH

# ── 语义映射层：数据库字段 ↔ 自然语言 ──
# 不是硬编码 DDL，而是给 DDL 自动添加语义注释，让 LLM 理解业务含义

SEMANTIC_FIELD_MAP: dict[str, dict[str, str]] = {
    "revenue": {
        "amount": "金额（单位：分，查询时除以100转元）",
        "channel": "渠道（取值：apple=苹果、android=安卓、web=网页）",
        "status": "状态（settled=已结算，pending=待结算）",
        "created_at": "时间（时间戳，支持按年月日筛选）",
    },
    "orders": {
        "amount": "订单金额（单位：分，查询时除以100转元）",
        "channel": "渠道（取值：apple=苹果、android=安卓、web=网页）",
        "status": "订单状态（pending=待支付、paid=已支付、shipped=已发货、completed=已完成、refunded=已退款）",
        "created_at": "下单时间（时间戳，支持按年月日筛选）",
    },
    "expenses": {
        "amount": "费用金额（单位：分，查询时除以100转元）",
        "type": "费用类型（it=技术、operation=运营、market=市场、salary=人力）",
        "department": "部门编码",
        "created_at": "记录时间（时间戳，支持按年月日筛选）",
    },
}

TABLE_BUSINESS_NAMES: dict[str, str] = {
    "revenue": "收入表",
    "orders": "订单表",
    "expenses": "费用表",
}

BUSINESS_DOCS: dict[str, str] = {
    "revenue": """
revenue 表存储渠道收入数据。
- amount 字段单位是【分】，查询时必须除以 100 转换为【元】显示
- 只有 status='settled' 的记录才计入正式收入
- channel 取值范围：apple, android, web
- 典型查询：各渠道收入汇总、收入趋势、收入占比
""",
    "orders": """
orders 表存储订单数据。
- amount 字段单位是【分】，查询时必须除以 100 转换为【元】显示
- status 取值：pending(待支付), paid(已支付), shipped(已发货), completed(已完成), refunded(已退款)
- channel 取值范围：apple, android, web
- created_at 是下单时间
- 典型查询：订单量统计、各渠道订单占比、订单状态分布
""",
    "expenses": """
expenses 表存储费用支出数据。
- amount 字段单位是【分】，查询时必须除以 100 转换为【元】显示
- type 取值范围：it(技术), operation(运营), market(市场), salary(人力)
- department 是部门编码，如 DEPT-01, DEPT-02
- 典型查询：各类型费用汇总、各部门费用占比、费用趋势
""",
}


def _get_tables(conn: sqlite3.Connection) -> list[str]:
    """获取数据库中所有用户表名"""
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")
    return [row[0] for row in cursor.fetchall()]


def _get_table_schema(conn: sqlite3.Connection, table_name: str) -> list[dict[str, Any]]:
    """获取单表结构（PRAGMA table_info）"""
    cursor = conn.cursor()
    cursor.execute(f"PRAGMA table_info({table_name})")
    columns = []
    for row in cursor.fetchall():
        # PRAGMA table_info 返回: cid, name, type, notnull, dflt_value, pk
        columns.append({
            "cid": row[0],
            "name": row[1],
            "type": row[2],
            "notnull": bool(row[3]),
            "default": row[4],
            "pk": bool(row[5]),
        })
    return columns


def _build_ddl(table_name: str, columns: list[dict[str, Any]]) -> str:
    """将表结构格式化为标准 CREATE TABLE DDL，嵌入语义注释"""
    business_name = TABLE_BUSINESS_NAMES.get(table_name, table_name)
    semantic_map = SEMANTIC_FIELD_MAP.get(table_name, {})

    lines = [f"CREATE TABLE {table_name} ( /* 业务名称: {business_name} */"]
    col_defs = []
    pk_cols = []

    for col in columns:
        parts = [f"    {col['name']} {col['type']}"]

        # 嵌入语义注释
        if col["name"] in semantic_map:
            parts.append(f"/* {semantic_map[col['name']]} */")
        elif col["name"] == "created_at":
            parts.append("/* 时间戳字段，支持按年月日筛选 */")

        if col["notnull"]:
            parts.append("NOT NULL")
        if col["default"] is not None:
            parts.append(f"DEFAULT {col['default']}")
        if col["pk"]:
            pk_cols.append(col["name"])

        col_defs.append(" ".join(parts))

    if pk_cols:
        col_defs.append(f"    PRIMARY KEY ({', '.join(pk_cols)})")

    lines.append(",\n".join(col_defs))
    lines.append(");")
    return "\n".join(lines)


def build_schema_registry(db_path: str | Path | None = None) -> dict[str, Any]:
    """
    扫描 SQLite 数据库，构建 schema registry。

    Returns:
        {
            "database": str,
            "tables": {
                "table_name": {
                    "ddl": str,
                    "columns": [...],
                    "has_business_doc": bool,
                    "fields_with_comment": list[str],
                    "fields_needing_comment": list[str],
                }
            }
        }
    """
    db_path = db_path or DB_PATH
    conn = sqlite3.connect(str(db_path))

    try:
        tables = _get_tables(conn)
        registry = {
            "database": str(db_path),
            "tables": {},
        }

        for table_name in tables:
            columns = _get_table_schema(conn, table_name)
            ddl = _build_ddl(table_name, columns)

            has_doc = table_name in BUSINESS_DOCS
            # 假设有 business doc 的表，关键字段有注释
            commented_fields = []
            needing_comment = []
            for col in columns:
                if col["name"] in {"amount", "status", "channel", "type", "department", "created_at"}:
                    commented_fields.append(col["name"])
                else:
                    needing_comment.append(col["name"])

            registry["tables"][table_name] = {
                "ddl": ddl,
                "columns": columns,
                "has_business_doc": has_doc,
                "fields_with_comment": commented_fields,
                "fields_needing_comment": needing_comment,
            }

        return registry
    finally:
        conn.close()


def save_registry(registry: dict[str, Any], output_path: str | Path) -> None:
    """保存 schema registry 到 JSON 文件"""
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(registry, f, ensure_ascii=False, indent=2)


def get_all_ddl(registry: dict[str, Any]) -> str:
    """从 registry 提取所有 DDL，拼接成一个大字符串"""
    ddls = []
    for table_name, info in registry["tables"].items():
        ddls.append(info["ddl"])
    return "\n\n".join(ddls)


def get_all_documentation(registry: dict[str, Any]) -> list[str]:
    """获取有 business doc 的表的文档列表"""
    docs = []
    for table_name in registry["tables"]:
        if table_name in BUSINESS_DOCS:
            docs.append(f"-- {table_name}\n{BUSINESS_DOCS[table_name].strip()}")
    return docs


if __name__ == "__main__":
    # 自测
    reg = build_schema_registry()
    out = Path(__file__).parent / "schema_registry.json"
    save_registry(reg, out)
    print(f"✅ Schema registry 已保存到: {out}")
    print(f"📊 共扫描 {len(reg['tables'])} 张表")
    for t in reg["tables"]:
        print(f"  - {t}: {len(reg['tables'][t]['columns'])} 列")
