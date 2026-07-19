#!/usr/bin/env python3
"""
FinGuard-AI 统一入口 CLI

整合所有已验证模块：
  - NL2SQL 双 LLM 架构（查前分析 → SQL 生成 → 查后核验）
  - RAG 财务智能问答
  - 月度对账全链路

用法：
    python main.py --help
    python main.py nl2sql          # 运行 NL2SQL 交互式查询
    python main.py nl2sql --demo   # 运行双 LLM 演示
    python main.py rag             # 运行 RAG 问答演示
    python main.py recon --month 2024-11  # 运行月度对账
    python main.py all             # 顺序运行所有演示
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def run_nl2sql_demo():
    """运行 NL2SQL 双 LLM 演示"""
    from finguard.nl2sql.pipeline import NL2SQLPipeline
    from finguard.nl2sql.schema_manager import build_schema_registry, get_all_ddl
    from finguard.nl2sql.pre_query_analyzer import PreQueryAnalyzer
    from finguard.nl2sql.post_query_verifier import PostQueryVerifier

    print("=" * 70)
    print("🛡️  FinGuard NL2SQL 双 LLM 架构演示")
    print("=" * 70)

    registry = build_schema_registry()
    schema_text = get_all_ddl(registry)
    pipeline = NL2SQLPipeline()
    pipeline.train_schema(registry)

    analyzer = PreQueryAnalyzer()
    verifier = PostQueryVerifier()

    test_cases = [
        "苹果渠道2024年11月收入",
        "平台A2024年11月收入",
        "苹果渠道2026年2月收入",
        "各渠道收入占比",
    ]

    for question in test_cases:
        print(f"\n🔍 问题: {question}")
        print("-" * 50)

        # Layer 1: 查前分析
        pre = analyzer.analyze(question, schema_text)
        if not pre["can_answer"]:
            print(f"  ⛔ 拦截: {pre['reason']}")
            print(f"  💡 建议: {pre['clarification']}")
            continue
        print(f"  ✅ Layer 1 通过: {pre['intent_summary']}")

        # Layer 2: NL2SQL
        result = pipeline.run(question)
        sql_gen = result.get("sql_generated", {})
        if not sql_gen.get("success"):
            print(f"  ❌ SQL 生成失败: {sql_gen.get('error', '')}")
            continue
        print(f"  📝 SQL: {sql_gen['sql']}")

        exec_r = result.get("execution", {})
        if not exec_r.get("success"):
            print(f"  ❌ 执行失败: {exec_r.get('error', '')}")
            continue
        print(f"  ✅ 执行成功 | {len(exec_r.get('rows', []))} 行")

        # Layer 3: 查后核验
        verify = verifier.verify(
            question=question,
            sql=sql_gen["sql"],
            result_rows=exec_r.get("rows", []),
            result_columns=exec_r.get("columns", []),
        )
        print(f"  ✅ Layer 3 通过: 置信度 {verify['confidence']:.0%}")
        print(f"  💬 {verify['formatted_output'][:100]}...")

    print("\n" + "=" * 70)
    print("✅ NL2SQL 演示完成")


def run_nl2sql_interactive():
    """交互式 NL2SQL 查询"""
    from finguard.nl2sql.pipeline import NL2SQLPipeline
    from finguard.nl2sql.schema_manager import build_schema_registry, get_all_ddl
    from finguard.nl2sql.pre_query_analyzer import PreQueryAnalyzer
    from finguard.nl2sql.post_query_verifier import PostQueryVerifier

    print("🛡️  FinGuard NL2SQL 交互式查询（输入 'quit' 退出）")
    print("-" * 50)

    registry = build_schema_registry()
    schema_text = get_all_ddl(registry)
    pipeline = NL2SQLPipeline()
    pipeline.train_schema(registry)

    analyzer = PreQueryAnalyzer()
    verifier = PostQueryVerifier()

    while True:
        question = input("\n❓ 请输入问题: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue

        # Layer 1
        pre = analyzer.analyze(question, schema_text)
        if not pre["can_answer"]:
            print(f"⛔ 无法回答: {pre['reason']}")
            print(f"💡 {pre['clarification']}")
            continue

        # Layer 2
        result = pipeline.run(question)
        sql_gen = result.get("sql_generated", {})
        if not sql_gen.get("success"):
            print(f"❌ SQL 生成失败: {sql_gen.get('error', '')}")
            continue

        exec_r = result.get("execution", {})
        if not exec_r.get("success"):
            print(f"❌ 执行失败: {exec_r.get('error', '')}")
            continue

        # Layer 3
        verify = verifier.verify(
            question=question,
            sql=sql_gen["sql"],
            result_rows=exec_r.get("rows", []),
            result_columns=exec_r.get("columns", []),
        )
        print(f"\n💬 {verify['formatted_output']}")


def run_rag_demo():
    """运行 RAG 演示"""
    from demo_rag import main as rag_main
    rag_main()


def run_recon(month: str | None = None):
    """运行月度对账"""
    from finguard.monthly_settlement.monthly_pipeline import MonthlySettlementPipeline

    pipeline = MonthlySettlementPipeline()
    db_path = PROJECT_ROOT / "data" / "monthly_settlement.db"

    if month:
        print(f"🔄 运行 {month} 月度对账...")
        result = pipeline.run_monthly_settlement(month, db_path)
        print(f"✅ {month} 对账完成")
        print(f"   报告: {result.get('report_path', 'N/A')}")
    else:
        # 默认运行 2024-11
        print("🔄 运行 2024-11 月度对账...")
        result = pipeline.run_monthly_settlement("2024-11", db_path)
        print(f"✅ 对账完成")
        print(f"   报告: {result.get('report_path', 'N/A')}")


def run_all_demos():
    """顺序运行所有演示"""
    print("\n" + "=" * 70)
    print("🚀 FinGuard-AI 全模块演示")
    print("=" * 70)

    print("\n【1/3】NL2SQL 双 LLM 架构")
    run_nl2sql_demo()

    print("\n【2/3】RAG 财务智能问答")
    run_rag_demo()

    print("\n【3/3】月度对账全链路")
    run_recon("2024-11")

    print("\n" + "=" * 70)
    print("🎉 所有演示完成！")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="FinGuard-AI 统一入口",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py nl2sql          # 交互式 NL2SQL 查询
  python main.py nl2sql --demo   # 运行预设测试用例
  python main.py rag             # RAG 问答演示
  python main.py recon           # 月度对账（默认2024-11）
  python main.py all             # 运行所有演示
        """,
    )
    subparsers = parser.add_subparsers(dest="command", help="可用模块")

    # NL2SQL
    nl2sql_parser = subparsers.add_parser("nl2sql", help="NL2SQL 自然语言转 SQL")
    nl2sql_parser.add_argument("--demo", action="store_true", help="运行演示模式（预设测试用例）")

    # RAG
    subparsers.add_parser("rag", help="RAG 财务智能问答")

    # Recon
    recon_parser = subparsers.add_parser("recon", help="月度对账全链路")
    recon_parser.add_argument("--month", default="2024-11", help="对账月份（默认 2024-11）")

    # All
    subparsers.add_parser("all", help="顺序运行所有演示")

    args = parser.parse_args()

    if args.command == "nl2sql":
        if args.demo:
            run_nl2sql_demo()
        else:
            run_nl2sql_interactive()
    elif args.command == "rag":
        run_rag_demo()
    elif args.command == "recon":
        run_recon(args.month)
    elif args.command == "all":
        run_all_demos()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
