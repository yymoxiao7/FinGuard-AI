#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
chat.py — FinGuard-AI 统一对话入口

整合 NL2SQL + RAG + 月度对账，通过意图路由自动分发。

运行方式：
    cd /Users/mirana/Documents/UGit/pythonProject/FinGuard-AI
    python3 chat.py

指令：
    /help     显示帮助
    /quit     退出
    /history  查看对话历史
    /clear    清空对话历史
    /schema   查看数据库 Schema（含语义注释）

示例问题：
    苹果渠道2024年11月收入（NL2SQL 查询）
    汇率最近有什么异常（RAG 报告）
    生成2024年11月月结报告（月度对账）
    苹果渠道收入怎么样，有什么问题（Mixed 混合）
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from finguard.router.app import ask, reset_session


def safe_input(prompt: str) -> str:
    """安全读取用户输入，兼容 macOS 终端编码问题"""
    print(prompt, end="", flush=True)
    raw = sys.stdin.buffer.readline()
    return raw.decode("utf-8", errors="replace").strip()


def print_banner():
    print("=" * 70)
    print("🤖 FinGuard-AI 智能对话入口")
    print("   NL2SQL 查询 | RAG 分析 | 月度对账 — 自动路由")
    print("   输入 /help 查看指令，直接提问即可")
    print("=" * 70)


def print_help():
    print("""
指令：
    /help     显示本帮助
    /quit     退出程序
    /history  查看当前对话历史
    /clear    清空对话历史
    /schema   查看数据库 Schema（含语义注释，自动生成）

问题类型示例：
    【NL2SQL 数据查询】
    • 苹果渠道2024年11月收入是多少
    • 各渠道收入占比
    • 订单量最多的渠道是哪个

    【RAG 报告分析】
    • 汇率最近有什么异常
    • 苹果渠道最近有什么问题
    • 对账差异有哪些

    【月度对账】
    • 生成2024年11月月结报告
    • 跑一下2024-12月结

    【Mixed 混合】
    • 苹果渠道收入怎么样，有什么问题
    • 各渠道收入占比，以及异常趋势
""")


def print_schema():
    """显示带语义注释的数据库 Schema"""
    from finguard.nl2sql.schema_manager import build_schema_registry, get_all_ddl
    print("\n📋 数据库 Schema（含语义注释）")
    print("-" * 70)
    registry = build_schema_registry()
    for table_name, info in registry["tables"].items():
        print(f"\n【表: {table_name}】")
        print(f"  {info['ddl']}")
    print("-" * 70)
    print("\n💡 语义注释说明：")
    print("  amount /* 金额（单位：分，查询时除以100转元）*/")
    print("  channel /* 渠道（取值：apple=苹果、android=安卓、web=网页）*/")
    print("  created_at /* 时间戳字段，支持按年月日筛选 */")


def main():
    print_banner()

    session_id = "interactive_user"
    print(f"✅ 路由引擎已就绪 | 会话 ID: {session_id}")
    print("-" * 70)

    while True:
        try:
            user_input = safe_input("\n❯ ")
        except (EOFError, KeyboardInterrupt):
            print("\n👋 再见")
            break

        if not user_input:
            continue

        # 指令处理
        if user_input.startswith("/"):
            cmd = user_input.split()[0].lower()

            if cmd == "/quit":
                print("👋 再见")
                break
            elif cmd == "/help":
                print_help()
            elif cmd == "/history":
                print("\n📜 对话历史暂不支持显示，可通过 /schema 查看 Schema")
            elif cmd == "/clear":
                reset_session(session_id)
                print("  🧹 对话历史已清空")
            elif cmd == "/schema":
                print_schema()
            else:
                print(f"  未知指令: {cmd}，输入 /help 查看帮助")
            continue

        # 查询处理
        print(f"\n🔍 意图识别中...")
        result = ask(user_input, session_id=session_id)

        print(f"📌 路由结果: {result['intent']}")
        print(f"⏱️  {result['execution_time_ms']:.0f}ms")

        if result.get("warnings"):
            for w in result["warnings"]:
                print(f"⚠️  {w}")

        print(f"\n💬 {result['answer']}")

        if result.get("sources"):
            print(f"\n📚 来源:")
            for s in result["sources"][:5]:
                print(f"  • {s}")


if __name__ == "__main__":
    main()
