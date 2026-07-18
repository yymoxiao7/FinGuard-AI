#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tests/interactive_rag.py — RAG 交互式测试

运行方式：
    cd /Users/mirana/Documents/UGit/pythonProject/FinGuard-AI
    python3 tests/interactive_rag.py

指令：
    /help          显示帮助
    /quit          退出
    /cache         查看缓存状态
    /history       查看当前对话历史
    /clear         清空对话历史
    /sources       显示上一条回答的来源
    /stats         显示知识库统计
    /load <dir>    加载目录下的 .md 报告到知识库

示例问题：
    这个月汇率有什么异常？
    苹果渠道最近的订单情况如何？
    对账差异有哪些？
    缺失字段率上升了多少？
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.rag.engine import RAGEngine


def safe_input(prompt: str) -> str:
    """安全读取用户输入，兼容 macOS 终端编码问题"""
    print(prompt, end="", flush=True)
    raw = sys.stdin.buffer.readline()
    return raw.decode("utf-8", errors="replace").strip()


def print_banner():
    print("=" * 70)
    print("🤖 FinGuard RAG 交互式测试")
    print("   输入 /help 查看指令，直接提问即可查询知识库")
    print("=" * 70)


def print_help():
    print("""
指令：
    /help          显示本帮助
    /quit          退出程序
    /cache         查看缓存状态
    /history       查看当前对话历史
    /clear         清空对话历史
    /sources       显示上一条回答的来源
    /stats         显示知识库统计
    /load <dir>    加载目录下的 .md 报告到知识库

示例问题：
    这个月汇率有什么异常？
    苹果渠道最近的订单情况如何？
    对账差异有哪些？
    缺失字段率上升了多少？
""")


def main():
    print_banner()

    # 初始化引擎（复用已有索引或创建新索引）
    persist_dir = "./data/rag_index"
    print(f"📚 初始化 RAG 引擎...")
    engine = RAGEngine(persist_dir=persist_dir)

    # 如果索引为空，加载演示数据；如果包含噪声（之前加载的模块报告），清空重建
    stats = engine.get_stats()
    if stats.get("total_chunks", 0) == 0:
        print("  知识库为空，加载演示数据...")
        from tests.test_rag import SAMPLE_DETECTION_REPORTS, SAMPLE_METADATAS
        engine.add_documents(SAMPLE_DETECTION_REPORTS, SAMPLE_METADATAS)
        print(f"  ✅ 已加载 {len(SAMPLE_DETECTION_REPORTS)} 个检测文档")
    else:
        # 检查是否包含模块报告噪声
        all_chunks = engine.store.chunks
        has_noise = any(
            "evaluation_report" in getattr(c, 'source', '') or "detector_comparison" in getattr(c, 'source', '') or "sigma_comparison" in getattr(c, 'source', '')
            for c in all_chunks
        )
        if has_noise:
            print(f"  ⚠️  检测到知识库包含模块报告噪声（{len(all_chunks)} chunks），正在清空重建...")
            import shutil
            shutil.rmtree(persist_dir)
            engine = RAGEngine(persist_dir=persist_dir)
            from tests.test_rag import SAMPLE_DETECTION_REPORTS, SAMPLE_METADATAS
            engine.add_documents(SAMPLE_DETECTION_REPORTS, SAMPLE_METADATAS)
            print(f"  ✅ 已重建，仅加载 {len(SAMPLE_DETECTION_REPORTS)} 个检测文档")
        else:
            print(f"  ✅ 已复用已有索引: {engine.get_stats()}")
    print("-" * 70)

    session_id = "interactive_session"
    last_response = None

    while True:
        try:
            user_input = safe_input("\n❯ ")
        except (EOFError, KeyboardInterrupt):
            print("\n👋 再见")
            break

        if not user_input:
            continue

        # ── 指令处理 ───────────────────────────────
        if user_input.startswith("/"):
            cmd = user_input.split()[0].lower()

            if cmd == "/quit":
                print("👋 再见")
                break

            elif cmd == "/help":
                print_help()

            elif cmd == "/cache":
                c = engine.query_cache
                print(f"📦 L1 QueryCache: size={len(c._cache)} entries")
                e = engine.embedding_cache
                print(f"📦 L2 EmbeddingCache: size={len(e._cache)} entries")

            elif cmd == "/history":
                history = engine.conversation.get_history(session_id)
                if not history:
                    print("  对话历史为空")
                else:
                    for i, turn in enumerate(history, 1):
                        print(f"  {i}. Q: {turn['question'][:50]}...")
                        print(f"     A: {turn['answer'][:50]}...")

            elif cmd == "/clear":
                engine.conversation.clear_history(session_id)
                engine.query_cache.clear()
                print("  🧹 对话历史和缓存已清空")

            elif cmd == "/sources":
                if last_response is None:
                    print("  还没有查询过")
                else:
                    for i, src in enumerate(last_response.sources, 1):
                        print(f"  {i}. [{src.doc_type}] {src.source}")
                        print(f"     {src.content[:100]}...")

            elif cmd == "/stats":
                print(f"  {engine.get_stats()}")

            elif cmd == "/load":
                parts = user_input.split(maxsplit=1)
                if len(parts) < 2:
                    print("  用法: /load <目录路径>")
                else:
                    dir_path = parts[1]
                    n = engine.load_from_directory(dir_path, pattern="*.md")
                    print(f"  ✅ 已加载 {n} 个 Markdown 文件")

            else:
                print(f"  未知指令: {cmd}，输入 /help 查看帮助")

            continue

        # ── 查询处理 ───────────────────────────────
        print(f"\n🔍 查询: {user_input}")
        print("-" * 50)

        start = __import__('time').time()
        response = engine.query(user_input, session_id=session_id)
        elapsed = (__import__('time').time() - start) * 1000

        last_response = response

        # 显示结果
        if not response.guard_passed:
            print(f"🛡️  已拦截: {response.answer}")
        else:
            print(f"💬 {response.answer}")

            if response.fallback:
                print("\n⚠️  注意：当前使用了 LLM 降级策略")

            if not response.fact_verified:
                print(f"\n⚠️  事实校验警告: 存在未验证数据")

        print(f"\n⏱️  {elapsed:.0f}ms | 缓存: {'命中' if response.from_cache else '未命中'} | 置信度: {response.confidence:.2f}")
        print(f"📎 来源: {len(response.sources)} 个")


if __name__ == "__main__":
    main()
