"""
demo_rag.py

RAG 财务智能问答演示。
"""
from __future__ import annotations

from core.rag.pipeline import RAGPipeline


TEST_QUERIES = [
    "苹果渠道最近有什么问题",
    "外部资金对账里汇率执行差异在什么情况下会降级",
    "账务口径对账中已实现汇兑损益怎么计算",
]


def main() -> None:
    print("=" * 60)
    print("🛡️  FinGuard RAG 财务智能问答演示")
    print("=" * 60)

    rag = RAGPipeline(persist_dir="./data/rag_index")

    for question in TEST_QUERIES:
        print(f"\n🔍 问题: {question}")
        print("-" * 50)
        result = rag.run(question, session_id="demo")
        print(f"  成功: {result['success']}")
        print(f"  降级: {result['fallback']}")
        print(f"  置信度: {result['confidence']:.2f}")
        print(f"  💬 {result['answer'][:300]}...")
        print(f"  📚 来源: {', '.join([s.get('source', '未知') for s in result['sources'][:3]])}")

    print("\n" + "=" * 60)
    print("✅ RAG 演示完成")


if __name__ == "__main__":
    main()
