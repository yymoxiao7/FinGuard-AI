"""
core/rag/pipeline.py

RAGPipeline 包装 RAGEngine，提供统一接口。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from core.rag.engine import RAGEngine
from core.rag.models import QAResponse


class RAGPipeline:
    """RAG 流程封装。"""

    def __init__(self, persist_dir: str = "./data/rag_index") -> None:
        self.persist_dir = persist_dir
        self.engine = RAGEngine(persist_dir=persist_dir)
        self._load_default_docs()

    def _load_default_docs(self) -> None:
        """加载默认知识库（已有的 .md 报告）。"""
        docs_dir = Path(__file__).resolve().parent.parent.parent / "docs"
        if docs_dir.exists():
            self.engine.load_from_directory(str(docs_dir), pattern="*.md")

    def run(self, query: str, session_id: str = "default") -> dict[str, Any]:
        """运行 RAG 问答。"""
        resp: QAResponse = self.engine.query(query, session_id=session_id)
        return {
            "success": not resp.fallback or bool(resp.answer),
            "answer": resp.answer,
            "sources": [
                {
                    "content": s.content,
                    "source": s.source,
                    "doc_type": s.doc_type,
                }
                for s in resp.sources
            ],
            "confidence": resp.confidence,
            "fallback": resp.fallback,
            "from_cache": resp.from_cache,
        }
