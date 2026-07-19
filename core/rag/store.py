"""
core/rag/store.py

文档存储与混合检索（TF-IDF + Jaccard + RRF）。
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import jieba
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from core.rag.models import DocChunk


def _tokenize(text: str) -> list[str]:
    """中文分词 + 英文/数字拆分。"""
    text = re.sub(r"[^\w\u4e00-\u9fa5]", " ", text)
    tokens = []
    for part in text.split():
        if re.search(r"[\u4e00-\u9fa5]", part):
            tokens.extend(jieba.lcut(part))
        else:
            tokens.append(part.lower())
    return [t.strip() for t in tokens if t.strip()]


class DocumentStore:
    """基于 TF-IDF + Jaccard 的文档存储与检索。"""

    def __init__(self, persist_dir: str = "./data/rag_index") -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        self._chunks: list[DocChunk] = []
        self._tfidf_vectorizer: TfidfVectorizer | None = None
        self._tfidf_matrix: Any = None
        self._loaded = False

    def _load(self) -> None:
        """尝试从本地加载已持久化的文档。"""
        if self._loaded:
            return

        docs_file = self.persist_dir / "docs.json"
        if docs_file.exists():
            try:
                with open(docs_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self._chunks = [DocChunk(**item) for item in data]
                self._rebuild_tfidf()
            except Exception as exc:
                print(f"⚠️ 加载 RAG 索引失败: {exc}")

        self._loaded = True

    def _save(self) -> None:
        """持久化文档。"""
        docs_file = self.persist_dir / "docs.json"
        data = []
        for chunk in self._chunks:
            data.append({
                "text": chunk.text,
                "source": chunk.source,
                "doc_type": chunk.doc_type,
                "doc_id": chunk.doc_id,
                "metadata": chunk.metadata,
            })
        with open(docs_file, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _rebuild_tfidf(self) -> None:
        if not self._chunks:
            return
        self._tfidf_vectorizer = TfidfVectorizer(
            tokenizer=_tokenize,
            preprocessor=lambda x: x,
            token_pattern=None,
        )
        self._tfidf_matrix = self._tfidf_vectorizer.fit_transform([c.text for c in self._chunks])

    def _stable_id(self, text: str, source: str) -> str:
        return hashlib.md5(f"{source}::{text}".encode("utf-8")).hexdigest()[:16]

    def add_documents(
        self,
        texts: list[str],
        metadatas: list[dict[str, Any]] | None = None,
        doc_type: str = "report",
    ) -> int:
        """添加文档。"""
        self._load()
        metadatas = metadatas or [{} for _ in texts]

        for text, meta in zip(texts, metadatas):
            source = meta.get("source", "unknown")
            chunk = DocChunk(
                text=text,
                source=source,
                doc_type=doc_type,
                doc_id=self._stable_id(text, source),
                metadata=meta,
            )
            self._chunks.append(chunk)

        self._rebuild_tfidf()
        self._save()
        return len(texts)

    def _tfidf_search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        if self._tfidf_vectorizer is None or self._tfidf_matrix is None:
            return []
        query_vec = self._tfidf_vectorizer.transform([query])
        scores = np.asarray(query_vec.dot(self._tfidf_matrix.T).toarray()).flatten()
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(int(idx), float(scores[idx])) for idx in top_indices if float(scores[idx]) > 0]

    @staticmethod
    def _jaccard_similarity(a: set[str], b: set[str]) -> float:
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

    def _jaccard_search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        query_tokens = set(_tokenize(query))
        if not query_tokens:
            return []
        scores = []
        for idx, chunk in enumerate(self._chunks):
            chunk_tokens = set(_tokenize(chunk.text))
            score = self._jaccard_similarity(query_tokens, chunk_tokens)
            if score > 0:
                scores.append((idx, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def hybrid_search(self, query: str, top_k: int = 5) -> list[tuple[DocChunk, float]]:
        """TF-IDF + Jaccard + RRF 融合检索。"""
        self._load()
        if not self._chunks:
            return []

        tfidf_results = self._tfidf_search(query, top_k * 2)
        jaccard_results = self._jaccard_search(query, top_k * 2)

        rrf_k = 60
        scores: dict[int, float] = {}

        for rank, (idx, _) in enumerate(tfidf_results, start=1):
            scores[idx] = scores.get(idx, 0.0) + 0.7 / (rrf_k + rank)

        for rank, (idx, _) in enumerate(jaccard_results, start=1):
            scores[idx] = scores.get(idx, 0.0) + 0.3 / (rrf_k + rank)

        sorted_indices = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [(self._chunks[idx], score) for idx, score in sorted_indices]

    def get_stats(self) -> dict[str, Any]:
        self._load()
        return {
            "total_documents": len(self._chunks),
            "persist_dir": str(self.persist_dir),
        }
