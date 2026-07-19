"""
core/rag/session.py

RAG 缓存与会话管理。
"""
from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from typing import Any


class QueryCache:
    """L1 query 缓存。"""

    def __init__(self, ttl_seconds: int = 300, max_size: int = 1000) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_size = max_size
        self._store: OrderedDict[str, tuple[Any, float]] = OrderedDict()

    def _key(self, query: str, session_id: str) -> str:
        return hashlib.md5(f"{session_id}::{query}".encode("utf-8")).hexdigest()

    def get(self, query: str, session_id: str) -> Any | None:
        key = self._key(query, session_id)
        if key not in self._store:
            return None
        value, expire_at = self._store[key]
        if time.time() > expire_at:
            del self._store[key]
            return None
        self._store.move_to_end(key)
        return value

    def set(self, query: str, answer: str, session_id: str) -> None:
        key = self._key(query, session_id)
        if len(self._store) >= self.max_size:
            self._store.popitem(last=False)
        self._store[key] = (answer, time.time() + self.ttl_seconds)

    def clear(self) -> None:
        self._store.clear()


class EmbeddingCache:
    """L2 embedding 缓存。"""

    def __init__(self, ttl_seconds: int = 3600) -> None:
        self.ttl_seconds = ttl_seconds
        self._store: dict[str, tuple[Any, float]] = {}

    def get(self, text: str) -> Any | None:
        key = hashlib.md5(text.encode("utf-8")).hexdigest()
        if key not in self._store:
            return None
        value, expire_at = self._store[key]
        if time.time() > expire_at:
            del self._store[key]
            return None
        return value

    def set(self, text: str, embedding: Any) -> None:
        key = hashlib.md5(text.encode("utf-8")).hexdigest()
        self._store[key] = (embedding, time.time() + self.ttl_seconds)

    def clear(self) -> None:
        self._store.clear()


class ConversationManager:
    """对话历史管理。"""

    def __init__(self, max_history: int = 5, cleanup_threshold: int = 10) -> None:
        self.max_history = max_history
        self.cleanup_threshold = cleanup_threshold
        self._sessions: dict[str, list[tuple[str, str]]] = {}

    def add_turn(self, session_id: str, question: str, answer: str) -> None:
        if session_id not in self._sessions:
            self._sessions[session_id] = []
        self._sessions[session_id].append((question, answer))
        if len(self._sessions[session_id]) > self.cleanup_threshold:
            self._sessions[session_id] = self._sessions[session_id][-self.max_history:]

    def get_history(self, session_id: str, turns: int | None = None) -> list[dict[str, str]]:
        """获取指定会话历史。"""
        history = self._sessions.get(session_id, [])
        if turns is not None:
            history = history[-turns:]
        return [{"question": q, "answer": a} for q, a in history]

    def clear_session(self, session_id: str) -> None:
        """清空指定会话历史。"""
        self._sessions.pop(session_id, None)

    def format_history(self, session_id: str) -> str:
        history = self._sessions.get(session_id, [])[-self.max_history:]
        if not history:
            return ""
        lines = []
        for q, a in history:
            lines.append(f"用户: {q}")
            lines.append(f"助手: {a}")
        return "\n".join(lines)
