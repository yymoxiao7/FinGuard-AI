"""
finguard/router/session_manager.py

路由层会话历史管理。
"""
from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any


class RouterSessionManager:
    """基于 session_id 的对话历史管理器。"""

    def __init__(self, max_turns: int = 10) -> None:
        self.max_turns = max_turns
        self._sessions: dict[str, deque[dict[str, Any]]] = {}
        self._lock = threading.RLock()

    def add_turn(self, session_id: str, role: str, content: str) -> None:
        """添加一轮对话。"""
        with self._lock:
            if session_id not in self._sessions:
                self._sessions[session_id] = deque(maxlen=self.max_turns)
            self._sessions[session_id].append({
                "role": role,
                "content": content,
                "timestamp": time.time(),
            })

    def get_history(self, session_id: str, turns: int = 5) -> list[dict[str, Any]]:
        """获取最近 N 轮对话。"""
        with self._lock:
            history = self._sessions.get(session_id, deque())
        return [
            {"role": h["role"], "content": h["content"]}
            for h in list(history)[-turns:]
        ]

    def clear_session(self, session_id: str) -> None:
        """清空指定会话。"""
        with self._lock:
            self._sessions.pop(session_id, None)

    def clear_all(self) -> None:
        """清空所有会话。"""
        with self._lock:
            self._sessions.clear()
