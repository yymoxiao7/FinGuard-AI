"""
finguard/router/app.py

统一对外入口 ask(query, session_id)。
"""
from __future__ import annotations

from typing import Any

from finguard.router.query_router import QueryRouter


# 全局单例
_router: QueryRouter | None = None


def _get_router() -> QueryRouter:
    """懒加载 QueryRouter。"""
    global _router
    if _router is None:
        _router = QueryRouter(
            db_path="./data/finance.db",
            rag_persist_dir="./data/rag_index",
        )
    return _router


def ask(query: str, session_id: str = "default") -> dict[str, Any]:
    """
    统一问答入口。

    Args:
        query: 用户问题
        session_id: 会话 ID

    Returns:
        {
            "query": str,
            "intent": str,
            "answer": str,
            "data": dict,
            "sources": list,
            "warnings": list,
            "execution_time_ms": float,
        }
    """
    router = _get_router()
    return router.route(query, session_id)


def reset_session(session_id: str) -> None:
    """清空指定会话历史。"""
    router = _get_router()
    router.session_mgr.clear_session(session_id)


def get_history(session_id: str, turns: int = 5) -> list[dict[str, Any]]:
    """获取指定会话历史。"""
    router = _get_router()
    return router.session_mgr.get_history(session_id, turns)
