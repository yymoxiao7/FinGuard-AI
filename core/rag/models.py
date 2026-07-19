"""
core/rag/models.py

RAG 数据模型。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class DocChunk:
    """文档片段。"""

    text: str
    source: str
    doc_type: str = "report"
    doc_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SourceDoc:
    """来源文档引用。"""

    content: str
    source: str
    doc_type: str = "report"
    doc_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class QAResponse:
    """问答响应。"""

    answer: str = ""
    sources: list[SourceDoc] = field(default_factory=list)
    confidence: float = 0.0
    fact_verified: bool = True
    from_cache: bool = False
    fallback: bool = False
    guard_passed: bool = True
    processing_time_ms: float = 0.0
    session_id: str = ""
