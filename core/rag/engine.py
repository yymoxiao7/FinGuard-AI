"""
core/rag/engine.py — RAG财务问答主引擎

整合：知识库 → 检索 → 风控 → LLM生成 → 事实校验 → 缓存 → 对话历史
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Optional

from core.rag.models import QAResponse, SourceDoc, DocChunk
from core.rag.store import DocumentStore
from core.rag.guard import FinGuardRAG
from core.rag.session import ConversationManager, QueryCache, EmbeddingCache

# 复用 FinGuard 的 LLMClient
LLMClient = None
LLMClientFactory = None
try:
    from core.llm.client import LLMClient, LLMClientFactory
except ImportError:
    pass


FINANCE_SYSTEM_PROMPT = """你是一位专业的财务风控分析师AI助手。基于以下检索到的财务报告、异常记录和风控检测结果，回答用户问题。

【当前日期】{current_date}
【知识库数据范围】2024-11-15（仅包含该日期的检测数据）

【重要约束】
- 如果用户提到的时间（如"这个月"、"上个月"、"最近"）与知识库数据范围（2024-11-15）不符，必须明确说明："知识库中的数据日期为2024-11-15，无法回答关于其他时间的问题。"
- 不要试图用2024-11的数据去回答2026年或其他时间的问题。"""

FINANCE_QA_TEMPLATE = """{system_prompt}

{history}

【参考资料】
{context}

【用户问题】
{question}

请用中文回答，保持专业、准确、简洁。

回答规则：
1. 必须基于提供的参考资料回答，不得编造数据
2. 如果用户问的时间范围、币种、地区等不在参考资料中，**必须直接回答"根据现有资料无法确认"，禁止编造日期和数值**
3. 参考资料中的检测评估指标（如漏检比例、F1分数等）是元数据，**禁止将其解释为用户问题的实际数据**
4. 所有金额、百分比等财务数据必须标注来源，格式：[数据: 来源文档]
5. 涉及风险问题，主动提示风险等级

回答结构：
1. 直接回答（资料不足时直接说明，不展开猜测）
2. 关键数据（带来源标注，如无则省略）
3. 风险提示（如有）
4. 相关文档引用

回答："""


class RAGEngine:
    """
    FinGuard RAG 财务智能问答引擎。

    核心能力：
    - 混合检索（TF-IDF语义 + 关键词匹配）
    - 对话历史管理（session_id，最近5轮）
    - 两级缓存（L1 QueryCache TTL=300s，L2 EmbeddingCache）
    - 数字校验精度（只校验金额和百分比）
    - LLM降级策略（API异常时返回检索摘要）
    """

    def __init__(
        self,
        persist_dir: str = "./data/rag_index",
        llm_config: Optional[dict[str, Any]] = None,
    ) -> None:
        self.persist_dir = persist_dir
        self.llm_config = llm_config or {}

        # 1. 知识库
        self.store = DocumentStore(persist_dir=persist_dir)

        # 2. 风控
        self.guard = FinGuardRAG()

        # 3. 对话管理
        self.conversation = ConversationManager(max_history=5, cleanup_threshold=10)

        # 4. 缓存
        self.query_cache = QueryCache(ttl_seconds=300)
        self.embedding_cache = EmbeddingCache(ttl_seconds=3600)

        # 5. LLM
        self.llm = self._init_llm()

    # ------------------------------------------------------------------
    # LLM 初始化
    # ------------------------------------------------------------------
    def _init_llm(self) -> Any:
        """初始化LLM：优先复用FinGuard的LLMClient"""
        if LLMClientFactory is not None:
            try:
                client = LLMClientFactory.from_project_config()
                print("✅ LLMClient (FinGuard) 初始化成功")
                return client
            except Exception as e:
                print(f"⚠️ LLMClient初始化失败: {e}")

        # fallback：复用 FinGuard NL2SQL 的 LLM 配置（支持 KIMI / SiliconFlow / DeepSeek）
        from finguard.nl2sql.config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL

        api_key = self.llm_config.get("api_key") or LLM_API_KEY or os.getenv("DEEPSEEK_API_KEY")
        base_url = self.llm_config.get("base_url", "") or LLM_BASE_URL or "https://api.deepseek.com/v1"
        model = self.llm_config.get("model", "") or LLM_MODEL or "deepseek-chat"

        if api_key:
            try:
                import openai
                client = openai.OpenAI(api_key=api_key, base_url=base_url)
                print(f"✅ DeepSeek API 初始化成功 (model={model})")
                return _DirectOpenAIClient(client, model)
            except Exception as e:
                print(f"⚠️ DeepSeek API初始化失败: {e}")

        print("⚠️ 警告：LLM未初始化，将使用降级策略")
        return None

    # ------------------------------------------------------------------
    # 知识库管理
    # ------------------------------------------------------------------
    def add_documents(
        self,
        texts: list[str],
        metadatas: Optional[list[dict[str, Any]]] = None,
        doc_type: str = "report",
    ) -> int:
        """添加文档到知识库"""
        return self.store.add_documents(texts, metadatas, doc_type)

    def add_finguard_result(self, result: Any) -> int:
        """
        将 FinGuard OrchestratorResult 自动转为知识库文档。

        这是与 FinGuard 检测框架联动的关键接口。
        """
        from core.models import OrchestratorResult

        if not isinstance(result, OrchestratorResult):
            return 0

        # 将检测结果转为可读文本
        lines = [
            f"【检测任务】{result.strategy_name}",
            f"【任务ID】{result.job_id}",
            f"【执行状态】{result.status}",
            f"【异常总数】{result.summary.get('total', 0)}",
        ]

        # 按严重级别汇总
        by_sev = result.summary.get("by_severity", {})
        if by_sev:
            lines.append(f"【严重级别分布】P0: {by_sev.get('P0', 0)}, P1: {by_sev.get('P1', 0)}, P2: {by_sev.get('P2', 0)}")

        # 详细异常
        if result.anomalies:
            lines.append("【异常详情】")
            for a in result.anomalies:
                lines.append(
                    f"- [{a.severity}] {a.anomaly_type} | "
                    f"置信度: {a.confidence:.2f} | "
                    f"描述: {a.description}"
                )
                if a.suggested_action:
                    lines.append(f"  建议: {a.suggested_action}")

        text = "\n".join(lines)
        meta = {
            "source": f"finguard_{result.strategy_name}_{result.job_id}",
            "doc_type": "detection_result",
            "job_id": result.job_id,
            "strategy": result.strategy_name,
            "timestamp": result.summary.get("timestamp", ""),
        }
        return self.store.add_documents([text], [meta], doc_type="detection_result")

    def load_from_directory(self, dir_path: str, pattern: str = "*.md") -> int:
        """从目录批量加载文档（如已有的 .md 报告）"""
        path = Path(dir_path)
        if not path.exists():
            return 0

        count = 0
        for file_path in path.rglob(pattern):
            try:
                text = file_path.read_text(encoding="utf-8")
                meta = {
                    "source": str(file_path.relative_to(Path.cwd())),
                    "doc_type": "report",
                    "file_name": file_path.name,
                }
                self.store.add_documents([text], [meta], doc_type="report")
                count += 1
            except Exception as e:
                print(f"⚠️ 加载文件失败 {file_path}: {e}")
        return count

    # ------------------------------------------------------------------
    # 主查询接口
    # ------------------------------------------------------------------
    def query(self, question: str, session_id: Optional[str] = None) -> QAResponse:
        """主问答接口"""
        start = time.time()
        sid = session_id or "default"

        # 1. L1 缓存检查
        cached = self.query_cache.get(question, sid)
        if cached is not None:
            return QAResponse(
                answer=cached,
                from_cache=True,
                processing_time_ms=(time.time() - start) * 1000,
                session_id=sid,
            )

        # 2. 风控检查
        guard_result = self.guard.check_query(question)
        if not guard_result.passed:
            return QAResponse(
                answer=f"🛡️ 查询被拦截：{guard_result.message}",
                guard_passed=False,
                processing_time_ms=(time.time() - start) * 1000,
                session_id=sid,
            )

        # 3. 混合检索
        hybrid_results = self.store.hybrid_search(question, top_k=5)
        if not hybrid_results:
            return QAResponse(
                answer="知识库中未找到相关资料，请确认问题或先添加文档。",
                processing_time_ms=(time.time() - start) * 1000,
                session_id=sid,
            )

        chunks = [c for c, _ in hybrid_results]

        # 4. 组装上下文
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            context_parts.append(
                f"【文档{i}】{chunk.text}\n"
                f"来源：{chunk.source} | 类型：{chunk.doc_type}"
            )
        context = "\n\n".join(context_parts)

        # 5. 对话历史
        history_text = self.conversation.format_history(sid)

        # 6. LLM 生成（含降级策略）
        from datetime import datetime
        current_date_str = datetime.now().strftime("%Y-%m-%d")
        system_prompt_with_date = FINANCE_SYSTEM_PROMPT.format(current_date=current_date_str)

        fallback_used = False
        if self.llm is not None:
            try:
                prompt = FINANCE_QA_TEMPLATE.format(
                    system_prompt=system_prompt_with_date,
                    history=history_text,
                    context=context,
                    question=question,
                )
                answer = self._call_llm(prompt, system_prompt=system_prompt_with_date)
            except Exception as e:
                print(f"⚠️ LLM调用失败: {e}，启用降级策略...")
                answer = self._build_fallback(chunks, question)
                fallback_used = True
        else:
            answer = self._build_fallback(chunks, question)
            fallback_used = True

        # 7. 事实校验
        fact_result = self.guard.verify_facts(answer, chunks)

        # 8. 组装来源
        sources = [
            SourceDoc(
                content=c.text[:200],
                source=c.source,
                doc_type=c.doc_type,
                doc_id=c.doc_id,
                metadata=c.metadata,
            )
            for c in chunks[:3]
        ]

        # 风险提示
        if not fact_result.verified:
            answer += (
                f"\n\n⚠️ 注意：回答中存在 {len(fact_result.unverified_numbers)} "
                f"个未在资料中验证的财务数据：{', '.join(fact_result.unverified_numbers)}"
            )

        elapsed = (time.time() - start) * 1000

        # 9. 更新对话历史
        self.conversation.add_turn(sid, question, answer)

        # 10. 写入L1缓存（非降级、非异常时缓存）
        if not fallback_used and guard_result.passed:
            self.query_cache.set(question, answer, sid)

        return QAResponse(
            answer=answer,
            sources=sources,
            confidence=fact_result.confidence,
            fact_verified=fact_result.verified,
            processing_time_ms=elapsed,
            fallback=fallback_used,
            session_id=sid,
        )

    # ------------------------------------------------------------------
    # 辅助方法
    # ------------------------------------------------------------------
    def _call_llm(self, prompt: str, system_prompt: str | None = None) -> str:
        """调用LLM"""
        if hasattr(self.llm, "chat"):
            # FinGuard LLMClient
            return self.llm.chat(prompt, system_prompt=system_prompt or FINANCE_SYSTEM_PROMPT)
        elif hasattr(self.llm, "create"):
            # openai client
            response = self.llm.chat.completions.create(
                model=getattr(self.llm, "_model", "deepseek-chat"),
                messages=[
                    {"role": "system", "content": FINANCE_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=2048,
            )
            return response.choices[0].message.content.strip()
        else:
            return str(self.llm(prompt))

    def _build_fallback(self, chunks: list[DocChunk], question: str) -> str:
        """降级策略：直接拼接检索结果，不调用LLM"""
        lines = [
            "⚠️ 当前LLM服务不可用，以下为基于检索结果的直接摘要：",
            "",
            f"【用户问题】{question}",
            "",
            "【检索结果摘要】",
        ]
        for i, chunk in enumerate(chunks[:3], 1):
            preview = chunk.text[:300].replace("\n", " ")
            lines.append(f"\n{i}. [{chunk.doc_type}] {chunk.source}")
            lines.append(f"   {preview}...")
        lines.append(
            "\n【建议】以上为检索到的原始资料，如需完整分析请稍后重试或检查LLM服务。"
        )
        return "\n".join(lines)

    def clear_cache(self) -> None:
        """清空缓存"""
        self.query_cache.clear()
        self.embedding_cache.clear()

    def get_stats(self) -> dict[str, Any]:
        """引擎统计"""
        return {
            **self.store.get_stats(),
            "llm_ready": self.llm is not None,
        }


# ---------------------------------------------------------------------------
# 内部包装：直接OpenAI客户端适配
# ---------------------------------------------------------------------------

class _DirectOpenAIClient:
    """包装 openai.OpenAI 以兼容 _call_llm 的调用方式"""

    def __init__(self, client: Any, model: str):
        self.client = client
        self._model = model

    def chat(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        response = self.client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=0.1,
            max_tokens=2048,
        )
        return response.choices[0].message.content.strip()
