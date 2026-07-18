"""
query_router.py — 查询路由层

整合 NL2SQL、RAG、Monthly Settlement 三条链路，根据意图自动路由。
"""
from __future__ import annotations

import re
import time
from typing import Any

from finguard.nl2sql.intent_classifier import classify_intent
from finguard.nl2sql.pipeline import NL2SQLPipeline
from finguard.nl2sql.schema_manager import build_schema_registry
from core.rag.pipeline import RAGPipeline

from finguard.router.result_interpreter import ResultInterpreter
from finguard.router.session_manager import RouterSessionManager


def _extract_month_from_query(query: str) -> str | None:
    """
    从用户 query 中提取月份。

    支持格式：
    - "2024-11" / "2024年11月" → "2024-11"
    - "11月" / "十一月" → 默认当年（2024-11）
    - "上个月" / "上月" → 当前年月的前一个月
    - "本月" → 当前年月

    Returns:
        "YYYY-MM" 或 None
    """
    from datetime import datetime, timedelta

    q = query.lower().replace("年", "-").replace("月", "")

    # 1. 匹配 "2024-11" 或 "2024-11月"
    m = re.search(r'(\d{4})-(\d{1,2})', q)
    if m:
        year, month = m.group(1), int(m.group(2))
        return f"{year}-{month:02d}"

    # 2. 匹配 "11月"（只有月份，默认 2024 年）
    m = re.search(r'(\d{1,2})\s*$', q)
    if m:
        month = int(m.group(1))
        if 1 <= month <= 12:
            return f"2024-{month:02d}"

    # 3. 匹配中文数字月份 "十一月"
    cn_months = {
        '一': 1, '二': 2, '三': 3, '四': 4, '五': 5, '六': 6,
        '七': 7, '八': 8, '九': 9, '十': 10, '十一': 11, '十二': 12,
    }
    for cn, num in cn_months.items():
        if f"{cn}月" in query or f"{cn}" in query:
            return f"2024-{num:02d}"

    # 4. "上个月" / "上月"
    if "上个月" in query or "上月" in query:
        now = datetime(2024, 11, 1)  # 项目中数据截至 2024-12，用 2024-11 作为"本月"
        prev = now - timedelta(days=1)
        return f"{prev.year}-{prev.month:02d}"

    # 5. "本月"
    if "本月" in query:
        return "2024-11"

    # 兜底：如果没提取到，默认 2024-11（项目演示数据）
    return "2024-11"


class QueryRouter:
    """
    查询路由器。

    根据用户问题意图，自动分发到：
    - NL2SQL：数据查询类问题
    - RAG：分析/报告类问题
    - Mixed：先查数再读报告，合并输出
    - Monthly：月结报告生成
    """

    def __init__(self, db_path: str | None = None, rag_persist_dir: str = "./data/rag_index") -> None:
        self.interpreter = ResultInterpreter()
        self.session_mgr = RouterSessionManager()

        # NL2SQL
        self.nl2sql = NL2SQLPipeline(db_path=db_path)
        registry = build_schema_registry(db_path)
        self.nl2sql.train_schema(registry)

        # RAG
        self.rag = RAGPipeline(persist_dir=rag_persist_dir)

    # ------------------------------------------------------------------
    # 核心路由方法
    # ------------------------------------------------------------------
    def route(self, query: str, session_id: str = "default") -> dict[str, Any]:
        """
        主路由入口。

        Returns:
            标准输出字典
        """
        start = time.time()
        result: dict[str, Any] = {
            "query": query,
            "intent": "",
            "answer": "",
            "data": {},
            "sources": [],
            "warnings": [],
            "execution_time_ms": 0.0,
        }

        # Step 1: 意图分类
        intent = classify_intent(query)
        result["intent"] = intent

        try:
            if intent == "monthly":
                self._handle_monthly(query, result)
            elif intent == "nl2sql":
                self._handle_nl2sql(query, session_id, result)
            elif intent == "rag":
                self._handle_rag(query, session_id, result)
            elif intent == "mixed":
                self._handle_mixed(query, session_id, result)
            elif intent == "general":
                self._handle_general(query, result)
            else:
                result["answer"] = "抱歉，无法理解您的查询意图。"
        except Exception as exc:
            result["answer"] = f"系统处理异常: {exc}"
            result["warnings"].append(str(exc))

        result["execution_time_ms"] = round((time.time() - start) * 1000, 2)

        # 追加到对话历史
        self.session_mgr.add_turn(session_id, "user", query)
        self.session_mgr.add_turn(session_id, "assistant", result["answer"])

        return result

    # ------------------------------------------------------------------
    # 各意图处理器
    # ------------------------------------------------------------------
    def _handle_monthly(self, query: str, result: dict) -> None:
        """月结报告路径"""
        month = _extract_month_from_query(query)
        if month is None:
            result["answer"] = "未能从问题中识别出月份，请使用 '生成2024年11月月结报告' 这样的格式。"
            result["warnings"].append("月份提取失败")
            return

        # 执行月结全链路
        from finguard.monthly_settlement.monthly_pipeline import run_monthly_settlement
        monthly_result = run_monthly_settlement(month)

        # 读取生成的报告文件
        report_path = monthly_result.get("report_path", "")
        try:
            with open(report_path, "r", encoding="utf-8") as f:
                report_content = f.read()
        except Exception:
            report_content = f"月结报告已生成，但读取文件失败。路径: {report_path}"

        result["answer"] = report_content
        result["data"] = {
            "month": month,
            "report_path": report_path,
            "ml_high_confidence": monthly_result["ml_result"].get("high_confidence", 0),
            "ml_low_confidence": monthly_result["ml_result"].get("low_confidence", 0),
            "p0_count": monthly_result["anomaly_result"].get("p0_count", 0),
            "p1_count": monthly_result["anomaly_result"].get("p1_count", 0),
        }
        result["sources"] = ["monthly_settlement"]

    def _handle_nl2sql(self, query: str, session_id: str, result: dict) -> None:
        """纯数据查询路径"""
        nl2sql_result = self.nl2sql.run(query)

        # 保存原始数据
        result["data"] = {
            "sql": nl2sql_result.get("sql_generated", {}).get("sql", ""),
            "execution": nl2sql_result.get("execution", {}),
        }

        exec_data = nl2sql_result.get("execution", {})
        if exec_data.get("success"):
            rows = exec_data.get("rows", [])
            columns = exec_data.get("columns", [])
            result["answer"] = self.interpreter.interpret_nl2sql(rows, columns, query)
        else:
            result["answer"] = f"数据查询失败: {exec_data.get('error', '未知错误')}"
            result["warnings"].append("NL2SQL 执行失败")

        # 来源标注
        result["sources"] = [f"数据库表: {t['table']}" for t in nl2sql_result.get("tables", [])]

    def _handle_rag(self, query: str, session_id: str, result: dict) -> None:
        """纯分析/报告路径"""
        rag_result = self.rag.run(query, session_id=session_id)

        result["data"] = {
            "rag_answer": rag_result.get("answer", ""),
            "sources": rag_result.get("sources", []),
        }

        if rag_result.get("success"):
            result["answer"] = rag_result["answer"]
            result["sources"] = [s.get("source", "未知来源") for s in rag_result.get("sources", [])]
        else:
            result["answer"] = f"报告检索失败: {rag_result.get('answer', '未知错误')}"
            result["warnings"].append("RAG 查询失败")

    def _handle_mixed(self, query: str, session_id: str, result: dict) -> None:
        """混合路径：先 NL2SQL 查数，再用 RAG 补充分析"""
        # 1. NL2SQL
        nl2sql_result = self.nl2sql.run(query)
        exec_data = nl2sql_result.get("execution", {})

        sql_answer = ""
        if exec_data.get("success"):
            rows = exec_data.get("rows", [])
            columns = exec_data.get("columns", [])
            sql_answer = self.interpreter.interpret_nl2sql(rows, columns, query)
        else:
            sql_answer = "数据查询未返回结果。"
            result["warnings"].append("NL2SQL 执行失败，仅使用 RAG 结果")

        # 2. RAG 补充
        rag_result = self.rag.run(query, session_id=session_id)
        rag_answer = rag_result.get("answer", "") if rag_result.get("success") else ""

        # 3. 合并
        if sql_answer and rag_answer:
            result["answer"] = f"【数据查询】\n{sql_answer}\n\n【报告分析】\n{rag_answer}"
        elif sql_answer:
            result["answer"] = sql_answer
        else:
            result["answer"] = rag_answer or "未能获取有效回答。"

        # 来源合并
        sql_sources = [f"数据库表: {t['table']}" for t in nl2sql_result.get("tables", [])]
        rag_sources = [s.get("source", "未知来源") for s in rag_result.get("sources", [])]
        result["sources"] = list(dict.fromkeys(sql_sources + rag_sources))  # 去重保序

    def _handle_general(self, query: str, result: dict) -> None:
        """通用对话：问候、时间、帮助等非业务问题，直接调用 LLM"""
        from datetime import datetime
        now = datetime.now()
        date_str = now.strftime("%Y-%m-%d")
        weekday = now.strftime("%A")
        weekday_cn = {"Monday": "一", "Tuesday": "二", "Wednesday": "三", "Thursday": "四", "Friday": "五", "Saturday": "六", "Sunday": "日"}.get(weekday, weekday)

        # 如果问的是时间/日期，直接回答，不走 LLM
        q = query.lower()
        if any(kw in q for kw in ["日期", "时间", "今天", "现在", "几点", "星期"]):
            result["answer"] = f"今天是 {date_str}，星期{weekday_cn}。"
            return

        # 问候语
        if any(kw in q for kw in ["你好", "hello", "hi"]):
            result["answer"] = "你好！我是 FinGuard-AI 财务智能助手，可以帮你查询数据、分析报告、生成月结。输入 /help 查看功能。"
            return

        # 帮助/功能介绍
        if any(kw in q for kw in ["帮助", "help", "怎么用", "功能", "能做什么"]):
            result["answer"] = """我可以帮你：
1. 数据查询：如"苹果渠道2024年11月收入"
2. 报告分析：如"汇率最近有什么异常"
3. 混合查询：如"苹果渠道收入怎么样，有什么问题"
4. 月结报告：如"生成2024年11月月结报告"

输入 /help 查看详细指令。"""
            return

        # 其他通用问题，走 LLM 聊天（如果有的话）
        if self.interpreter and hasattr(self.interpreter, 'llm') and self.interpreter.llm:
            try:
                answer = self.interpreter.llm.chat(query).strip()
                result["answer"] = answer
            except Exception:
                result["answer"] = "你好！我是 FinGuard-AI 财务智能助手。请问有什么可以帮你的？"
        else:
            result["answer"] = "你好！我是 FinGuard-AI 财务智能助手。请问有什么可以帮你的？"

