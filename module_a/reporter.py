"""
Module A LLM 归因简报生成器。

把 rate_anomalies 表中的异常记录转化为面向财务决策者的自然语言简报。
核心约束：
- 输入给 LLM 的上下文控制在 1200 Token 以内（结构化降维）
- 支持 Mock 兜底，无 API Key 时不报错
- 多源未共识时优先判定为数据源故障
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

# 让本文件独立可运行
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from module_a.storage import RateStorage
from utils.config_loader import load_config


logger = logging.getLogger(__name__)


@dataclass
class AlertReport:
    """异常简报数据类。"""

    anomaly_id: int
    currency_pair: str
    timestamp: str
    severity: str
    summary: str
    structured_data: dict[str, Any]
    raw_context: dict[str, Any]
    generated_at: datetime
    source: str


PROMPT_TEMPLATE = """你是一位资深外汇风控分析师，拥有10年跨境支付和汇率风险管理经验。

【异常摘要】
- 币种对: {currency_pair}
- 异常时间: {timestamp}
- 当前汇率: {rate} (正常区间: {expected_lower} ~ {expected_upper})
- 偏离程度: {deviation_sigma:.1f}σ
- 异常分级: {anomaly_level} ({anomaly_type})

【多源验证】
- 主源报价: {source_a_rate} ({source_a})
- 备源报价: {source_b_rate} ({source_b})
- 验证源报价: {source_c_rate} ({source_c})
- 最大差异: {max_diff_pct:.2%}
- 多源共识: {consensus_text}

【历史对比】
- 近30日波动率: {volatility_30d:.2%}
- 今日波动率: {today_volatility:.2%}
- 近1年最大单日波动: {max_daily_change_1y:.2%}
- 当前波动历史百分位: {percentile_text}

【业务影响】
- 按1000万CNY兑换估算: 汇损/汇益约 {impact_10m:,.2f} 元
- 今日待付该币种金额: {pending_payout:,.2f} 元

请生成一段面向财务总监的简报（200字以内），严格包含：
1. 异常本质（一句话，技术+业务）
2. 数据源可信度（真实波动还是数据错误）
3. 业务影响（金额/风险等级）
4. 建议动作（立即对冲/观察/无需动作）
5. 置信度（高/中/低）

约束：
- 不要编造不存在的市场事件
- 如果信息不足，明确说"信息不足"
- 输出纯文本，不要 Markdown
- 如果多源未共识，优先判定为数据源故障而非市场波动
"""


class Reporter:
    """LLM 归因简报生成器。"""

    def __init__(self, config: dict[str, Any], storage: RateStorage) -> None:
        self.config = config
        self.storage = storage

        llm_cfg = config.get("module_a", {}).get("llm", {})
        # 优先读取 module_a.llm.api_key，其次环境变量，最后顶层 siliconflow.api_key
        api_key = (
            llm_cfg.get("api_key")
            or os.getenv("SILICONFLOW_API_KEY")
            or config.get("siliconflow", {}).get("api_key")
            or ""
        )
        self.api_key = str(api_key)
        self.base_url = config.get("siliconflow", {}).get("base_url", "https://api.siliconflow.cn/v1")
        self.model = str(llm_cfg.get("model", config.get("siliconflow", {}).get("model", "deepseek-ai/DeepSeek-V2.5")))
        self.max_tokens = int(llm_cfg.get("max_tokens", 500))
        self.temperature = float(llm_cfg.get("temperature", 0.3))
        self.timeout = int(llm_cfg.get("timeout", 30))

        # 如果 api_key 为空或占位符，启用 mock 模式
        self.mock_mode = not self.api_key or self.api_key == "YOUR_API_KEY_HERE"
        if self.mock_mode:
            logger.info("Reporter running in MOCK mode (no valid API key)")

    def generate_pending_reports(
        self, limit: int = 10, level: str | None = None
    ) -> list[AlertReport]:
        """
        查询未生成报告的异常，逐条生成简报并更新 reported_at。

        Args:
            limit: 最多处理条数。
            level: 仅处理指定分级，如 "P1"；None 表示全部分级。

        Returns:
            AlertReport 列表。
        """
        anomalies = self.storage.get_unreported_anomalies(limit=limit, level=level)
        if not anomalies:
            logger.info("No unreported anomalies found")
            return []

        reports: list[AlertReport] = []
        for anomaly in anomalies:
            try:
                report = self._generate_one(anomaly)
                reports.append(report)
                self._save_report(report.anomaly_id, report)
            except Exception as exc:
                logger.error(f"Failed to generate report for anomaly {anomaly.get('id')}: {exc}")
        return reports

    def _generate_one(self, anomaly: dict[str, Any]) -> AlertReport:
        """为单条异常生成简报。"""
        context = self._build_context(anomaly)
        summary, source = self._call_llm(context)

        severity = self._level_to_severity(context["anomaly_level"])

        structured_data = {
            "currency_pair": context["currency_pair"],
            "timestamp": context["timestamp"],
            "rate": context["rate"],
            "expected_lower": context["expected_lower"],
            "expected_upper": context["expected_upper"],
            "deviation_sigma": context["deviation_sigma"],
            "anomaly_level": context["anomaly_level"],
            "anomaly_type": context["anomaly_type"],
            "consensus": context["consensus"],
            "max_diff_pct": context["max_diff_pct"],
            "impact_10m": context["impact_10m"],
        }

        return AlertReport(
            anomaly_id=int(anomaly["id"]),
            currency_pair=context["currency_pair"],
            timestamp=context["timestamp"],
            severity=severity,
            summary=summary,
            structured_data=structured_data,
            raw_context=context,
            generated_at=datetime.now(timezone.utc),
            source=source,
        )

    def _build_context(self, anomaly: dict[str, Any]) -> dict[str, Any]:
        """
        构造 LLM 输入上下文，控制在 1200 Token 以内。
        """
        pair = anomaly["currency_pair"]
        raw_rate = anomaly.get("rate")
        rate = float(raw_rate) if raw_rate not in (None, "") else 0.0

        # 防御性反查：如果 rate 为 0 或缺失，尝试从 exchange_rates 表找到同时间点的真实汇率
        if rate == 0.0 or rate is None:
            fallback_rate = self._fetch_rate_from_history(pair, anomaly.get("timestamp"))
            if fallback_rate is not None:
                logger.warning(
                    f"Rate for {pair} @ {anomaly.get('timestamp')} is missing/zero, "
                    f"fallback to exchange_rates rate {fallback_rate}"
                )
                rate = fallback_rate
            else:
                logger.warning(
                    f"Rate for {pair} @ {anomaly.get('timestamp')} is missing/zero and no fallback found"
                )

        expected_lower = (
            float(anomaly["expected_lower"]) if anomaly["expected_lower"] is not None else None
        )
        expected_upper = (
            float(anomaly["expected_upper"]) if anomaly["expected_upper"] is not None else None
        )
        anomaly_level = anomaly.get("anomaly_level", "P2")
        anomaly_type = anomaly.get("anomaly_type", "UNKNOWN")

        # 计算偏离 σ：从 detector_details 中提取 z_score
        detector_details: dict[str, Any] = {}
        try:
            detector_details = json.loads(anomaly.get("detector_details", "{}"))
        except json.JSONDecodeError:
            pass
        z_score = float(detector_details.get("z_score", 0.0)) if detector_details else 0.0
        deviation_sigma = abs(z_score)

        # 多源验证上下文
        cv = self.storage.get_latest_validation(pair) or {}
        source_a = cv.get("source_a", "N/A")
        source_b = cv.get("source_b", "N/A")
        source_c = cv.get("source_c", "N/A")
        rate_a = cv.get("rate_a")
        rate_b = cv.get("rate_b")
        rate_c = cv.get("rate_c")
        max_diff_pct = float(cv.get("max_diff_pct", 0.0)) if cv.get("max_diff_pct") is not None else 0.0
        consensus = bool(cv.get("consensus", False))

        # 历史统计上下文
        history = self.storage.get_history(pair, days=365)
        volatility_30d = self._calculate_volatility(history, days=30)
        today_volatility = self._calculate_today_volatility(history)
        max_daily_change_1y = self._calculate_max_daily_change(history)
        percentile = self._calculate_percentile(history, rate)

        # 业务影响估算：1000万 CNY 兑换为 target 货币的金额差异
        # 简化处理：按当前汇率 vs 滚动均值估算汇损
        impact_10m = self._estimate_impact(rate, expected_lower, expected_upper)
        pending_payout = 10_000_000.0  # 可扩展为从业务系统读取

        context: dict[str, Any] = {
            "currency_pair": pair,
            "timestamp": str(anomaly.get("timestamp", "")),
            "rate": rate,
            "expected_lower": expected_lower,
            "expected_upper": expected_upper,
            "deviation_sigma": deviation_sigma,
            "anomaly_level": anomaly_level,
            "anomaly_type": anomaly_type,
            "source_a": source_a,
            "source_a_rate": rate_a if rate_a is not None else "N/A",
            "source_b": source_b,
            "source_b_rate": rate_b if rate_b is not None else "N/A",
            "source_c": source_c,
            "source_c_rate": rate_c if rate_c is not None else "N/A",
            "max_diff_pct": max_diff_pct,
            "consensus": consensus,
            "consensus_text": "是" if consensus else "否",
            "volatility_30d": volatility_30d,
            "today_volatility": today_volatility,
            "max_daily_change_1y": max_daily_change_1y,
            "percentile": percentile,
            "percentile_text": f"{percentile:.0%}" if percentile is not None else "信息不足",
            "impact_10m": impact_10m,
            "pending_payout": pending_payout,
            "root_cause": anomaly.get("root_cause", ""),
            "suggested_action": anomaly.get("suggested_action", ""),
        }
        return context

    def _call_llm(self, context: dict[str, Any]) -> tuple[str, str]:
        """调用 SiliconFlow API 生成简报，失败时降级到 Mock。"""
        if self.mock_mode:
            return self._mock_generate(context), "MOCK"

        try:
            import openai
        except ImportError:
            logger.warning("openai package not installed, falling back to mock")
            return self._mock_generate(context), "MOCK"

        client = openai.OpenAI(api_key=self.api_key, base_url=self.base_url)
        prompt = PROMPT_TEMPLATE.format(**context)

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                timeout=self.timeout,
            )
            return response.choices[0].message.content.strip(), "LLM"
        except Exception as exc:
            logger.error(f"LLM call failed: {exc}, falling back to mock")
            return self._mock_generate(context), "MOCK"

    def _mock_generate(self, context: dict[str, Any]) -> str:
        """Mock 模式：基于规则生成结构化简报。"""
        level = context["anomaly_level"]
        pair = context["currency_pair"]
        consensus = context.get("consensus", False)
        max_diff_pct = context.get("max_diff_pct", 0.0)
        impact_10m = context.get("impact_10m", 0.0)
        deviation_sigma = context.get("deviation_sigma", 0.0)

        if not consensus:
            return (
                f"{pair} 汇率异常，但多源数据未达成共识（差异{max_diff_pct:.2%}），"
                "优先判定为数据源故障。建议：切换数据源复核，暂不触发业务动作。置信度：高。"
            )

        if level == "P0":
            return (
                f"{pair} 数据源异常，主源与备源偏离超阈值。已自动降级到共识汇率。"
                "建议：IT排查API服务，财务侧无需动作。置信度：高。"
            )

        if level == "P1":
            if rate == 0.0 or rate is None:
                return (
                    f"{pair} 检测到统计异常（偏离{deviation_sigma:.1f}σ），但当前汇率为空或零，"
                    "数据存在异常，请人工复核后再评估业务影响。置信度：低。"
                )
            return (
                f"{pair} 检测到统计异常（偏离{deviation_sigma:.1f}σ），多源验证一致。"
                f"按1000万CNY估算影响约{impact_10m:,.0f}元。建议：关注市场动态，评估是否提前锁汇。置信度：中。"
            )

        if level == "P2":
            return (
                f"{pair} 异常级别{level}，数据可信度不足或影响有限。"
                "建议：持续观察，待多源验证充分后再评估业务动作。置信度：低。"
            )

        return f"{pair} 异常级别{level}，信息不足，建议人工复核。"

    def _save_report(self, anomaly_id: int, report: AlertReport) -> None:
        """更新 rate_anomalies 表，填入 report_summary 和 reported_at。"""
        self.storage.update_anomaly_report(
            anomaly_id=anomaly_id,
            summary=report.summary,
            source=report.source,
        )

    @staticmethod
    def _level_to_severity(level: str) -> str:
        """将异常分级映射为业务严重级别。"""
        mapping = {"P0": "HIGH", "P1": "MEDIUM", "P2": "LOW"}
        return mapping.get(level, "LOW")

    def _fetch_rate_from_history(
        self, pair: str, timestamp: Any
    ) -> float | None:
        """从 exchange_rates 表中查找最接近 timestamp 的汇率。"""
        try:
            ts = pd.to_datetime(timestamp)
            history = self.storage.get_history(pair, days=365)
            if history.empty or "timestamp" not in history.columns or "rate" not in history.columns:
                return None
            history["timestamp"] = pd.to_datetime(history["timestamp"])
            history["diff"] = (history["timestamp"] - ts).abs()
            nearest = history.loc[history["diff"].idxmin()]
            # 只允许 5 分钟内的最近记录
            if nearest["diff"] <= pd.Timedelta(minutes=5):
                return float(nearest["rate"])
        except Exception as exc:
            logger.debug(f"Failed to fetch fallback rate for {pair}: {exc}")
        return None

    @staticmethod
    def _calculate_volatility(history: pd.DataFrame, days: int = 30) -> float:
        """计算最近 N 天年化波动率。"""
        if history.empty or "rate" not in history.columns:
            return 0.0
        df = history.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)
        window = df[df["timestamp"] >= cutoff]["rate"].astype(float)
        if len(window) < 2:
            return 0.0
        returns = window.pct_change().dropna()
        if returns.empty:
            return 0.0
        # 年化：按每天 4 个采样点估算，年交易日 ~ 250，每个点 ~ 1/(4*250)
        return float(returns.std() * np.sqrt(4 * 250))

    @staticmethod
    def _calculate_today_volatility(history: pd.DataFrame) -> float:
        """计算今日日内波动率（基于今日采样点的标准差）。"""
        if history.empty or "rate" not in history.columns:
            return 0.0
        df = history.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
        today = pd.Timestamp.now().normalize()
        today_data = df[df["timestamp"] >= today]["rate"].astype(float)
        if len(today_data) < 2:
            return 0.0
        return float(today_data.std() / today_data.mean())

    @staticmethod
    def _calculate_max_daily_change(history: pd.DataFrame) -> float:
        """计算历史最大单日变化百分比。"""
        if history.empty or "rate" not in history.columns:
            return 0.0
        df = history.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["date"] = df["timestamp"].dt.date
        daily = df.groupby("date")["rate"].agg(["first", "last"])
        daily["change"] = (daily["last"] - daily["first"]) / daily["first"]
        if daily["change"].empty:
            return 0.0
        return float(daily["change"].abs().max())

    @staticmethod
    def _calculate_percentile(history: pd.DataFrame, current_rate: float) -> float | None:
        """计算当前汇率在历史分布中的百分位。"""
        if history.empty or "rate" not in history.columns:
            return None
        rates = history["rate"].astype(float)
        if rates.empty:
            return None
        return float((rates <= current_rate).mean())

    @staticmethod
    def _estimate_impact(
        current_rate: float,
        expected_lower: float | None,
        expected_upper: float | None,
    ) -> float:
        """
        按 1000 万 CNY 估算汇损/汇益。
        使用当前汇率与正常区间中点的差异。
        """
        if expected_lower is None or expected_upper is None:
            return 0.0
        mid = (expected_lower + expected_upper) / 2.0
        notion = 10_000_000.0
        return float((current_rate - mid) * notion)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    config = load_config()
    storage = RateStorage(config["module_a"]["sqlite_db"])
    reporter = Reporter(config, storage)

    reports = reporter.generate_pending_reports(limit=3)
    for r in reports:
        logger.info(f"[{r.severity}] {r.currency_pair}: {r.summary[:80]}...")
