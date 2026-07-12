"""
Module C AI 归因诊断器。

复用 Module A 的 Reporter 模式，支持：
- mock_mode=True：基于规则模板直接生成归因，无需 LLM Key
- mock_mode=False：调用 SiliconFlow API 生成自然语言归因

Prompt 控制在 2000 Token 以内，只送入差异摘要和关键字段，不送全量数据。
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from module_c.config import get_ai_config
from module_c.models import Discrepancy, Severity


logger = logging.getLogger(__name__)


class ReconciliationDiagnoser:
    """对账差异 AI 归因诊断器。"""

    MOCK_TEMPLATES: dict[str, str] = {
        "AMOUNT_MISMATCH": "金额不匹配：{hint}。建议核对双方记账口径、手续费扣除项及汇率折算方式。",
        "STATUS_MISMATCH": "状态不一致：{hint}。高风险状态交叉需优先确认交易最终态，避免重复结算或漏结算。",
        "MISSING": "存在漏单：{hint}。建议排查异步回调延迟、订单漏登记或对账批次缺失。",
        "DUPLICATE": "重复记录：{hint}。建议检查幂等控制与去重机制，避免重复结算。",
        "ACCOUNT_MISMATCH": "串户：{hint}。建议核对 account_id 映射关系，确认资金归属。",
        "TIME_MISMATCH": "时间差异：{hint}。若在外部交易容忍窗口内可观察，内部交易建议排查系统时钟。",
        "CALIBER_MISMATCH": "口径差异：{hint}。已通过轻量口径推断匹配，需人工确认是否真实口径差异。",
        "FEE_MISMATCH": "手续费差异：{hint}。建议核对渠道费率、银行扣费项及预估模型。",
        "RATE_MISMATCH": "汇率差异：{hint}。若关联 Module A 汇率异常，可部分解释差异来源。",
        "FX_GAIN_LOSS": "汇兑损益：{hint}。属于正常账面差异，建议按月确认并计入财务损益。",
    }

    def __init__(self, api_key: str | None = None, mock_mode: bool | None = None) -> None:
        cfg = get_ai_config()
        self.api_key = api_key or cfg.get("api_key") or ""
        if mock_mode is None:
            mock_mode = bool(cfg.get("mock_mode", True))
        self.mock_mode = mock_mode or not self.api_key
        self.model = cfg.get("model", "deepseek-ai/DeepSeek-V3")
        self.base_url = cfg.get("base_url", "https://api.siliconflow.cn/v1")
        self.max_tokens = int(cfg.get("max_tokens", 800))
        self.temperature = float(cfg.get("temperature", 0.3))
        self.timeout = int(cfg.get("timeout", 30))

    def diagnose(self, discrepancy: Discrepancy) -> tuple[str, str]:
        """
        对单条差异生成 AI 归因。

        Returns:
            (summary, root_cause)
        """
        if self.mock_mode:
            return self._mock_diagnose(discrepancy)
        return self._llm_diagnose(discrepancy)

    def _mock_diagnose(self, discrepancy: Discrepancy) -> tuple[str, str]:
        """Mock 模式：基于差异类型返回模板化归因。"""
        dtype = discrepancy.discrepancy_type.value
        hint = discrepancy.caliber_hint or "差异详情见记录"
        template = self.MOCK_TEMPLATES.get(
            dtype,
            f"{dtype}: {hint}。建议人工复核具体差异原因。",
        )
        summary = template.format(hint=hint)
        root_cause = f"[{dtype}] {hint}"
        return summary, root_cause

    def _llm_diagnose(self, discrepancy: Discrepancy) -> tuple[str, str]:
        """真实 LLM 模式：调用 SiliconFlow API。"""
        try:
            import openai
        except ImportError:
            logger.warning("openai package not installed, fallback to mock diagnose")
            return self._mock_diagnose(discrepancy)

        prompt = self._build_prompt(discrepancy)
        client = openai.OpenAI(api_key=self.api_key, base_url=self.base_url)

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                timeout=self.timeout,
            )
            content = response.choices[0].message.content.strip()
            # 简单拆分 summary 和 root_cause
            lines = [l.strip() for l in content.split("\n") if l.strip()]
            summary = lines[0] if lines else content
            root_cause = "\n".join(lines[1:]) if len(lines) > 1 else content
            return summary, root_cause
        except Exception as exc:
            logger.warning(f"LLM diagnose failed: {exc}, fallback to mock")
            return self._mock_diagnose(discrepancy)

    def _build_prompt(self, discrepancy: Discrepancy) -> str:
        """构建 LLM Prompt，控制在 2000 Token 以内。"""
        record_a = json.dumps(
            discrepancy.record_a, ensure_ascii=False, default=str
        ) if discrepancy.record_a else "{}"
        record_b = json.dumps(
            discrepancy.record_b, ensure_ascii=False, default=str
        ) if discrepancy.record_b else "{}"

        return f"""你是一位资深财务对账专家。

【差异信息】
- 场景: {discrepancy.scene_type.value}
- 差异类型: {discrepancy.discrepancy_type.value}
- 严重级别: {discrepancy.severity.value}
- 触发规则: {discrepancy.rule_triggered}
- 口径提示: {discrepancy.caliber_hint or '无'}
- 关联汇率异常: {'是' if discrepancy.rate_anomaly_linked else '否'}

【A 侧记录】
{record_a[:800]}

【B 侧记录】
{record_b[:800]}

请给出：
1. 一句话差异摘要（50 字以内）
2. 根因分析（100 字以内）
3. 修复建议（50 字以内）

输出中文纯文本，不要 Markdown。"""


