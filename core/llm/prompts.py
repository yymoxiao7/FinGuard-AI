"""
LLM Prompt 模板库。

所有 Prompt 支持配置化替换。
"""

from __future__ import annotations

from typing import Any


class PromptTemplate:
    """Prompt 模板。"""

    def __init__(self, template: str) -> None:
        self.template = template

    def render(self, **kwargs: Any) -> str:
        """渲染模板。"""
        return self.template.format(**kwargs)


class Prompts:
    """内置 Prompt 模板。"""

    # 口径推断
    CALIBER_INFER = PromptTemplate(
        """你是一位资深财务对账专家。请根据以下信息推断可能的口径转换模式。

内部系统金额: {internal_amount} {currency}
渠道/外部系统金额: {channel_amount} {currency}
渠道类型: {channel}
币种: {currency}

请分析渠道金额与内部金额之间的关系，是否可能是以下某种口径差异：
- 含税价 vs 不含税价
- 扣除手续费
- 加回手续费
- 应用商店抽成（如 30%）
- 汇率折算差异
- 其他

请输出 JSON 格式：
{{
  "inferred_pattern": "口径模式名称",
  "confidence": 0.0-1.0,
  "explanation": "简要解释",
  "suggested_action": "建议操作"
}}
"""
    )

    # 规则生成
    RULE_SUGGESTION = PromptTemplate(
        """你是一位财务对账系统架构师。根据以下历史差异样本，建议新增的对账规则或口径适配。

差异样本（JSON）：
{samples}

请输出 JSON 格式：
{{
  "suggested_rules": [
    {{
      "name": "规则名称",
      "description": "规则描述",
      "condition": "触发条件（伪代码）",
      "severity": "P0/P1/P2"
    }}
  ]
}}
"""
    )

    # 跨模块关联分析
    CROSS_MODULE_CORRELATION = PromptTemplate(
        """你是一位智能风控分析师。请判断以下多个模块的异常是否可能同源。

模块A（汇率哨兵）异常：
{module_a_alerts}

模块B（数据质量）异常：
{module_b_alerts}

模块C（对账差异）异常：
{module_c_alerts}

请分析这些异常在时间、币种、渠道等维度上是否存在关联，是否可能由同一根因导致。

请输出 JSON 格式：
{{
  "is_correlated": true/false,
  "confidence": 0.0-1.0,
  "explanation": "分析说明",
  "root_cause_hypothesis": "最可能的根因",
  "suggested_action": "建议操作"
}}
"""
    )

    # 差异归因
    DISCREPANCY_DIAGNOSIS = PromptTemplate(
        """你是一位资深财务对账专家。

【差异信息】
- 场景: {scene_type}
- 差异类型: {discrepancy_type}
- 严重级别: {severity}
- 触发规则: {rule_triggered}
- 口径提示: {caliber_hint}
- 关联汇率异常: {rate_anomaly_linked}

【A 侧记录】
{record_a}

【B 侧记录】
{record_b}

请给出：
1. 一句话差异摘要（50 字以内）
2. 根因分析（100 字以内）
3. 修复建议（50 字以内）

输出中文纯文本，不要 Markdown。"""
    )

    @classmethod
    def get(cls, name: str) -> PromptTemplate:
        """按名称获取 Prompt 模板。"""
        templates = {
            "caliber_infer": cls.CALIBER_INFER,
            "rule_suggestion": cls.RULE_SUGGESTION,
            "cross_module_correlation": cls.CROSS_MODULE_CORRELATION,
            "discrepancy_diagnosis": cls.DISCREPANCY_DIAGNOSIS,
        }
        if name not in templates:
            raise ValueError(f"Unknown prompt template: {name}")
        return templates[name]


def load_prompt_from_config(config: dict[str, Any], name: str) -> PromptTemplate:
    """从配置加载 Prompt 模板，未配置则使用内置模板。"""
    prompts_cfg = config.get("llm", {}).get("prompts", {})
    if name in prompts_cfg:
        return PromptTemplate(prompts_cfg[name])
    return Prompts.get(name)
