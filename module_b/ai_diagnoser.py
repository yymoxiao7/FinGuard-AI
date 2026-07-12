"""
Module B 的 AI 诊断器。

基于校验点摘要和 Top3 异常样本，调用 SiliconFlow API 生成根因分析。
当 API Key 未配置时，自动降级为 Mock 模式，保证项目本地可运行。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# 让本文件独立可运行
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from utils.config_loader import load_config


class StepwiseAIDiagnoser:
    """逐步 AI 诊断器。"""

    def __init__(self) -> None:
        config = load_config()
        sf = config["siliconflow"]
        self.api_key = str(sf.get("api_key", ""))
        self.base_url = str(sf.get("base_url", "https://api.siliconflow.cn/v1"))
        self.model = str(sf.get("model", "deepseek-ai/DeepSeek-V2.5"))

        # 如果 api_key 是占位符或空值，启用 mock 模式
        self.mock_mode = (self.api_key == "YOUR_API_KEY_HERE" or not self.api_key)

    def diagnose(self, summary: dict[str, Any]) -> str:
        """
        基于校验点摘要和 Top3 样本，生成 AI 根因分析。

        输入给 LLM 的 Token 控制在 2000 以内，不包含全量数据。
        """
        if self.mock_mode:
            return self._mock_diagnose(summary)

        # 真实调用 SiliconFlow API（兼容 OpenAI SDK）
        try:
            import openai
        except ImportError:
            return "AI归因调用失败: 未安装 openai 包。请执行 pip install openai。"

        client = openai.OpenAI(api_key=self.api_key, base_url=self.base_url)
        prompt = self._build_prompt(summary)

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                max_tokens=1500,
            )
            return response.choices[0].message.content
        except Exception as exc:
            return f"AI归因调用失败: {exc}\n\n建议检查 SiliconFlow API Key 配置。"

    def _build_prompt(self, summary: dict[str, Any]) -> str:
        """构造给 LLM 的 Prompt，控制在 2000 Token 以内。"""
        top_cases = summary.get("top_cases", [])
        top_cases_str = json.dumps(top_cases, ensure_ascii=False, indent=2)

        prompt = f"""你是一位资深数据ETL架构师。以下是财务数据加工链路的校验失败摘要：

【失败校验点】
- 步骤：{summary['failed_step']}
- 校验项：{summary['check_type']}
- 预期值：{summary['expected']}
- 实际值：{summary['actual']}
- 差异：{summary['diff']}
- 影响行数：{summary['affected_rows']}

【Top3 异常样本】
{top_cases_str}

【血缘上下文】
{summary['lineage_hint']}

请分析：
1. 最可能的根因（技术原因，如浮点精度、类型转换、过滤条件遗漏）
2. 影响范围（数据量和金额）
3. 修复建议
4. 预防措施（如何在后续ETL中避免）
5. 如果这是浮点精度问题，请说明为什么0.01元的差异在财务系统中也需要重视
"""
        return prompt

    def _mock_diagnose(self, summary: dict[str, Any]) -> str:
        """Mock 模式：API Key 未配置时返回模拟的 AI 分析报告。"""
        return f"""【Mock AI 根因分析】（API Key未配置，此为模拟输出）

1. 根因分析：
   - 校验点「{summary['failed_step']}」的「{summary['check_type']}」失败
   - 预期 {summary['expected']}, 实际 {summary['actual']}, 差异 {summary['diff']}
   - 最可能原因：浮点精度累积或数据类型转换导致微小差异

2. 影响范围：
   - 影响行数：{summary['affected_rows']} 行
   - 差异金额：{summary['diff']} 元

3. 修复建议：
   - 检查汇总逻辑中的浮点运算，建议使用 Decimal 类型替代 float
   - 重新核对过滤条件，确认是否有数据遗漏

4. 预防措施：
   - 在 ETL 每步增加金额守恒校验
   - 使用定点数存储金额，避免浮点误差

5. 财务重要性：
   - 即使0.01元差异，在百万级数据汇总中可能放大为显著误差
   - 财务系统要求"分毫不差"，任何微小差异都需追溯到底
"""
