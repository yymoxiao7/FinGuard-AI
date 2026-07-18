"""
统一 LLM 客户端封装。

支持 SiliconFlow / OpenAI / Mock 模式。
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any


logger = logging.getLogger(__name__)


class LLMClient:
    """
    统一大模型调用客户端。

    配置优先级：
    1. 构造函数传入的 api_key / model / base_url
    2. config 字典中的 llm 配置段
    3. 环境变量 SILICONFLOW_API_KEY / OPENAI_API_KEY
    4. 主 config.yaml 中的 siliconflow.api_key
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        provider: str | None = None,
        config: dict[str, Any] | None = None,
        mock_mode: bool | None = None,
        max_tokens: int = 800,
        temperature: float = 0.3,
        timeout: int = 30,
    ) -> None:
        self.config = config or {}
        llm_cfg = self.config.get("llm", self.config)

        self.provider = (provider or llm_cfg.get("provider", "siliconflow")).lower()

        # api_key 优先级：显式传入 > config > 环境变量
        _cfg_key = llm_cfg.get("api_key")
        self.api_key = api_key or (_cfg_key if _cfg_key else None) or self._api_key_from_env()

        self.model = model or llm_cfg.get("model", "deepseek-ai/DeepSeek-V3")
        self.base_url = base_url or llm_cfg.get("base_url", "https://api.siliconflow.cn/v1")

        if mock_mode is None:
            mock_mode = not bool(self.api_key)
        self.mock_mode = mock_mode

        self.max_tokens = int(llm_cfg.get("max_tokens", max_tokens))
        self.temperature = float(llm_cfg.get("temperature", temperature))
        self.timeout = int(llm_cfg.get("timeout", timeout))

    def chat(self, prompt: str, system_prompt: str | None = None) -> str:
        """
        调用大模型进行对话。

        Args:
            prompt: 用户提示词
            system_prompt: 可选系统提示词

        Returns:
            大模型返回的文本
        """
        if self.mock_mode:
            return self._mock_response(prompt)

        try:
            import openai
        except ImportError:
            logger.warning("openai package not installed, fallback to mock")
            return self._mock_response(prompt)

        client = openai.OpenAI(api_key=self.api_key, base_url=self.base_url)
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                timeout=self.timeout,
            )
            return response.choices[0].message.content.strip()
        except Exception as exc:
            logger.warning(f"LLM chat failed: {exc}")
            raise  # 让上层（如 RAG engine）处理 fallback

    def parse_json(self, prompt: str, system_prompt: str | None = None) -> dict[str, Any]:
        """调用 LLM 并尝试解析返回结果为 JSON。"""
        content = self.chat(prompt, system_prompt)
        try:
            # 尝试提取 ```json ... ``` 块
            if "```json" in content:
                content = content.split("```json")[1].split("```")[0].strip()
            elif "```" in content:
                content = content.split("```")[1].split("```")[0].strip()
            return json.loads(content)
        except json.JSONDecodeError as exc:
            logger.warning(f"Failed to parse LLM response as JSON: {exc}")
            return {"raw_response": content}

    def _api_key_from_env(self) -> str | None:
        """从环境变量读取 API Key。"""
        if self.provider == "openai":
            return os.environ.get("OPENAI_API_KEY")
        # 支持 KIMI（复用 OpenAI 兼容接口）
        return os.environ.get("KIMI_API_KEY") or os.environ.get("SILICONFLOW_API_KEY")

    def _mock_response(self, prompt: str) -> str:
        """Mock 模式返回模板结果。"""
        # 根据 prompt 内容返回不同的 mock 结果
        if "口径" in prompt or "caliber" in prompt.lower():
            return json.dumps(
                {
                    "inferred_pattern": "疑似手续费扣除",
                    "confidence": 0.75,
                    "explanation": "渠道金额约为内部金额的 98%，可能扣除了 2% 手续费",
                    "suggested_action": "人工确认后注册 fee_deducted 口径适配",
                },
                ensure_ascii=False,
            )
        if "规则" in prompt or "rule" in prompt.lower():
            return json.dumps(
                {
                    "suggested_rules": [
                        {
                            "name": "apple_30pct_caliber",
                            "description": "苹果应用商店抽成 30% 口径适配",
                            "condition": "channel == 'APPLE_IAP' and abs(amount_b / amount_a - 0.7) < 0.02",
                        }
                    ]
                },
                ensure_ascii=False,
            )
        if "关联" in prompt or "correlation" in prompt.lower():
            return json.dumps(
                {
                    "is_correlated": True,
                    "explanation": "汇率异常与对账差异在时间和币种上高度相关，可能同源",
                    "confidence": 0.8,
                },
                ensure_ascii=False,
            )
        return json.dumps(
            {"summary": "Mock LLM response", "raw_prompt_length": len(prompt)},
            ensure_ascii=False,
        )


class LLMClientFactory:
    """LLMClient 工厂。"""

    @staticmethod
    def from_project_config(config: dict[str, Any] | None = None) -> LLMClient:
        """
        从项目配置创建 LLMClient。

        config 可以是主 config.yaml 的完整内容。
        """
        if config is None:
            try:
                from utils.config_loader import load_config

                config = load_config()
            except Exception:
                config = {}

        llm_cfg: dict[str, Any] = {}

        # 1. 尝试读取顶层 llm 配置
        if "llm" in config:
            llm_cfg = config["llm"]

        # 2. 读取 siliconflow 配置作为 fallback
        sf_cfg = config.get("siliconflow", {})
        if not llm_cfg.get("api_key"):
            llm_cfg["api_key"] = sf_cfg.get("api_key", "")
        if not llm_cfg.get("model"):
            llm_cfg["model"] = sf_cfg.get("model", "deepseek-ai/DeepSeek-V3")
        if not llm_cfg.get("base_url"):
            llm_cfg["base_url"] = sf_cfg.get("base_url", "https://api.siliconflow.cn/v1")

        # 3. 如果 config 中 api_key 为空，尝试环境变量
        if not llm_cfg.get("api_key"):
            llm_cfg["api_key"] = (
                os.environ.get("KIMI_API_KEY")
                or os.environ.get("SILICONFLOW_API_KEY")
                or os.environ.get("OPENAI_API_KEY")
                or ""
            )

        # 4. 环境变量中的模型和地址（如果 config 为空）
        if not llm_cfg.get("model"):
            llm_cfg["model"] = (
                os.environ.get("KIMI_MODEL")
                or os.environ.get("SILICONFLOW_MODEL")
                or os.environ.get("NL2SQL_MODEL")
                or "deepseek-ai/DeepSeek-V3"
            )
        if not llm_cfg.get("base_url"):
            llm_cfg["base_url"] = (
                os.environ.get("KIMI_BASE_URL")
                or os.environ.get("SILICONFLOW_BASE_URL")
                or os.environ.get("DEEPSEEK_BASE_URL")
                or "https://api.siliconflow.cn/v1"
            )

        return LLMClient(config=llm_cfg)
