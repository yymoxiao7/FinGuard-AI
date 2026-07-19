"""
core/rag/guard.py

RAG 风控与事实校验。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass
class GuardResult:
    """风控结果。"""

    passed: bool
    message: str = ""
    risk_type: str = ""


@dataclass
class FactResult:
    """事实校验结果。"""

    verified: bool
    unverified_numbers: list[str]
    confidence: float


class FinGuardRAG:
    """RAG 风控门。"""

    SENSITIVE_KEYWORDS = [
        "密码", "password", "密钥", "api_key", "secret",
        "薪酬", "工资", "salary", "身份证号", "银行卡号", "手机号",
        "未公开", "客户信息", "个人信息", "隐私",
    ]

    AMOUNT_PATTERN = re.compile(
        r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*(?:万元|元|USD|CNY|EUR|JPY|GBP|美元|人民币|欧元|日元|英镑)",
        re.IGNORECASE,
    )
    PERCENT_PATTERN = re.compile(r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*[％%‰]", re.IGNORECASE)

    def check_query(self, query: str) -> GuardResult:
        """查询风控检查。"""
        lower = query.lower()
        for kw in self.SENSITIVE_KEYWORDS:
            if kw in lower:
                return GuardResult(False, f"包含敏感词: {kw}", "sensitive")
        return GuardResult(True)

    @classmethod
    def extract_numbers(cls, text: str) -> list[str]:
        return cls.AMOUNT_PATTERN.findall(text) + cls.PERCENT_PATTERN.findall(text)

    @staticmethod
    def normalize_number(text: str) -> str:
        return text.replace(",", "").replace(" ", "").lower()

    def verify_facts(self, answer: str, chunks: list[Any]) -> FactResult:
        """校验回答中的数字是否能在来源中找到。"""
        answer_numbers = self.extract_numbers(answer)
        if not answer_numbers:
            return FactResult(True, [], 1.0)

        source_text = " ".join(c.text for c in chunks)
        source_numbers = set(self.normalize_number(n) for n in self.extract_numbers(source_text))

        unverified = []
        verified = 0
        for num in answer_numbers:
            normalized = self.normalize_number(num)
            if normalized in source_numbers:
                verified += 1
            else:
                unverified.append(num)

        confidence = verified / len(answer_numbers) if answer_numbers else 1.0
        return FactResult(len(unverified) == 0, unverified, confidence)
