"""
Module C 数据预处理与指纹生成。

统一数据标准化流程（金额 Decimal 化、时间 UTC 化、币种下划线大写化），
并为四种对账场景生成不同的匹配指纹。
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any

from module_c.models import SceneType


logger = logging.getLogger(__name__)


class Preprocessor:
    """数据标准化与指纹生成器。"""

    # 金额精度统一为 4 位小数
    AMOUNT_PRECISION = Decimal("0.0001")

    @staticmethod
    def normalize_amount(value: Any) -> Decimal:
        """
        将任意金额表示规范化为 Decimal（4 位小数）。

        支持 str / int / float / Decimal。
        若无法解析则抛出 ValueError。
        """
        if isinstance(value, Decimal):
            return value.quantize(Preprocessor.AMOUNT_PRECISION)
        if isinstance(value, (int, float)):
            return Decimal(str(value)).quantize(Preprocessor.AMOUNT_PRECISION)
        if isinstance(value, str):
            try:
                return Decimal(value.strip()).quantize(Preprocessor.AMOUNT_PRECISION)
            except InvalidOperation as exc:
                raise ValueError(f"Invalid amount string: {value!r}") from exc
        raise ValueError(f"Unsupported amount type: {type(value)}")

    @staticmethod
    def normalize_time(value: Any) -> str:
        """
        将时间规范化为 UTC ISO8601 字符串。

        支持 str / datetime / 无 tz 的字符串（按 UTC 解析）。
        """
        if isinstance(value, datetime):
            if value.tzinfo is None:
                value = value.replace(tzinfo=timezone.utc)
            return value.astimezone(timezone.utc).isoformat()
        if isinstance(value, str):
            value = value.strip()
            # 尝试常见格式
            for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
                try:
                    dt = datetime.strptime(value, fmt)
                    return dt.replace(tzinfo=timezone.utc).isoformat()
                except ValueError:
                    continue
            # 已经是 ISO 格式则直接处理
            try:
                dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
                return dt.astimezone(timezone.utc).isoformat()
            except ValueError as exc:
                raise ValueError(f"Invalid time string: {value!r}") from exc
        raise ValueError(f"Unsupported time type: {type(value)}")

    @staticmethod
    def normalize_currency(value: Any) -> str:
        """币种统一为大写字符串。"""
        return str(value).strip().upper()

    @classmethod
    def normalize_record(cls, record: dict[str, Any], scene: SceneType) -> dict[str, Any]:
        """
        按场景对单条记录做标准化。

        标准化字段：
        - amount / amounts 类字段 → Decimal
        - time / timestamp / pay_time / created_at 类字段 → UTC ISO8601
        - currency 类字段 → 大写
        """
        normalized: dict[str, Any] = {}
        for key, value in record.items():
            key_lower = key.lower()
            if value is None:
                normalized[key] = None
                continue

            # 金额字段
            if any(k in key_lower for k in ("amount", "fee", "rate", "price", "total", "net")):
                try:
                    normalized[key] = cls.normalize_amount(value)
                except ValueError:
                    normalized[key] = value  # 保留原值，让规则层判断
            # 时间字段
            elif any(k in key_lower for k in ("time", "timestamp", "date", "at", "on")):
                try:
                    normalized[key] = cls.normalize_time(value)
                except ValueError:
                    normalized[key] = value
            # 币种字段
            elif "currency" in key_lower or "ccy" in key_lower:
                normalized[key] = cls.normalize_currency(value)
            else:
                normalized[key] = value

        return normalized

    @classmethod
    def generate_fingerprint(cls, record: dict[str, Any], scene: SceneType) -> str:
        """
        按场景生成匹配指纹。

        INTERNAL: order_id + amount + currency + account_id
        EXTERNAL_TRADE: order_id + amount + currency（amount 经过口径适配后由 engine 处理）
        EXTERNAL_FUND: channel + biz_date + currency + settlement_type（汇总维度）
        ACCOUNTING: period + channel + currency（汇总维度）
        """
        if scene == SceneType.INTERNAL:
            # 内部对账以 order_id 为业务主键对齐，金额/账户/状态差异由规则层检测
            key_parts = [
                str(record.get("order_id", "")),
            ]
        elif scene == SceneType.EXTERNAL_TRADE:
            # 外部交易对账以 order_id 对齐，金额口径差异由 AmountCaliberRule 处理
            key_parts = [
                str(record.get("order_id", "")),
            ]
        elif scene == SceneType.EXTERNAL_FUND:
            key_parts = [
                str(record.get("channel", "")),
                str(record.get("biz_date", "")),
                str(record.get("currency", "")),
                str(record.get("settlement_type", "")),
            ]
        elif scene == SceneType.ACCOUNTING:
            key_parts = [
                str(record.get("period", "")),
                str(record.get("channel", "")),
                str(record.get("currency", "")),
            ]
        else:
            # 兜底：全字段 JSON 排序后哈希
            key_parts = [json.dumps(record, sort_keys=True, default=str)]

        raw = "|".join(key_parts)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @classmethod
    def preprocess(
        cls,
        records: list[dict[str, Any]],
        scene: SceneType,
    ) -> list[dict[str, Any]]:
        """
        批量预处理：标准化 + 生成 fingerprint。

        返回的记录会额外包含 __fingerprint 键，供 matcher 使用。
        """
        processed: list[dict[str, Any]] = []
        for record in records:
            try:
                normalized = cls.normalize_record(record, scene)
                fingerprint = cls.generate_fingerprint(normalized, scene)
                normalized["__fingerprint"] = fingerprint
                processed.append(normalized)
            except Exception as exc:
                logger.warning(f"Preprocessing failed for record {record}: {exc}")
                processed.append(record)
        return processed


