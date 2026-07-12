"""
Module C 记录匹配器。

提供精确匹配（基于 fingerprint 哈希）和模糊匹配（基于金额 + 时间窗口滑动）两种能力，
支持 INTERNAL / EXTERNAL_TRADE 等明细对账场景。
"""

from __future__ import annotations

import logging
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any


logger = logging.getLogger(__name__)


class Matcher:
    """对账记录匹配器。"""

    @staticmethod
    def exact_match(
        records_a: list[dict[str, Any]],
        records_b: list[dict[str, Any]],
    ) -> tuple[
        list[tuple[dict[str, Any], dict[str, Any]]],
        list[dict[str, Any]],
        list[dict[str, Any]],
    ]:
        """
        基于 fingerprint 做 O(n) 精确匹配。

        Returns:
            (matched_pairs, unmatched_a, unmatched_b)
        """
        # 按 fingerprint 聚合 B 侧记录（允许同一指纹出现多次，用于后续重复检测）
        b_by_fp: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in records_b:
            fp = rec.get("__fingerprint", "")
            b_by_fp[fp].append(rec)

        matched: list[tuple[dict[str, Any], dict[str, Any]]] = []
        unmatched_a: list[dict[str, Any]] = []
        unmatched_b: list[dict[str, Any]] = []

        consumed_b: set[int] = set()
        for rec_a in records_a:
            fp = rec_a.get("__fingerprint", "")
            candidates = b_by_fp.get(fp, [])
            # 找到未消费的第一条 B 记录
            found = False
            for idx_b, rec_b in enumerate(candidates):
                obj_id = id(rec_b)
                if obj_id in consumed_b:
                    continue
                matched.append((rec_a, rec_b))
                consumed_b.add(obj_id)
                found = True
                break
            if not found:
                unmatched_a.append(rec_a)

        # B 侧未被消费的即为未匹配
        for rec in records_b:
            if id(rec) not in consumed_b:
                unmatched_b.append(rec)

        logger.info(
            f"Exact match: {len(matched)} matched, "
            f"{len(unmatched_a)} unmatched A, {len(unmatched_b)} unmatched B"
        )
        return matched, unmatched_a, unmatched_b

    @staticmethod
    def fuzzy_match(
        unmatched_a: list[dict[str, Any]],
        unmatched_b: list[dict[str, Any]],
        amount_tolerance: Decimal = Decimal("0.01"),
        time_tolerance_seconds: float = 5.0,
    ) -> tuple[
        list[tuple[dict[str, Any], dict[str, Any], Decimal]],
        list[dict[str, Any]],
        list[dict[str, Any]],
    ]:
        """
        对未匹配记录按金额 + 时间窗口做滑动匹配。

        Returns:
            (fuzzy_matched_triples, remaining_a, remaining_b)
            其中 triple = (rec_a, rec_b, match_score)
        """
        fuzzy_matched: list[tuple[dict[str, Any], dict[str, Any], Decimal]] = []
        remaining_a = list(unmatched_a)
        remaining_b = list(unmatched_b)

        consumed_b_indices: set[int] = set()

        for rec_a in remaining_a:
            amount_a = Matcher._get_amount(rec_a)
            time_a = Matcher._get_time(rec_a)
            best_idx = -1
            best_score = Decimal("0")

            for idx_b, rec_b in enumerate(remaining_b):
                if idx_b in consumed_b_indices:
                    continue
                amount_b = Matcher._get_amount(rec_b)
                time_b = Matcher._get_time(rec_b)

                if amount_a is None or amount_b is None or time_a is None or time_b is None:
                    continue

                amount_diff = abs(amount_a - amount_b)
                time_diff = abs((time_a - time_b).total_seconds())

                if amount_diff > amount_tolerance or time_diff > time_tolerance_seconds:
                    continue

                # 计算匹配分数：金额越接近、时间越接近分数越高
                amount_score = max(
                    Decimal("0"),
                    Decimal("1") - (amount_diff / (amount_tolerance or Decimal("1"))),
                )
                time_score = max(
                    Decimal("0"),
                    Decimal("1") - (Decimal(str(time_diff)) / Decimal(str(time_tolerance_seconds))),
                )
                score = (amount_score + time_score) / Decimal("2")

                if score > best_score:
                    best_score = score
                    best_idx = idx_b

            if best_idx >= 0:
                fuzzy_matched.append((rec_a, remaining_b[best_idx], best_score))
                consumed_b_indices.add(best_idx)

        remaining_b = [rec for idx, rec in enumerate(remaining_b) if idx not in consumed_b_indices]
        remaining_a = [rec for rec in remaining_a if id(rec) not in {id(m[0]) for m in fuzzy_matched}]

        logger.info(
            f"Fuzzy match: {len(fuzzy_matched)} fuzzy matched, "
            f"{len(remaining_a)} remaining A, {len(remaining_b)} remaining B"
        )
        return fuzzy_matched, remaining_a, remaining_b

    @staticmethod
    def _get_amount(record: dict[str, Any]) -> Decimal | None:
        """从记录中提取金额字段。"""
        for key in ("amount", "net_amount", "total_amount", "settlement_amount"):
            if key in record and record[key] is not None:
                try:
                    return Decimal(str(record[key]))
                except Exception:
                    pass
        return None

    @staticmethod
    def _get_time(record: dict[str, Any]) -> datetime | None:
        """从记录中提取时间字段并解析为 datetime。"""
        for key in ("timestamp", "time", "pay_time", "created_at", "biz_date"):
            if key in record and record[key] is not None:
                value = record[key]
                if isinstance(value, datetime):
                    return value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)
                if isinstance(value, str):
                    try:
                        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
                        return dt.astimezone(timezone.utc)
                    except ValueError:
                        pass
        return None


