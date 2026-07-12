"""
Module C 对账引擎。

负责场景路由、预处理、匹配、规则执行、口径适配、Module A 联动、AI 归因及结果持久化，
支持四种对账场景：INTERNAL / EXTERNAL_TRADE / EXTERNAL_FUND / ACCOUNTING。

Module C 架构设计要点：
1. 场景路由：四种对账场景（内部/外部交易/外部资金/账务口径）使用不同规则集
2. 口径适配：轻量推断模式，金额对不上时尝试常见调整（含税/手续费），提示人工确认
3. 汇总对账：外部资金场景支持明细对账降级为汇总对账（苹果IAP等无订单号场景）
4. Module A联动：汇率异常检测只在资金对账和账务对账场景启用，避免过度设计
5. 财务闭环：从交易发生（INTERNAL）→渠道确认（EXTERNAL_TRADE）→资金到账（EXTERNAL_FUND）→财务确认（ACCOUNTING）的完整链路
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from core.models import AnomalyResult, Severity as FrameworkSeverity
from core.orchestrator import Orchestrator
from module_c.adapter import CaliberAdapter
from module_c.ai_diagnoser import ReconciliationDiagnoser
from module_c.config import get_ai_config, get_db_path, get_module_a_db_path, get_tolerance
from module_c.matcher import Matcher
from module_c.models import Discrepancy, DiscrepancyType, ReconciliationJob, ReconciliationResult, SceneType, Severity
from module_c.module_a_link import ModuleALink
from module_c.preprocessor import Preprocessor
from module_c.rules.accounting import FeeVarianceRule, FxDifferenceRule, RealizedGainLossRule
from module_c.rules.external_fund import FeeMatchRule, RateDiscrepancyRule, SettlementNetRule
from module_c.rules.external_trade import (
    AmountCaliberRule,
    DuplicateCallbackRule,
    MissingWithToleranceRule,
    StatusCrossRule,
    TimeAlignmentRule,
)
from module_c.rules.internal import (
    AccountMismatchRule,
    AmountExactRule,
    DuplicateRule,
    MissingRule,
    StatusMatchRule,
    TimeDriftRule,
)
from module_c.storage import Storage


logger = logging.getLogger(__name__)


def _to_decimal(value: Any, default: Decimal | str = Decimal("0")) -> Decimal:
    """将任意值安全转换为 Decimal。"""
    if isinstance(value, Decimal):
        return value
    if value is None:
        return Decimal(str(default))
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        return Decimal(str(default))


class ReconciliationEngine:
    """对账引擎入口。"""

    RULESETS: dict[SceneType, list[type]] = {
        SceneType.INTERNAL: [
            AmountExactRule,
            StatusMatchRule,
            MissingRule,
            AccountMismatchRule,
            DuplicateRule,
            TimeDriftRule,
        ],
        SceneType.EXTERNAL_TRADE: [
            AmountCaliberRule,
            StatusCrossRule,
            MissingWithToleranceRule,
            DuplicateCallbackRule,
            TimeAlignmentRule,
        ],
        SceneType.EXTERNAL_FUND: [
            SettlementNetRule,
            FeeMatchRule,
            RateDiscrepancyRule,
        ],
        SceneType.ACCOUNTING: [
            FxDifferenceRule,
            RealizedGainLossRule,
            FeeVarianceRule,
        ],
    }

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        """
        Args:
            config: Module C 配置字典；为 None 时自动从 config.yaml 加载。
        """
        if config is None:
            from module_c.config import get_config
            config = get_config()
        self.config = config
        self.db_path = get_db_path()
        self.storage = Storage(self.db_path)
        self.adapter = CaliberAdapter()
        self.module_a_link = ModuleALink(get_module_a_db_path())

        ai_cfg = get_ai_config()
        self.ai = ReconciliationDiagnoser(
            api_key=ai_cfg.get("api_key"),
            mock_mode=ai_cfg.get("mock_mode", True),
        )

    def reconcile(
        self,
        scene_type: SceneType,
        records_a: list[dict[str, Any]],
        records_b: list[dict[str, Any]],
        source_a: str = "system_a",
        source_b: str = "system_b",
        biz_date: str = "",
        **kwargs: Any,
    ) -> ReconciliationJob:
        """
        执行一次对账任务。

        Args:
            scene_type: 对账场景
            records_a: A 侧记录列表
            records_b: B 侧记录列表
            source_a: A 侧来源标识
            source_b: B 侧来源标识
            biz_date: 业务日期
            **kwargs: 扩展参数（如 period 等）

        Returns:
            对账任务对象
        """
        job_id = kwargs.get("job_id") or self._generate_job_id(scene_type, biz_date)
        job = ReconciliationJob(
            job_id=job_id,
            scene_type=scene_type,
            source_a=source_a,
            source_b=source_b,
            biz_date=biz_date or kwargs.get("period", ""),
            status="running",
        )
        self.storage.create_job(job)

        try:
            # 1. 预处理
            processed_a = Preprocessor.preprocess(records_a, scene_type)
            processed_b = Preprocessor.preprocess(records_b, scene_type)

            # 2. 精确匹配
            matched, unmatched_a, unmatched_b = Matcher.exact_match(processed_a, processed_b)

            # 3. 模糊匹配（仅明细场景）
            fuzzy_matched: list[tuple[dict[str, Any], dict[str, Any], Decimal]] = []
            if scene_type in (SceneType.INTERNAL, SceneType.EXTERNAL_TRADE):
                tol = get_tolerance(scene_type.value)
                fuzzy_matched, unmatched_a, unmatched_b = Matcher.fuzzy_match(
                    unmatched_a,
                    unmatched_b,
                    amount_tolerance=_to_decimal(tol.get("amount", "0.01")),
                    time_tolerance_seconds=tol.get(
                        "time_seconds",
                        24 * 3600 if scene_type == SceneType.EXTERNAL_TRADE else 5.0,
                    ),
                )

            # 4. 保存匹配结果
            self._save_match_results(job_id, matched, fuzzy_matched, unmatched_a, unmatched_b)

            # 5. 统一异常检测框架：CrossReconStrategy ML 增强
            ml_discrepancies = self._run_cross_recon_ml(
                job_id, scene_type, biz_date, matched, fuzzy_matched, unmatched_a, unmatched_b
            )

            # 6. 构建规则上下文
            context = self._build_context(
                job_id=job_id,
                scene_type=scene_type,
                biz_date=biz_date,
                kwargs=kwargs,
            )

            # 7. 执行规则（所有规则统一返回 RuleResult）
            discrepancies: list[Discrepancy] = []
            fx_records: list[Any] = []
            for rule_cls in self.RULESETS.get(scene_type, []):
                rule = rule_cls()
                try:
                    rule_result = rule.apply(matched, unmatched_a, unmatched_b, context)
                    discrepancies.extend(rule_result.discrepancies)
                    if rule_result.fx_records:
                        fx_records.extend(rule_result.fx_records)
                    logger.info(f"Rule {rule.name} generated {len(rule_result.discrepancies)} discrepancies")
                except Exception as exc:
                    logger.error(f"Rule {rule.name} failed: {exc}")

            # 8. 合并 ML 差异与规则差异
            discrepancies.extend(ml_discrepancies)

            # 9. AI 归因
            for d in discrepancies:
                try:
                    summary, root_cause = self.ai.diagnose(d)
                    d.ai_summary = summary
                    d.ai_root_cause = root_cause
                except Exception as exc:
                    logger.warning(f"AI diagnose failed for discrepancy: {exc}")

            # 10. 保存差异
            self.storage.save_discrepancies(discrepancies)

            # 11. 保存账务场景的汇兑损益
            if fx_records:
                self.storage.save_fx_gain_loss(fx_records)

            # 12. 更新任务状态
            total_a = len(processed_a)
            total_b = len(processed_b)
            matched_count = len(matched) + len(fuzzy_matched)

            # 双边匹配率：分别计算 A/B 侧匹配率，取最小值反映短板（保守性原则）
            match_rate_a = (
                Decimal(matched_count) / Decimal(total_a) if total_a else Decimal(0)
            )
            match_rate_b = (
                Decimal(matched_count) / Decimal(total_b) if total_b else Decimal(0)
            )
            match_rate = min(match_rate_a, match_rate_b)

            job.status = "completed"
            job.match_rate = match_rate
            job.discrepancy_count = len(discrepancies)
            job.completed_at = datetime.utcnow()
            self.storage.update_job(job)

            logger.info(
                f"Reconciliation completed: {job_id} "
                f"matched={matched_count}, discrepancies={len(discrepancies)}, "
                f"match_rate_a={match_rate_a:.2%}, match_rate_b={match_rate_b:.2%}"
            )

        except Exception as exc:
            logger.exception(f"Reconciliation failed: {job_id}")
            job.status = "failed"
            job.error_message = str(exc)
            job.completed_at = datetime.utcnow()
            self.storage.update_job(job)
            # 不再 raise，让调用方通过 job.status 判断结果

        return job

    def _generate_job_id(self, scene_type: SceneType, biz_date: str) -> str:
        """生成对账任务 ID，biz_date 为空时用当前日期兜底。"""
        date_part = biz_date or datetime.utcnow().strftime("%Y%m%d")
        return f"{scene_type.value}-{date_part}-{uuid.uuid4().hex[:8]}"

    def _save_match_results(
        self,
        job_id: str,
        matched: list[tuple[dict[str, Any], dict[str, Any]]],
        fuzzy_matched: list[tuple[dict[str, Any], dict[str, Any], Decimal]],
        unmatched_a: list[dict[str, Any]],
        unmatched_b: list[dict[str, Any]],
    ) -> None:
        """保存匹配结果到 reconciliation_results 表。"""
        results: list[ReconciliationResult] = []
        pair_id = 1
        for rec_a, rec_b in matched:
            results.append(
                ReconciliationResult(
                    job_id=job_id,
                    side="A",
                    record_id=str(rec_a.get("record_id", rec_a.get("order_id", "unknown"))),
                    match_status="matched",
                    fingerprint=str(rec_a.get("__fingerprint", "")),
                    matched_pair_id=pair_id,
                    match_score=Decimal("1.0"),
                )
            )
            results.append(
                ReconciliationResult(
                    job_id=job_id,
                    side="B",
                    record_id=str(rec_b.get("record_id", rec_b.get("order_id", "unknown"))),
                    match_status="matched",
                    fingerprint=str(rec_b.get("__fingerprint", "")),
                    matched_pair_id=pair_id,
                    match_score=Decimal("1.0"),
                )
            )
            pair_id += 1

        for rec_a, rec_b, score in fuzzy_matched:
            results.append(
                ReconciliationResult(
                    job_id=job_id,
                    side="A",
                    record_id=str(rec_a.get("record_id", rec_a.get("order_id", "unknown"))),
                    match_status="fuzzy_matched",
                    fingerprint=str(rec_a.get("__fingerprint", "")),
                    matched_pair_id=pair_id,
                    match_score=score,
                )
            )
            results.append(
                ReconciliationResult(
                    job_id=job_id,
                    side="B",
                    record_id=str(rec_b.get("record_id", rec_b.get("order_id", "unknown"))),
                    match_status="fuzzy_matched",
                    fingerprint=str(rec_b.get("__fingerprint", "")),
                    matched_pair_id=pair_id,
                    match_score=score,
                )
            )
            pair_id += 1

        for rec in unmatched_a:
            results.append(
                ReconciliationResult(
                    job_id=job_id,
                    side="A",
                    record_id=str(rec.get("record_id", rec.get("order_id", "unknown"))),
                    match_status="unmatched",
                    fingerprint=str(rec.get("__fingerprint", "")),
                    matched_pair_id=-1,
                )
            )
        for rec in unmatched_b:
            results.append(
                ReconciliationResult(
                    job_id=job_id,
                    side="B",
                    record_id=str(rec.get("record_id", rec.get("order_id", "unknown"))),
                    match_status="unmatched",
                    fingerprint=str(rec.get("__fingerprint", "")),
                    matched_pair_id=-1,
                )
            )

        self.storage.save_results(results)

    def _run_cross_recon_ml(
        self,
        job_id: str,
        scene_type: SceneType,
        biz_date: str,
        matched: list[tuple[dict[str, Any], dict[str, Any]]],
        fuzzy_matched: list[tuple[dict[str, Any], dict[str, Any], Decimal]],
        unmatched_a: list[dict[str, Any]],
        unmatched_b: list[dict[str, Any]],
    ) -> list[Discrepancy]:
        """
        调用统一异常检测框架的 CrossReconStrategy，对匹配结果做 ML 增强检测。

        检测能力：
        - CaliberClusterDetector：发现金额比例口径模式
        - SeverityRankDetector：动态 Severity 分级
        - ArrivalTimePredictor：未匹配记录延迟到账预测
        - RootCauseClusterDetector：差异根因聚类（如有差异描述）
        """
        df = self._build_reconciliation_df(
            scene_type, biz_date, matched, fuzzy_matched, unmatched_a, unmatched_b
        )
        if df.empty:
            return []

        try:
            orchestrator = Orchestrator("detection_config.yaml")
            result = orchestrator.run(
                "cross_reconciliation",
                df,
                context={
                    "job_id": job_id,
                    "scene_type": scene_type.value,
                    "biz_date": biz_date,
                },
            )
        except Exception as exc:
            logger.exception(f"CrossReconStrategy failed for {job_id}: {exc}")
            return []

        discrepancies: list[Discrepancy] = []
        for anomaly in result.anomalies:
            try:
                d = self._anomaly_to_discrepancy(job_id, scene_type, anomaly)
                if d is not None:
                    discrepancies.append(d)
            except Exception as exc:
                logger.warning(f"Failed to convert ML anomaly to discrepancy: {exc}")

        logger.info(f"CrossReconStrategy generated {len(discrepancies)} ML discrepancies")
        return discrepancies

    def _build_reconciliation_df(
        self,
        scene_type: SceneType,
        biz_date: str,
        matched: list[tuple[dict[str, Any], dict[str, Any]]],
        fuzzy_matched: list[tuple[dict[str, Any], dict[str, Any], Decimal]],
        unmatched_a: list[dict[str, Any]],
        unmatched_b: list[dict[str, Any]],
    ) -> pd.DataFrame:
        """将匹配结果构建为 CrossReconStrategy 输入 DataFrame。"""
        import pandas as pd
        import numpy as np

        rows: list[dict[str, Any]] = []

        def _common_fields(record: dict[str, Any]) -> dict[str, Any]:
            return {
                "channel": str(record.get("channel", "UNKNOWN")).upper(),
                "currency": str(record.get("currency", "UNKNOWN")).upper(),
                "order_id": str(record.get("order_id", "")),
                "status": str(record.get("status", "")),
                "pay_time": record.get("pay_time", ""),
                "biz_date": biz_date,
                "scene_type": scene_type.value,
            }

        for rec_a, rec_b in matched:
            fields = _common_fields(rec_a)
            fields.update({
                "amount_a": float(_to_decimal(rec_a.get("amount", 0))),
                "amount_b": float(_to_decimal(rec_b.get("amount", 0))),
                "order_id_a": str(rec_a.get("order_id", "")),
                "order_id_b": str(rec_b.get("order_id", "")),
                "timestamp_a": rec_a.get("pay_time", ""),
                "timestamp_b": rec_b.get("pay_time", ""),
                "currency_a": str(rec_a.get("currency", "")).upper(),
                "currency_b": str(rec_b.get("currency", "")).upper(),
                "status_a": str(rec_a.get("status", "")),
                "status_b": str(rec_b.get("status", "")),
                "match_score": 1.0,
                "discrepancy_type": "MATCHED",
                "description": "精确匹配记录对",
            })
            rows.append(fields)

        for rec_a, rec_b, score in fuzzy_matched:
            fields = _common_fields(rec_a)
            fields.update({
                "amount_a": float(_to_decimal(rec_a.get("amount", 0))),
                "amount_b": float(_to_decimal(rec_b.get("amount", 0))),
                "order_id_a": str(rec_a.get("order_id", "")),
                "order_id_b": str(rec_b.get("order_id", "")),
                "timestamp_a": rec_a.get("pay_time", ""),
                "timestamp_b": rec_b.get("pay_time", ""),
                "currency_a": str(rec_a.get("currency", "")).upper(),
                "currency_b": str(rec_b.get("currency", "")).upper(),
                "status_a": str(rec_a.get("status", "")),
                "status_b": str(rec_b.get("status", "")),
                "match_score": float(score),
                "discrepancy_type": "FUZZY_MATCHED",
                "description": f"模糊匹配记录对，相似度={score:.3f}",
            })
            rows.append(fields)

        for rec in unmatched_a:
            fields = _common_fields(rec)
            fields.update({
                "amount_a": float(_to_decimal(rec.get("amount", 0))),
                "amount_b": np.nan,
                "order_id_a": str(rec.get("order_id", "")),
                "order_id_b": "",
                "timestamp_a": rec.get("pay_time", ""),
                "timestamp_b": "",
                "currency_a": str(rec.get("currency", "")).upper(),
                "currency_b": "",
                "status_a": str(rec.get("status", "")),
                "status_b": "",
                "match_score": 0.0,
                "discrepancy_type": "MISSING",
                "description": "A 侧未匹配记录",
            })
            rows.append(fields)

        for rec in unmatched_b:
            fields = _common_fields(rec)
            fields.update({
                "amount_a": np.nan,
                "amount_b": float(_to_decimal(rec.get("amount", 0))),
                "order_id_a": "",
                "order_id_b": str(rec.get("order_id", "")),
                "timestamp_a": "",
                "timestamp_b": rec.get("pay_time", ""),
                "currency_a": "",
                "currency_b": str(rec.get("currency", "")).upper(),
                "status_a": "",
                "status_b": str(rec.get("status", "")),
                "match_score": 0.0,
                "discrepancy_type": "MISSING",
                "description": "B 侧未匹配记录",
            })
            rows.append(fields)

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows)
        # 计算金额差异特征，供 SeverityRankDetector 使用
        df["amount_diff"] = (df["amount_a"].fillna(0) - df["amount_b"].fillna(0)).abs()
        base = df["amount_a"].fillna(df["amount_b"]).fillna(1).abs()
        df["amount_rel_diff"] = df["amount_diff"] / base.replace(0, np.nan)
        df["amount_rel_diff"] = df["amount_rel_diff"].fillna(0)
        return df

    def _anomaly_to_discrepancy(
        self,
        job_id: str,
        scene_type: SceneType,
        anomaly: AnomalyResult,
    ) -> Discrepancy | None:
        """将统一框架的 AnomalyResult 转换为 Module C 的 Discrepancy。"""
        mapping: dict[str, tuple[DiscrepancyType, Severity]] = {
            "CALIBER_PATTERN": (DiscrepancyType.CALIBER_MISMATCH, Severity.P2),
            "FUZZY_MATCH_CANDIDATE": (DiscrepancyType.AMOUNT_MISMATCH, Severity.P2),
            "DYNAMIC_SEVERITY": (DiscrepancyType.AMOUNT_MISMATCH, Severity.P1),
            "ARRIVAL_DELAY_PREDICTION": (DiscrepancyType.MISSING, Severity.P2),
            "ROOT_CAUSE_CLUSTER": (DiscrepancyType.AMOUNT_MISMATCH, Severity.P1),
        }

        disc_type, default_severity = mapping.get(
            anomaly.anomaly_type,
            (DiscrepancyType.AMOUNT_MISMATCH, Severity.P1),
        )

        severity = default_severity
        if anomaly.severity == FrameworkSeverity.P0:
            severity = Severity.P0
        elif anomaly.severity == FrameworkSeverity.P1:
            severity = Severity.P1
        elif anomaly.severity == FrameworkSeverity.P2:
            severity = Severity.P2

        affected = anomaly.affected_records[0] if anomaly.affected_records else {}
        record_a = {k: v for k, v in affected.items() if k.endswith("_a") or k in ("channel", "currency", "order_id", "status", "pay_time")}
        record_b = {k: v for k, v in affected.items() if k.endswith("_b") or k in ("channel", "currency", "order_id", "status", "pay_time")}

        return Discrepancy(
            job_id=job_id,
            scene_type=scene_type,
            discrepancy_type=disc_type,
            severity=severity,
            record_a=record_a or None,
            record_b=record_b or None,
            rule_triggered=f"ML:{anomaly.detector_name}",
            description=anomaly.description,
            ai_summary="",
            ai_root_cause=anomaly.suggested_action,
        )

    def _build_context(
        self,
        job_id: str,
        scene_type: SceneType,
        biz_date: str,
        kwargs: dict[str, Any],
    ) -> dict[str, Any]:
        """构建规则执行上下文。"""
        tol = get_tolerance(scene_type.value)
        context: dict[str, Any] = {
            "job_id": job_id,
            "scene_type": scene_type,
            "biz_date": biz_date,
            "adapter": self.adapter,
            "module_a_link": self.module_a_link,
            "amount_tolerance": _to_decimal(tol.get("amount", "0.01")),
        }

        if scene_type == SceneType.INTERNAL:
            context["time_tolerance_seconds"] = float(tol.get("time_seconds", 5.0))
        elif scene_type == SceneType.EXTERNAL_TRADE:
            context["time_tolerance_hours"] = float(tol.get("time_hours", 24.0))

        context.update(kwargs)
        return context


