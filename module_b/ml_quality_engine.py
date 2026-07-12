"""
Module B 机器学习数据质量引擎。

职责：基于历史基线，发现规则引擎无法覆盖的未知异常。
支持四种检测：
1. 字段完整性漂移（completeness drift）
2. 金额分布漂移（PSI）
3. 渠道时序异常（channel timeseries anomaly）
4. 单条记录异常（Isolation Forest）

所有阈值/参数从 YAML 配置读取，不硬编码。
"""

from __future__ import annotations

import json
import sqlite3
import dataclasses
from dataclasses import dataclass, field as dc_field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import LabelEncoder


@dataclass
class MLAlert:
    """ML 检测发现的异常。"""

    alert_type: str          # completeness_drift / psi_drift / channel_anomaly / record_anomaly
    severity: str            # P0 / P1 / P2
    message: str             # 人类可读的描述
    field: str | None = None
    expected: Any = None
    actual: Any = None
    diff: float = 0.0
    sample_cases: list[dict] = dc_field(default_factory=list)
    suggestion: str = ""


class MLQualityEngine:
    """ML 数据质量引擎。"""

    def __init__(self, db_path: str | Path, config: dict[str, Any] | None = None) -> None:
        self.db_path = Path(db_path)
        self.config = config or {}
        self.ml_cfg = self.config.get("ml_quality", {})

        # 各检测开关
        self._completeness_enabled = self.ml_cfg.get("completeness_drift", {}).get("enabled", True)
        self._psi_enabled = self.ml_cfg.get("distribution_drift", {}).get("enabled", True)
        self._channel_enabled = self.ml_cfg.get("channel_anomaly", {}).get("enabled", True)
        self._time_pattern_enabled = self.ml_cfg.get("time_pattern", {}).get("enabled", True)
        self._record_enabled = self.ml_cfg.get("record_anomaly", {}).get("enabled", True)
        self._rare_combination_enabled = self.ml_cfg.get("rare_combination", {}).get("enabled", True)

        # 初始化 SQLite 表
        self._init_db()

    # ------------------------------------------------------------------
    # 数据库初始化
    # ------------------------------------------------------------------

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS ml_baseline (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    build_date TEXT NOT NULL,
                    total_rows INTEGER,
                    total_amount REAL,
                    amount_bin_boundaries_json TEXT,
                    amount_bin_percentages_json TEXT,
                    completeness_json TEXT,
                    channel_distribution_json TEXT,
                    hour_distribution_json TEXT,
                    amount_stats_json TEXT,
                    combination_distribution_json TEXT,
                    training_sample_json TEXT
                )
            """)
            conn.commit()

    # ------------------------------------------------------------------
    # 基线管理
    # ------------------------------------------------------------------

    def build_baseline(self, df: pd.DataFrame, build_date: str | None = None) -> None:
        """
        用正常数据构建统计基线。
        建议首次部署时调用，后续每日自动更新。
        """
        if build_date is None:
            from datetime import date
            build_date = str(date.today())

        stats = self._compute_daily_stats(df)

        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO ml_baseline
                (build_date, total_rows, total_amount,
                 amount_bin_boundaries_json, amount_bin_percentages_json,
                 completeness_json, channel_distribution_json,
                 hour_distribution_json, amount_stats_json,
                 combination_distribution_json, training_sample_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                build_date,
                stats["total_rows"],
                stats["total_amount"],
                json.dumps(stats["amount_bin_boundaries"]),
                json.dumps(stats["amount_bin_percentages"]),
                json.dumps(stats["completeness"]),
                json.dumps(stats["channel_distribution"]),
                json.dumps(stats["hour_distribution"]),
                json.dumps(stats["amount_stats"]),
                json.dumps(stats["combination_distribution"]),
                json.dumps(stats["training_sample"]),
            ))
            conn.commit()

        logger.info(f"ML baseline built for {build_date}: {stats['total_rows']} rows")

    def _compute_daily_stats(self, df: pd.DataFrame) -> dict[str, Any]:
        """计算单日统计特征。"""
        working = df.copy()

        # 金额分箱（等频，10 箱）
        n_bins = self.ml_cfg.get("distribution_drift", {}).get("bins", 10)
        amount_quantiles = working["amount"].quantile(np.linspace(0, 1, n_bins + 1)).tolist()
        try:
            amount_bins = pd.cut(working["amount"], bins=amount_quantiles, include_lowest=True, duplicates="drop")
        except ValueError:
            amount_bins = pd.cut(working["amount"], bins=n_bins, include_lowest=True)
        bin_percentages = amount_bins.value_counts(normalize=True).sort_index().tolist()

        completeness: dict[str, float] = {}
        for col in working.columns:
            if col in ["pay_time", "amount"]:
                continue
            # 统一用 notna() 计算填充率，避免 None 被 astype(str) 转成 "nan" 导致误判
            completeness[col] = round(working[col].notna().sum() / len(working), 4)

        # 渠道分布
        channel_dist = working.groupby("channel")["amount"].sum().to_dict()
        total = sum(channel_dist.values())
        channel_dist = {k: round(v / total, 4) for k, v in channel_dist.items()}

        # 小时分布
        working["hour"] = pd.to_datetime(working["pay_time"]).dt.hour
        hour_dist = working.groupby("hour").size().to_dict()
        total_hours = sum(hour_dist.values())
        hour_dist = {str(k): round(v / total_hours, 4) for k, v in hour_dist.items()}

        # 金额统计量
        amount_stats = {
            "mean": float(working["amount"].mean()),
            "std": float(working["amount"].std()),
            "min": float(working["amount"].min()),
            "max": float(working["amount"].max()),
            "median": float(working["amount"].median()),
        }

        # 组合分布（用于罕见组合检测）
        combination_cfg = self.ml_cfg.get("rare_combination", {})
        combination_fields = combination_cfg.get("fields", ["channel", "currency"])
        combination_dist: dict[str, dict[str, Any]] = {}
        valid_combo_fields = [f for f in combination_fields if f in working.columns]
        if valid_combo_fields:
            combo_counts = working.groupby(valid_combo_fields, dropna=False).size()
            total_combo = len(working)
            for combo, count in combo_counts.items():
                key = "|".join(str(c) for c in (combo if isinstance(combo, tuple) else [combo]))
                combination_dist[key] = {
                    "count": int(count),
                    "support": round(count / total_combo, 4),
                }

        # 训练样本（用于 Isolation Forest，最多 5000 条）
        sample_size = min(5000, len(working))
        sample_df = working.sample(n=sample_size)[["amount", "hour", "channel", "status"]].copy()
        sample_df["hour"] = pd.to_datetime(working.loc[sample_df.index, "pay_time"]).dt.hour
        training_sample = sample_df.to_dict(orient="records")

        return {
            "total_rows": len(working),
            "total_amount": float(working["amount"].sum()),
            "amount_bin_boundaries": amount_quantiles,
            "amount_bin_percentages": bin_percentages,
            "completeness": completeness,
            "channel_distribution": channel_dist,
            "hour_distribution": hour_dist,
            "amount_stats": amount_stats,
            "combination_distribution": combination_dist,
            "training_sample": training_sample,
        }

    def _load_latest_baseline(self) -> dict[str, Any] | None:
        """加载最新的基线。"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT * FROM ml_baseline
                ORDER BY build_date DESC
                LIMIT 1
            """)
            row = cursor.fetchone()
            if not row:
                return None

            colnames = [d[0] for d in cursor.description]
            return {col: val for col, val in zip(colnames, row)}

    def has_baseline(self) -> bool:
        """检查是否已有基线。"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) FROM ml_baseline")
            return cursor.fetchone()[0] > 0

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------

    def run_daily_check(self, today_df: pd.DataFrame) -> list[MLAlert]:
        """
        每日质量扫描主入口。
        返回所有 ML 发现的异常列表。
        """
        baseline_row = self._load_latest_baseline()
        if baseline_row is None:
            logger.warning("⚠️ 无 ML 基线，跳过 ML 检测。请先执行 --build-baseline")
            return []

        # 解析基线
        baseline = {
            "amount_bin_boundaries": json.loads(baseline_row["amount_bin_boundaries_json"]),
            "amount_bin_percentages": json.loads(baseline_row["amount_bin_percentages_json"]),
            "completeness": json.loads(baseline_row["completeness_json"]),
            "channel_distribution": json.loads(baseline_row["channel_distribution_json"]),
            "hour_distribution": json.loads(baseline_row["hour_distribution_json"]),
            "amount_stats": json.loads(baseline_row["amount_stats_json"]),
            "combination_distribution": json.loads(baseline_row["combination_distribution_json"] or "{}"),
            "training_sample": json.loads(baseline_row["training_sample_json"]),
            "total_rows": baseline_row["total_rows"],
            "total_amount": baseline_row["total_amount"],
        }

        # 新路径：通过统一异常检测框架执行
        try:
            from core.orchestrator import Orchestrator

            cfg = self.config or {}
            orch = Orchestrator(cfg)
            context = {"baseline": baseline, "job_id": f"ml_daily_{datetime.utcnow().strftime('%Y%m%d')}"}
            result = orch.run("report_integrity", today_df, context=context)
            alerts = self._convert_anomalies_to_alerts(result.anomalies)
        except Exception as exc:
            logger.warning(f"统一框架执行失败，回退到原有检测逻辑: {exc}")
            alerts = self._run_legacy_checks(today_df, baseline)

        if alerts:
            logger.warning(f"🤖 ML 质量扫描发现 {len(alerts)} 个异常:")
            for a in alerts:
                logger.warning(f"   [{a.severity}] {a.alert_type}: {a.message}")
        else:
            logger.info("🤖 ML 质量扫描: 无异常")

        return alerts

    def _run_legacy_checks(self, today_df: pd.DataFrame, baseline: dict) -> list[MLAlert]:
        """兼容旧检测逻辑（统一框架失败时回退）。"""
        alerts: list[MLAlert] = []

        if self._completeness_enabled:
            alerts.extend(self._check_completeness_drift(today_df, baseline))

        if self._psi_enabled:
            alerts.extend(self._check_psi_drift(today_df, baseline))

        if self._channel_enabled:
            alerts.extend(self._check_channel_anomaly(today_df, baseline))

        if self._time_pattern_enabled:
            alerts.extend(self._check_time_pattern(today_df, baseline))

        if self._record_enabled:
            alerts.extend(self._check_record_anomalies(today_df, baseline))

        if self._rare_combination_enabled:
            alerts.extend(self._check_rare_combination(today_df, baseline))

        return alerts

    def _convert_anomalies_to_alerts(
        self,
        anomalies: list[Any],
    ) -> list[MLAlert]:
        """将统一框架的 AnomalyResult 转换为 MLAlert。"""
        alerts: list[MLAlert] = []
        for a in anomalies:
            metadata = a.metadata or {}
            affected = a.affected_records[0] if a.affected_records else None
            alerts.append(
                MLAlert(
                    alert_type=a.anomaly_type,
                    severity=a.severity.value,
                    message=a.description,
                    field=metadata.get("field") or metadata.get("fields"),
                    expected=metadata.get("expected") if "expected" in metadata else None,
                    actual=metadata.get("actual") if "actual" in metadata else (affected or metadata.get("today_mean") or metadata.get("today_pct")),
                    diff=a.score or 0.0,
                    sample_cases=a.affected_records[:3],
                    suggestion=a.suggested_action,
                )
            )
        return alerts

    # ------------------------------------------------------------------
    # 检测 1：字段完整性漂移
    # ------------------------------------------------------------------

    def _check_completeness_drift(
        self, today_df: pd.DataFrame, baseline: dict
    ) -> list[MLAlert]:
        """对比今日字段填充率 vs 基线，发现漂移。"""
        cfg = self.ml_cfg.get("completeness_drift", {})
        threshold = cfg.get("threshold_zscore", 3.0)
        p0_threshold = cfg.get("p0_zscore", 5.0)

        alerts = []
        baseline_comp = baseline["completeness"]

        for col in today_df.columns:
            if col in ["pay_time", "amount"]:
                continue

            # 统一用 notna() 计算填充率，避免 None 被 astype(str) 转成 "nan" 误判
            today_rate = today_df[col].notna().sum() / len(today_df)

            baseline_rate = baseline_comp.get(col)
            if baseline_rate is None:
                continue

            # 简化 Z-Score：用二项分布标准差近似
            # σ = sqrt(p*(1-p)/n)
            n = len(today_df)
            p = baseline_rate
            std = np.sqrt(p * (1 - p) / n) if n > 0 else 0
            if std == 0:
                # 边界 case：基线填充率 0% 或 100%，无法算 Z-Score
                if baseline_rate == 1.0 and today_rate < 1.0:
                    z = float('inf')  # 应该完全填充但今日没填满
                elif baseline_rate == 0.0 and today_rate > 0.0:
                    z = float('inf')  # 基线全空但今日有值了
                else:
                    continue  # 两者都是 0 或 1，且相同
            else:
                z = (today_rate - baseline_rate) / std
            if abs(z) > threshold:
                severity = "P0" if abs(z) > p0_threshold else "P1"
                alerts.append(MLAlert(
                    alert_type="completeness_drift",
                    severity=severity,
                    field=col,
                    message=f"字段填充率漂移: {col} 今日 {today_rate:.1%}, 基线 {baseline_rate:.1%}, z={z:.2f}",
                    expected=round(baseline_rate, 4),
                    actual=round(today_rate, 4),
                    diff=round(today_rate - baseline_rate, 4),
                    suggestion="检查上游系统是否有字段缺失或埋点变更",
                ))

        return alerts

    # ------------------------------------------------------------------
    # 检测 2：PSI 金额分布漂移
    # ------------------------------------------------------------------

    def _check_psi_drift(
        self, today_df: pd.DataFrame, baseline: dict
    ) -> list[MLAlert]:
        """用 PSI 和均值漂移检测金额分布是否突变。"""
        cfg = self.ml_cfg.get("distribution_drift", {})
        psi_threshold = cfg.get("psi_threshold", 0.25)
        mean_shift_threshold = cfg.get("mean_shift_threshold", 0.3)
        psi_p0_threshold = cfg.get("psi_p0_threshold", 0.5)
        mean_shift_p0_threshold = cfg.get("mean_shift_p0_threshold", 0.5)
        field = cfg.get("field", "amount")

        if field not in today_df.columns:
            return []

        alerts = []

        # ---- PSI 检测（分布形状变化） ----
        boundaries = baseline["amount_bin_boundaries"]
        if len(boundaries) >= 2:
            today_bins = pd.cut(
                today_df[field],
                bins=boundaries,
                include_lowest=True,
                labels=False,
            )
            today_counts = today_bins.value_counts().sort_index()

            n_bins = len(boundaries) - 1
            today_perc = pd.Series(0.0, index=range(n_bins))
            for idx, count in today_counts.items():
                if 0 <= idx < n_bins:
                    today_perc[idx] = count
            today_perc = today_perc / len(today_df)

            baseline_perc = pd.Series(baseline["amount_bin_percentages"], index=range(n_bins))

            psi = 0.0
            for i in range(n_bins):
                e = baseline_perc.iloc[i]
                a = today_perc.iloc[i]
                e = max(e, 0.0001)
                a = max(a, 0.0001)
                psi += (a - e) * np.log(a / e)

            if psi > psi_threshold:
                severity = "P0" if psi > psi_p0_threshold else "P1"
                alerts.append(MLAlert(
                    alert_type="psi_drift",
                    severity=severity,
                    field=field,
                    message=f"金额分布显著漂移: PSI={psi:.4f} (阈值 {psi_threshold})",
                    expected=f"基线分布 (PSI=0)",
                    actual=f"今日分布 (PSI={psi:.4f})",
                    diff=round(psi, 4),
                    suggestion="检查是否有刷单、促销、汇率突变或上游数据源变更",
                ))

        # ---- 均值漂移检测（分布中心变化） ----
        baseline_stats = baseline.get("amount_stats", {})
        baseline_mean = baseline_stats.get("mean")
        if baseline_mean and baseline_mean != 0:
            today_mean = float(today_df[field].mean())
            mean_shift = abs(today_mean - baseline_mean) / baseline_mean
            if mean_shift > mean_shift_threshold:
                severity = "P0" if mean_shift > mean_shift_p0_threshold else "P1"
                alerts.append(MLAlert(
                    alert_type="mean_drift",
                    severity=severity,
                    field=field,
                    message=f"金额均值漂移: 今日均值={today_mean:.2f}, 基线均值={baseline_mean:.2f}, 相对漂移={mean_shift:.1%} (阈值 {mean_shift_threshold:.1%})",
                    expected=round(baseline_mean, 2),
                    actual=round(today_mean, 2),
                    diff=round(mean_shift, 4),
                    suggestion="检查是否有价格调整、促销策略变更或上游数据源异常",
                ))

        return alerts

    # ------------------------------------------------------------------
    # 检测 3：渠道时序异常
    # ------------------------------------------------------------------

    def _check_channel_anomaly(
        self, today_df: pd.DataFrame, baseline: dict
    ) -> list[MLAlert]:
        """检测渠道金额占比是否异常偏离基线。"""
        cfg = self.ml_cfg.get("channel_anomaly", {})
        threshold = cfg.get("zscore_threshold", 3.0)
        p0_threshold = cfg.get("p0_zscore", 5.0)

        baseline_ch = baseline["channel_distribution"]

        # 今日渠道占比
        today_ch = today_df.groupby("channel")["amount"].sum().to_dict()
        total = sum(today_ch.values())
        if total == 0:
            return []
        today_ch = {k: v / total for k, v in today_ch.items()}

        alerts = []
        for channel, baseline_pct in baseline_ch.items():
            today_pct = today_ch.get(channel, 0.0)
            # 二项分布标准差近似
            n = len(today_df)
            p = baseline_pct
            std = np.sqrt(p * (1 - p) / n) if n > 0 else 0
            if std == 0:
                continue

            z = (today_pct - baseline_pct) / std
            if abs(z) > threshold:
                severity = "P0" if abs(z) > p0_threshold else "P1"
                alerts.append(MLAlert(
                    alert_type="channel_anomaly",
                    severity=severity,
                    field="channel",
                    message=f"渠道占比异常: {channel} 今日 {today_pct:.1%}, 基线 {baseline_pct:.1%}, z={z:.2f}",
                    expected=round(baseline_pct, 4),
                    actual=round(today_pct, 4),
                    diff=round(today_pct - baseline_pct, 4),
                    suggestion=f"检查 {channel} 通道是否故障或被风控",
                ))

        # 新增渠道检测
        for channel in today_ch:
            if channel not in baseline_ch and today_ch[channel] > 0.05:
                alerts.append(MLAlert(
                    alert_type="channel_anomaly",
                    severity="P1",
                    field="channel",
                    message=f"新增高占比渠道: {channel} 今日占比 {today_ch[channel]:.1%}，基线中未出现",
                    suggestion="检查是否有新渠道接入或数据源混入了测试数据",
                ))

        return alerts

    # ------------------------------------------------------------------
    # 检测 3.5：时间模式异常（按小时分布）
    # ------------------------------------------------------------------

    def _check_time_pattern(
        self, today_df: pd.DataFrame, baseline: dict
    ) -> list[MLAlert]:
        """检测交易时间分布是否异常（如凌晨 burst）。"""
        cfg = self.ml_cfg.get("time_pattern", {})
        threshold = cfg.get("zscore_threshold", 5.0)
        top_n = cfg.get("top_n", 5)
        severity_hours = set(cfg.get("severity_hours", [2, 3, 4]))
        severity_boost = int(cfg.get("severity_boost", 1))

        baseline_hour = baseline.get("hour_distribution", {})
        if not baseline_hour:
            return []

        # 今日小时分布
        today_df = today_df.copy()
        today_df["hour"] = pd.to_datetime(today_df["pay_time"]).dt.hour
        today_hour_counts = today_df.groupby("hour").size().to_dict()
        total_today = len(today_df)
        if total_today == 0:
            return []
        today_hour = {str(h): c / total_today for h, c in today_hour_counts.items()}

        alert_candidates = []
        for hour_str, baseline_pct in baseline_hour.items():
            hour = int(hour_str)
            today_pct = today_hour.get(str(hour), 0.0)

            # 二项分布标准差近似
            n = total_today
            p = baseline_pct
            std = np.sqrt(p * (1 - p) / n) if n > 0 else 0
            if std == 0:
                # 基线该小时占比为 0，今日有值即异常
                if today_pct > 0:
                    z = float('inf')
                else:
                    continue
            else:
                z = (today_pct - baseline_pct) / std

            if abs(z) > threshold:
                base_severity = "P0" if abs(z) > 5 else "P1"
                # 凌晨时段提升 severity
                if hour in severity_hours:
                    severity = self._boost_severity(base_severity, severity_boost)
                else:
                    severity = base_severity

                alert_candidates.append({
                    "hour": hour,
                    "z": z,
                    "today_pct": today_pct,
                    "baseline_pct": baseline_pct,
                    "severity": severity,
                })

        # 只保留最严重的 top_n，避免正常时段的降低噪音淹没报告
        alert_candidates.sort(key=lambda x: abs(x["z"]), reverse=True)
        alert_candidates = alert_candidates[:top_n]

        alerts = []
        for item in alert_candidates:
            hour = item["hour"]
            alerts.append(MLAlert(
                alert_type="time_pattern",
                severity=item["severity"],
                field="pay_time",
                message=f"时间模式异常: {hour:02d}:00 今日 {item['today_pct']:.1%}, 基线 {item['baseline_pct']:.1%}, z={item['z']:.2f}",
                expected=round(item["baseline_pct"], 4),
                actual=round(item["today_pct"], 4),
                diff=round(item["today_pct"] - item["baseline_pct"], 4),
                suggestion=f"检查 {hour:02d}:00 时段是否有批量任务、刷单或系统异常",
            ))

        return alerts

    def _boost_severity(self, severity: str, boost: int) -> str:
        """提升 severity 级别（P2->P1->P0）。"""
        order = {"P2": 0, "P1": 1, "P0": 2}
        current = order.get(severity, 0)
        new_level = min(2, current + boost)
        return {v: k for k, v in order.items()}[new_level]

    # ------------------------------------------------------------------
    # 检测 3.6：罕见组合检测
    # ------------------------------------------------------------------

    def _check_rare_combination(
        self, today_df: pd.DataFrame, baseline: dict
    ) -> list[MLAlert]:
        """检测今日出现频率显著高于基线的罕见/低频字段组合。"""
        cfg = self.ml_cfg.get("rare_combination", {})
        combination_fields = cfg.get("fields", ["channel", "currency"])
        min_support = cfg.get("min_support", 0.03)
        rare_threshold = cfg.get("rare_threshold", 0.05)
        ratio_threshold = cfg.get("ratio_threshold", 3.0)
        top_n = cfg.get("top_n", 10)
        default_severity = cfg.get("severity", "P1")

        baseline_combo = baseline.get("combination_distribution", {})
        if not baseline_combo:
            return []

        valid_combo_fields = [f for f in combination_fields if f in today_df.columns]
        if not valid_combo_fields:
            return []

        combo_counts = today_df.groupby(valid_combo_fields, dropna=False).size()
        total_today = len(today_df)

        rare_alerts = []
        for combo, count in combo_counts.items():
            key = "|".join(str(c) for c in (combo if isinstance(combo, tuple) else [combo]))
            today_support = count / total_today
            baseline_info = baseline_combo.get(key)
            baseline_support = baseline_info.get("support", 0) if baseline_info else 0
            baseline_count = baseline_info.get("count", 0) if baseline_info else 0

            # 触发条件：基线罕见（支持度 < rare_threshold）
            # 且今日显著出现（支持度 >= min_support）
            # 且今日相对基线大幅跃升（>= ratio_threshold 倍）
            is_rare = False
            if baseline_support < rare_threshold and today_support >= min_support:
                if baseline_support > 0 and today_support / baseline_support >= ratio_threshold:
                    is_rare = True
                elif baseline_info is None:
                    # 基线中完全未出现，但今日显著出现
                    is_rare = True

            if is_rare:
                rare_alerts.append({
                    "key": key,
                    "count": int(count),
                    "support": round(today_support, 4),
                    "baseline_count": baseline_count,
                    "baseline_support": round(baseline_support, 4),
                })

        # 按今日 count 排序取 top N
        rare_alerts.sort(key=lambda x: x["count"], reverse=True)
        rare_alerts = rare_alerts[:top_n]

        if not rare_alerts:
            return []

        alerts = []
        for item in rare_alerts:
            alerts.append(MLAlert(
                alert_type="rare_combination",
                severity=default_severity,
                field="|".join(valid_combo_fields),
                message=f"罕见组合异常: {item['key']} 今日 {item['count']} 次 ({item['support']:.2%})，基线 {item['baseline_count']} 次 ({item['baseline_support']:.2%})",
                expected=item["baseline_count"],
                actual=item["count"],
                diff=round(item["support"] - item["baseline_support"], 4),
                suggestion="检查该组合是否符合业务规则，可能为测试数据、刷单或数据口径错误",
            ))

        return alerts

    # ------------------------------------------------------------------
    # 检测 4：单条记录异常（Isolation Forest）
    # ------------------------------------------------------------------

    def _check_record_anomalies(
        self, today_df: pd.DataFrame, baseline: dict
    ) -> list[MLAlert]:
        """
        用 Isolation Forest + 业务规则互补检测异常单条记录。

        Isolation Forest 擅长发现未知模式异常，但对强业务规则异常（如金额超范围）
        可能不够敏感。因此增加金额范围规则作为补充，两者结果合并输出。
        """
        cfg = self.ml_cfg.get("record_anomaly", {})
        contamination = cfg.get("contamination", 0.01)
        top_n = cfg.get("top_n", 10)
        amount_range_multiplier = cfg.get("amount_range_multiplier", 1.5)
        amount_min_multiplier = cfg.get("amount_min_multiplier", 0.5)
        severity_hours = set(cfg.get("severity_hours", [2, 3, 4]))

        training_samples = baseline.get("training_sample", [])
        if len(training_samples) < 100:
            logger.warning("训练样本不足，跳过单条记录异常检测")
            return []

        # 训练集统计量（用于标准化和范围规则）
        amount_stats = baseline.get("amount_stats", {})
        fit_stats = {
            "amount_mean": amount_stats.get("mean"),
            "amount_std": amount_stats.get("std") or 1.0,
            "amount_max": amount_stats.get("max"),
            "amount_min": amount_stats.get("min"),
        }
        train_min = amount_stats.get("min", 0) or 0
        train_max = amount_stats.get("max", 0) or 0

        # 构建训练集
        train_df = pd.DataFrame(training_samples)
        train_features = self._extract_features(train_df, fit_stats=fit_stats)
        if train_features.empty:
            return []

        # 构建今日特征（用训练集统计量标准化）
        today_features = self._extract_features(today_df, fit_stats=fit_stats)
        if today_features.empty:
            return []

        alerts: list[MLAlert] = []

        # ------------------------------------------------------------------
        # 子检测 A：业务规则强异常（金额超出历史范围 + 罕见多维组合）
        # ------------------------------------------------------------------
        today_df = today_df.copy()
        today_df["hour"] = pd.to_datetime(today_df["pay_time"]).dt.hour
        extreme_mask = (
            (today_df["amount"] > train_max * amount_range_multiplier)
            | (today_df["amount"] < train_min * amount_min_multiplier)
        )
        # 凌晨时段进一步强化
        night_mask = today_df["hour"].isin(severity_hours)
        rule_anomaly_mask = extreme_mask & night_mask

        for _, row in today_df[rule_anomaly_mask].head(top_n).iterrows():
            alerts.append(MLAlert(
                alert_type="record_anomaly",
                severity="P0",
                field="record",
                message=(
                    f"极端异常记录: order_id={row.get('order_id', 'N/A')}, "
                    f"amount={row['amount']:.2f}, channel={row.get('channel', 'N/A')}, "
                    f"currency={row.get('currency', 'N/A')}, status={row.get('status', 'N/A')}, "
                    f"hour={row['hour']:02d}"
                ),
                actual={
                    "order_id": str(row.get("order_id", "")),
                    "amount": float(row["amount"]),
                    "channel": str(row.get("channel", "")),
                    "currency": str(row.get("currency", "")),
                    "status": str(row.get("status", "")),
                    "pay_time": str(row.get("pay_time", "")),
                },
                diff=round(abs(row["amount"] - train_max) / max(train_max, 1), 4),
                suggestion="人工复核该笔交易：金额超出历史范围且发生在凌晨，可能为刷单、测试数据或系统错误",
            ))

        # ------------------------------------------------------------------
        # 子检测 B：Isolation Forest 通用异常模式
        # ------------------------------------------------------------------
        model = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_estimators=100,  # 硬编码：树的数量，属于算法稳定性参数，不纳入业务配置
        )
        model.fit(train_features)

        # 打分（anomaly_score 越大越异常）
        scores = -model.score_samples(today_features)
        today_df["anomaly_score"] = scores

        # 显著性过滤：只有当最高分超过阈值时才认为有异常
        max_score = today_df["anomaly_score"].max()
        significance_threshold = cfg.get("significance_threshold", 0.75)
        if max_score >= significance_threshold:
            # 取 Top N，但排除已经由规则检测出的记录
            rule_order_ids = {a.actual.get("order_id", "") for a in alerts}
            top_anomalies = today_df.nlargest(top_n * 2, "anomaly_score")
            count = 0
            for _, row in top_anomalies.iterrows():
                oid = str(row.get("order_id", ""))
                if oid in rule_order_ids:
                    continue
                if row["anomaly_score"] < 0.5:
                    continue
                alerts.append(MLAlert(
                    alert_type="record_anomaly",
                    severity="P2",
                    field="record",
                    message=f"异常记录: order_id={row.get('order_id', 'N/A')}, "
                            f"amount={row['amount']:.2f}, "
                            f"channel={row.get('channel', 'N/A')}, "
                            f"score={row['anomaly_score']:.3f}",
                    actual={
                        "order_id": oid,
                        "amount": float(row["amount"]),
                        "channel": str(row.get("channel", "")),
                        "status": str(row.get("status", "")),
                        "pay_time": str(row.get("pay_time", "")),
                    },
                    diff=round(row["anomaly_score"], 3),
                    suggestion="人工复核该笔交易，检查是否为刷单、测试数据或系统错误",
                ))
                count += 1
                if count >= top_n:
                    break

        return alerts

    def _extract_features(self, df: pd.DataFrame, fit_stats: dict[str, Any] | None = None) -> pd.DataFrame:
        """提取 Isolation Forest 用的数值特征。"""
        if df.empty:
            return pd.DataFrame()

        features = pd.DataFrame()
        amount = df["amount"].astype(float)
        features["amount"] = amount

        # 金额标准化特征：突出偏离历史均值的极端金额
        if fit_stats is not None and fit_stats.get("amount_mean") is not None:
            mean = fit_stats["amount_mean"]
            std = fit_stats["amount_std"] or 1.0
        else:
            mean = float(amount.mean())
            std = float(amount.std()) or 1.0
        features["amount_zscore"] = (amount - mean) / std

        # 金额相对历史最大值的倍数：对刷单/大额异常特别敏感
        if fit_stats is not None and fit_stats.get("amount_max") is not None:
            train_max = fit_stats["amount_max"] or 1.0
            train_min = fit_stats.get("amount_min", 0) or 0
        else:
            train_max = float(amount.max()) or 1.0
            train_min = float(amount.min()) or 0
        features["amount_ratio_to_max"] = amount / train_max

        # 是否超出历史金额范围（强异常信号）
        features["amount_out_of_range"] = ((amount > train_max * 1.5) | (amount < train_min * 0.5)).astype(float)
        if "hour" in df.columns:
            features["hour"] = df["hour"].astype(float)
        elif "pay_time" in df.columns:
            features["hour"] = pd.to_datetime(df["pay_time"]).dt.hour.astype(float)
        else:
            features["hour"] = 12.0

        # 渠道编码
        if "channel" in df.columns:
            le = LabelEncoder()
            features["channel_enc"] = le.fit_transform(df["channel"].astype(str))
        else:
            features["channel_enc"] = 0

        # 状态编码
        if "status" in df.columns:
            le = LabelEncoder()
            features["status_enc"] = le.fit_transform(df["status"].astype(str))
        else:
            features["status_enc"] = 0

        # 币种编码
        if "currency" in df.columns:
            le = LabelEncoder()
            features["currency_enc"] = le.fit_transform(df["currency"].astype(str))
        else:
            features["currency_enc"] = 0

        return features.fillna(0)

    # ------------------------------------------------------------------
    # 工具：格式化输出（供 AI Diagnoser 使用）
    # ------------------------------------------------------------------

    @staticmethod
    def format_for_ai(alerts: list[MLAlert]) -> dict[str, Any]:
        """将 MLAlert 列表格式化为 AI 诊断可用的摘要。"""
        if not alerts:
            return {"has_ml_alerts": False, "summary": "ML 扫描无异常"}

        by_type: dict[str, list[MLAlert]] = {}
        for a in alerts:
            by_type.setdefault(a.alert_type, []).append(a)

        return {
            "has_ml_alerts": True,
            "total_alerts": len(alerts),
            "p0_count": sum(1 for a in alerts if a.severity == "P0"),
            "p1_count": sum(1 for a in alerts if a.severity == "P1"),
            "p2_count": sum(1 for a in alerts if a.severity == "P2"),
            "by_type": {
                t: [{"severity": a.severity, "message": a.message, "field": a.field,
                     "expected": a.expected, "actual": a.actual, "suggestion": a.suggestion}
                    for a in items]
                for t, items in by_type.items()
            },
            "top_alert": {
                "type": alerts[0].alert_type,
                "severity": alerts[0].severity,
                "message": alerts[0].message,
                "suggestion": alerts[0].suggestion,
            },
        }
