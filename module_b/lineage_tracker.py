"""
Module B 血缘追踪器。

职责：独立于校验逻辑，在数据加工的每个阶段后记录字段血缘和聚合血缘。
不再与 StepwiseValidator 耦合——数据生成/清洗/标准化/聚合完成后，
由调用方显式调用 tracker.record_* 方法维护血缘。
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from module_b.lineage import AggregationLineage, FieldLineage


class LineageTracker:
    """独立血缘追踪器。"""

    def __init__(self) -> None:
        self.field_lineage: list[FieldLineage] = []
        self.agg_lineage: list[AggregationLineage] = []

    # ------------------------------------------------------------------
    # 字段血缘（声明式记录）
    # ------------------------------------------------------------------

    def record_field(
        self,
        *,
        target_table: str,
        target_field: str,
        source_table: str,
        source_field: str,
        transformation: str,
        filter_condition: str | None = None,
        group_by: list[str] | None = None,
    ) -> None:
        """记录单条字段血缘。"""
        self.field_lineage.append(
            FieldLineage(
                target_table=target_table,
                target_field=target_field,
                source_table=source_table,
                source_field=source_field,
                transformation=transformation,
                filter_condition=filter_condition,
                group_by=group_by,
            )
        )

    def record_clean(self) -> None:
        """记录清洗阶段的完整字段血缘。"""
        records = [
            ("order_id", "FILTER", "order_id is not null and order_id != ''"),
            ("amount", "FILTER", "amount > 0"),
            ("status", "MAP", "UNKNOWN → FAILED"),
            ("currency", "PASSTHROUGH", None),
            ("channel", "PASSTHROUGH", None),
            ("pay_time", "FILTER", "pay_time.dt.date <= TODAY"),
        ]
        for field, trans, cond in records:
            self.record_field(
                target_table="cleaned_orders",
                target_field=field,
                source_table="raw_orders",
                source_field=field,
                transformation=trans,
                filter_condition=cond,
            )

    def record_standardize(self) -> None:
        """记录标准化阶段的完整字段血缘。"""
        records = [
            ("order_id", "PASSTHROUGH", None),
            ("amount", "PASSTHROUGH", None),
            ("status", "MAP", "enum constraint: SUCCESS/FAILED/REFUND/PENDING"),
            ("currency", "MAP", "enum constraint: CNY/USD"),
            ("channel", "PASSTHROUGH", None),
            ("pay_time", "PASSTHROUGH", None),
        ]
        for field, trans, cond in records:
            self.record_field(
                target_table="standardized_orders",
                target_field=field,
                source_table="cleaned_orders",
                source_field=field,
                transformation=trans,
                filter_condition=cond,
            )

    def record_aggregate(self, summary_df: pd.DataFrame) -> None:
        """记录汇总阶段的字段血缘（元数据层面）。"""
        self.record_field(
            target_table="daily_summary",
            target_field="total_amount",
            source_table="cleaned_orders",
            source_field="amount",
            transformation="SUM",
            group_by=["date", "status"],
        )
        self.record_field(
            target_table="daily_summary",
            target_field="order_count",
            source_table="cleaned_orders",
            source_field="order_id",
            transformation="COUNT",
            group_by=["date", "status"],
        )
        self.record_field(
            target_table="daily_summary",
            target_field="date",
            source_table="cleaned_orders",
            source_field="pay_time",
            transformation="GROUPBY",
            group_by=["date"],
        )
        self.record_field(
            target_table="daily_summary",
            target_field="status",
            source_table="cleaned_orders",
            source_field="status",
            transformation="GROUPBY",
            group_by=["status"],
        )

    # ------------------------------------------------------------------
    # 聚合血缘（数据层面：行级追溯）
    # ------------------------------------------------------------------

    def record_aggregation_lineage(
        self,
        standardized_df: pd.DataFrame,
        summary_df: pd.DataFrame,
    ) -> None:
        """遍历 summary 每一行，记录其来自哪些原始行索引。"""
        working = standardized_df.copy()
        working["date"] = pd.to_datetime(working["pay_time"]).dt.date

        for _, row in summary_df.iterrows():
            target_date = pd.to_datetime(row["date"]).date()
            target_status = row["status"]

            mask = (working["date"] == target_date) & (working["status"] == target_status)
            source_indices = working[mask].index.tolist()

            self.agg_lineage.append(
                AggregationLineage(
                    result_key=f"{target_date},{target_status}",
                    source_table="cleaned_orders",
                    source_filter=f"date={target_date} AND status={target_status}",
                    source_row_indices=source_indices,
                    aggregation_rule="SUM(amount), COUNT(order_id)",
                    aggregated_amount=float(row["total_amount"]),
                    aggregated_count=int(row["order_count"]),
                )
            )

    # ------------------------------------------------------------------
    # 查询接口
    # ------------------------------------------------------------------

    def get_field_lineage_for(self, target_table: str, target_field: str) -> list[FieldLineage]:
        """查询指定目标字段的血缘链路。"""
        return [
            fl for fl in self.field_lineage
            if fl.target_table == target_table and fl.target_field == target_field
        ]

    def get_agg_lineage_for(self, result_key: str) -> AggregationLineage | None:
        """查询指定汇总格子的聚合血缘。"""
        for al in self.agg_lineage:
            if al.result_key == result_key:
                return al
        return None

    def to_dict(self) -> dict[str, Any]:
        """序列化为字典（便于 JSON/SQLite 持久化）。"""
        return {
            "field_lineage": [
                {
                    "target_table": fl.target_table,
                    "target_field": fl.target_field,
                    "source_table": fl.source_table,
                    "source_field": fl.source_field,
                    "transformation": fl.transformation,
                    "filter_condition": fl.filter_condition,
                    "group_by": fl.group_by,
                }
                for fl in self.field_lineage
            ],
            "agg_lineage": [
                {
                    "result_key": al.result_key,
                    "source_table": al.source_table,
                    "source_filter": al.source_filter,
                    "aggregation_rule": al.aggregation_rule,
                    "source_row_indices": al.source_row_indices,
                    "aggregated_amount": al.aggregated_amount,
                    "aggregated_count": al.aggregated_count,
                }
                for al in self.agg_lineage
            ],
        }
