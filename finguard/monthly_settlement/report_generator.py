"""
报告生成器：使用 LLMClient 生成包含 ML 分析的专业月度财务结算报告。

复用 finguard/router 的 LLMClient（实际位于 core.llm.client）。
"""

from __future__ import annotations

import logging
import os
import sqlite3
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def _get_db_path(db_path: str | None = None) -> str:
    if db_path:
        return db_path
    project_root = Path(__file__).resolve().parent.parent.parent
    return str(project_root / "data" / "monthly_settlement.db")


def _get_llm_client(config: dict[str, Any] | None = None):
    """获取 LLMClient，优先复用项目配置。"""
    try:
        from core.llm.client import LLMClientFactory
        if config is None:
            try:
                from utils.config_loader import load_config
                cfg = load_config()
            except Exception:
                cfg = {}
        else:
            cfg = config
        client = LLMClientFactory.from_project_config(cfg)
        # 如果 api_key 仍然为空，返回 None 使用 mock 报告
        if not client.api_key:
            return None
        return client
    except Exception as exc:
        logger.warning(f"Failed to load LLMClient: {exc}, using mock.")
        return None


def _build_prompt(data: dict) -> str:
    """构建报告生成 Prompt。"""
    month = data["month"]
    total_count = data.get("total_count", 0)
    total_amount = data.get("total_amount", 0.0)
    channel_net = data.get("channel_net_revenue", {})
    product_net = data.get("product_net_revenue", {})
    recon = data.get("reconciliation_results", {})
    rule_anomalies = data.get("rule_anomaly_list", [])
    ml_summary = data.get("ml_anomaly_summary", {})
    ml_top = data.get("ml_top_anomalies", [])
    patterns = data.get("pattern_discovery", {})
    pred_dev = data.get("prediction_deviation", {})

    # 格式化数据
    channel_net_str = "\n".join([f"- {ch}: {v:.2f} 元" for ch, v in channel_net.items()])
    product_net_str = "\n".join([f"- {p}: {v:.2f} 元" for p, v in product_net.items()])

    recon_checks = recon.get("checks", [])
    recon_str = "\n".join([
        f"- {'✅' if c['passed'] else '❌'} {c['name']}: {c['detail']} (严重级别: {c['severity']})"
        for c in recon_checks
    ])

    rule_str = "\n".join([
        f"- [{a['severity']}] {a['type']}: {a['detail']} → 建议: {a['action']}"
        for a in rule_anomalies
    ]) if rule_anomalies else "无规则异常"

    ml_summary_str = (
        f"- 高置信异常：{ml_summary.get('high_confidence', 0)} 笔，"
        f"占比 {ml_summary.get('high_confidence_pct', 0)}%\n"
        f"- 低置信异常：{ml_summary.get('low_confidence', 0)} 笔，"
        f"占比 {ml_summary.get('low_confidence_pct', 0)}%"
    )

    ml_top_str = "\n".join([
        f"- {i+1}. 交易号: {a['transaction_id']}, 渠道: {a['channel']}, "
        f"金额: {a['amount_yuan']:.2f} 元, 异常分数: {a['ml_anomaly_score']}, 标签: {a['ml_anomaly_label']}"
        for i, a in enumerate(ml_top[:10])
    ]) if ml_top else "无高置信异常"

    pattern_str = "\n".join([
        f"- 发现 {patterns.get('new_patterns', 0)} 种新失败模式：\n" +
        "\n".join([f"  * {p['description']}，涉及 {p['transaction_count']} 笔" for p in patterns.get("patterns", [])])
    ]) if patterns.get("new_patterns", 0) > 0 else "未发现新模式"

    pred_str = "\n".join([
        f"- {d['metric']}: 实际 {d['actual']}, 预期区间 {d.get('expected_range', d.get('expected', 'N/A'))}, 状态: {d['status']}"
        for d in pred_dev.get("deviations", [])
    ]) if pred_dev else "无预测数据"

    prompt = f"""你是一位资深财务分析师。请根据以下月结数据生成月度财务结算分析报告。

【预测与偏差】
{pred_str}

【关键指标】
- 本月总交易笔数：{total_count}
- 本月总交易金额：{total_amount:.2f} 元
- 各渠道净收入：
{channel_net_str}
- 各产品净收入：
{product_net_str}

【核对结果】
{recon_str}

【规则异常检测】
{rule_str}

【ML 智能异常检测】
{ml_summary_str}

Top-10 异常交易：
{ml_top_str}

【新模式发现】
{pattern_str}

要求：
1. 先概述本月整体情况，对比预测区间说明是否偏离预期
2. 逐条说明核对结果，通过的简要说明，不通过的详细分析
3. 说明规则异常和 ML 异常，对 ML 高置信异常给出具体交易号和调查建议
4. 如果检测到新模式，说明"本月发现 X 种新的失败模式，建议排查原因"
5. 如果检测到新产品/新币种，提示"本月有新业务上线，请关注"
6. 对 P0 级异常给出具体行动建议
7. 所有数字必须和输入数据完全一致，禁止编造
8. 语言专业、简洁，适合财务总监阅读

请生成 Markdown 格式的报告。"""

    return prompt


def _build_mock_report(data: dict) -> str:
    """当 LLM 不可用时，生成基于模板的 Mock 报告。"""
    month = data["month"]
    total_count = data.get("total_count", 0)
    total_amount = data.get("total_amount", 0.0)
    ml_summary = data.get("ml_anomaly_summary", {})
    patterns = data.get("pattern_discovery", {})
    pred_dev = data.get("prediction_deviation", {})
    recon = data.get("reconciliation_results", {})
    rule_anomalies = data.get("rule_anomaly_list", [])
    ml_top = data.get("ml_top_anomalies", [])

    lines = [
        f"# 月度财务结算分析报告 - {month}",
        "",
        "## 一、预测与偏差",
        "",
    ]

    for d in pred_dev.get("deviations", []):
        expected = d.get("expected_range", d.get("expected", "N/A"))
        lines.append(f"- **{d['metric']}**: 实际 {d['actual']}，预期区间 {expected}，状态：**{d['status']}**")
    lines.append("")

    lines.extend([
        "## 二、关键指标",
        "",
        f"- 本月总交易笔数：**{total_count}**",
        f"- 本月总交易金额：**{total_amount:.2f} 元**",
        "",
        "### 各渠道净收入",
    ])
    for ch, v in data.get("channel_net_revenue", {}).items():
        lines.append(f"- {ch}: {v:.2f} 元")
    lines.append("")
    lines.append("### 各产品净收入")
    for p, v in data.get("product_net_revenue", {}).items():
        lines.append(f"- {p}: {v:.2f} 元")
    lines.append("")

    lines.extend([
        "## 三、核对结果",
        "",
    ])
    for c in recon.get("checks", []):
        status = "✅ 通过" if c["passed"] else "❌ 未通过"
        lines.append(f"- {status} **{c['name']}** ({c['severity']})\n  - {c['detail']}")
    lines.append("")

    lines.extend([
        "## 四、规则异常检测",
        "",
    ])
    if rule_anomalies:
        for a in rule_anomalies:
            lines.append(f"- **[{a['severity']}] {a['type']}**\n  - {a['detail']}\n  - 建议行动：{a['action']}")
    else:
        lines.append("无规则异常。")
    lines.append("")

    lines.extend([
        "## 五、ML 智能异常检测",
        "",
        f"- 高置信异常：**{ml_summary.get('high_confidence', 0)}** 笔（占比 {ml_summary.get('high_confidence_pct', 0)}%）",
        f"- 低置信异常：**{ml_summary.get('low_confidence', 0)}** 笔（占比 {ml_summary.get('low_confidence_pct', 0)}%）",
        "",
        "### Top 异常交易",
    ])
    if ml_top:
        for i, a in enumerate(ml_top[:10]):
            lines.append(
                f"{i+1}. 交易号 `{a['transaction_id']}` | 渠道 {a['channel']} | "
                f"金额 {a['amount_yuan']:.2f} 元 | 异常分数 {a['ml_anomaly_score']} | {a['ml_anomaly_label']}"
            )
    else:
        lines.append("无高置信异常交易。")
    lines.append("")

    lines.extend([
        "## 六、新模式发现",
        "",
    ])
    if patterns.get("new_patterns", 0) > 0:
        lines.append(f"本月发现 **{patterns['new_patterns']}** 种新的失败模式，建议排查原因：")
        for p in patterns.get("patterns", []):
            lines.append(f"- {p['description']}，涉及 {p['transaction_count']} 笔交易")
    else:
        lines.append("未发现新的失败模式。")
    lines.append("")

    lines.extend([
        "## 七、行动建议",
        "",
    ])
    p0_actions = [a for a in rule_anomalies if a.get("severity") == "P0"]
    if p0_actions:
        for a in p0_actions:
            lines.append(f"- **P0** {a['type']}: {a['action']}")
    else:
        lines.append("本月无 P0 级异常，保持监控。")
    lines.append("")

    lines.append("---\n*报告由 FinGuard-AI 自动生成*")
    return "\n".join(lines)


def run(month: str, db_path: str | None = None, config: dict[str, Any] | None = None) -> str:
    """
    生成指定月份的月结报告。

    Args:
        month: 月份，格式 "YYYY-MM"
        db_path: 数据库路径
        config: 项目配置字典

    Returns:
        报告文件路径
    """
    db_path = _get_db_path(db_path)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    try:
        cursor = conn.cursor()

        # 收集关键指标
        cursor.execute("""
            SELECT COUNT(*) as cnt, SUM(amount) as amt FROM monthly_result
            WHERE match_status = 'matched' AND transaction_date LIKE ?
        """, (f"{month}%",))
        r = cursor.fetchone()
        total_count = r["cnt"]
        total_amount = (r["amt"] or 0) / 100.0

        # 各渠道净收入
        cursor.execute("""
            SELECT channel, SUM(net_revenue) as rev FROM monthly_result
            WHERE match_status = 'matched' AND transaction_date LIKE ?
            GROUP BY channel
        """, (f"{month}%",))
        channel_net = {r["channel"]: (r["rev"] or 0) / 100.0 for r in cursor.fetchall()}

        # 各产品净收入
        cursor.execute("""
            SELECT product_id, SUM(net_revenue) as rev FROM monthly_result
            WHERE match_status = 'matched' AND transaction_date LIKE ?
            GROUP BY product_id
        """, (f"{month}%",))
        product_net = {r["product_id"]: (r["rev"] or 0) / 100.0 for r in cursor.fetchall()}

        # ML 异常汇总
        cursor.execute("""
            SELECT COUNT(*) as cnt FROM monthly_result
            WHERE match_status = 'matched' AND transaction_date LIKE ? AND ml_is_anomaly = -1
        """, (f"{month}%",))
        ml_total = cursor.fetchone()["cnt"]
        cursor.execute("""
            SELECT COUNT(*) as cnt FROM monthly_result
            WHERE match_status = 'matched' AND transaction_date LIKE ? AND ml_anomaly_label = '高置信异常'
        """, (f"{month}%",))
        ml_high = cursor.fetchone()["cnt"]
        cursor.execute("""
            SELECT COUNT(*) as cnt FROM monthly_result
            WHERE match_status = 'matched' AND transaction_date LIKE ? AND ml_anomaly_label = '低置信异常'
        """, (f"{month}%",))
        ml_low = cursor.fetchone()["cnt"]
        ml_summary = {
            "high_confidence": ml_high,
            "low_confidence": ml_low,
            "high_confidence_pct": round(ml_high / total_count * 100, 2) if total_count > 0 else 0.0,
            "low_confidence_pct": round(ml_low / total_count * 100, 2) if total_count > 0 else 0.0,
        }

        # Top 异常
        from finguard.monthly_settlement import ml_detector
        ml_top = ml_detector.get_top_anomalies(month, db_path, top_n=10)

        # 组装数据
        report_data = {
            "month": month,
            "total_count": total_count,
            "total_amount": total_amount,
            "channel_net_revenue": channel_net,
            "product_net_revenue": product_net,
            "ml_anomaly_summary": ml_summary,
            "ml_top_anomalies": ml_top,
        }

        return report_data
    finally:
        conn.close()


def generate_report_file(
    month: str,
    report_data: dict,
    db_path: str | None = None,
    config: dict[str, Any] | None = None,
) -> str:
    """生成报告文件并返回路径。"""
    # 补充核对、异常、预测等数据
    from finguard.monthly_settlement import reconciler, anomaly_detector, predictor

    prev_month = f"{month[:4]}-{int(month[5:7]) - 1:02d}" if int(month[5:7]) > 1 else None
    if prev_month == "2024-00":
        prev_month = None

    recon_result = reconciler.run(month, db_path, prev_month)
    anomaly_result = anomaly_detector.run(month, db_path, prev_month)
    pred_result = predictor.predict(month, db_path)
    pred_compare = predictor.compare(month, pred_result, db_path)

    pattern_result = anomaly_result.get("pattern_result", {})

    report_data.update({
        "reconciliation_results": recon_result,
        "rule_anomaly_list": anomaly_result.get("anomalies", []),
        "pattern_discovery": pattern_result,
        "prediction_deviation": pred_compare,
    })

    # 尝试 LLM 生成
    client = _get_llm_client(config)
    if client:
        prompt = _build_prompt(report_data)
        try:
            content = client.chat(prompt)
        except Exception as exc:
            logger.warning(f"LLM chat failed: {exc}, fallback to mock.")
            content = _build_mock_report(report_data)
    else:
        content = _build_mock_report(report_data)

    # 保存报告
    project_root = Path(__file__).resolve().parent.parent.parent
    output_path = project_root / f"monthly_report_{month}.md"
    output_path.write_text(content, encoding="utf-8")
    logger.info(f"Report saved to {output_path}")

    return str(output_path)
