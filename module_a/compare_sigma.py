"""
Module A 固定 3σ vs VR 自适应检测器对比实验。

对比维度：
1. 在真实模拟数据上，不同 (long_window, min_abs_pct) 参数组合的检出/误报表现
2. 在合成数据上，演示 VR（波动率比率）动态乘数如何在波动放大时更敏感、
   波动收窄时更保守，从而降低误报率。

输出：
- 终端表格
- data/module_a/sigma_comparison_report.md
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from module_a.anomaly_detector import AdaptiveSigmaDetector, FixedSigmaDetector
from module_a.storage import RateStorage
from utils.config_loader import load_config


logger = logging.getLogger(__name__)


def to_date(ts: Any) -> str:
    """统一转换为 YYYY-MM-DD。"""
    return pd.to_datetime(ts).strftime("%Y-%m-%d")


def load_ground_truth(config: dict[str, Any]) -> set[tuple[str, str]]:
    """读取 injected_anomalies.json 作为真值。"""
    path = Path(config["module_a"]["data_dir"]) / "injected_anomalies.json"
    if not path.exists():
        return set()
    with path.open("r", encoding="utf-8") as f:
        records = json.load(f)
    return {(r["pair"], to_date(r["timestamp"])) for r in records}


def evaluate_on_real_data(
    config: dict[str, Any],
    pairs: list[str],
    min_abs_pct: float,
    long_window: int,
) -> dict[str, Any]:
    """在真实模拟数据上对比 Fixed 3σ 与 VR Adaptive。"""
    storage = RateStorage(config["module_a"]["sqlite_db"])
    injected_dates = load_ground_truth(config)

    adaptive_cfg = config["module_a"]["adaptive_sigma"]
    short_window = int(adaptive_cfg["short_window"])
    vr_high = float(adaptive_cfg["vr_high"])
    vr_low = float(adaptive_cfg["vr_low"])
    mult_high = float(adaptive_cfg["mult_high"])
    mult_low = float(adaptive_cfg["mult_low"])
    mult_normal = float(adaptive_cfg["mult_normal"])
    fixed_mult = float(adaptive_cfg.get("fixed_sigma_multiplier", 3.0))

    results: dict[str, Any] = {}
    for name, detector in [
        (
            "Fixed 3σ",
            FixedSigmaDetector(
                short_window=short_window,
                long_window=long_window,
                sigma_multiplier=fixed_mult,
                min_abs_pct=min_abs_pct,
            ),
        ),
        (
            "VR Adaptive",
            AdaptiveSigmaDetector(
                short_window=short_window,
                long_window=long_window,
                vr_high=vr_high,
                vr_low=vr_low,
                mult_high=mult_high,
                mult_low=mult_low,
                mult_normal=mult_normal,
                min_abs_pct=min_abs_pct,
            ),
        ),
    ]:
        detected_dates: set[tuple[str, str]] = set()
        details: list[dict[str, Any]] = []
        for pair in pairs:
            df = storage.get_history(pair, days=365)
            for a in detector.detect(pair, df):
                key = (pair, to_date(a["timestamp"]))
                if key in detected_dates:
                    continue
                detected_dates.add(key)
                details.append(
                    {
                        "pair": pair,
                        "date": key[1],
                        "rate": a["current_rate"],
                        "vr": a.get("volatility_ratio"),
                        "multiplier": a.get("adaptive_multiplier") or a.get("fixed_multiplier"),
                        "type": a["anomaly_type"],
                    }
                )

        hits = len(detected_dates & injected_dates)
        fp = len(detected_dates - injected_dates)
        total = len(detected_dates)
        results[name] = {
            "total": total,
            "hits": hits,
            "fp": fp,
            "recall": hits / len(injected_dates) if injected_dates else 0.0,
            "fp_rate": fp / total if total else 0.0,
            "details": details,
        }
    return results


def synthetic_volatility_regime_demo() -> dict[str, Any]:
    """
    合成实验：构造三段波动率机制不同的汇率序列：
    - 历史期（0-14天）：正常波动
    - 低波动期（15-29天）：σ 显著收窄
    - 高波动期（30-44天）：σ 显著放大

    在低波动期埋入一个中等偏离点（模拟“伪异常”/噪声），
    在高波动期埋入一个真实大幅偏离点。
    演示 VR 自适应能在低波动期用高乘数避免误报，
    在高波动期用低乘数避免漏报。
    """
    rng = np.random.default_rng(42)

    # 三段不同波动率机制
    hist_rates = 0.14 + rng.normal(0, 0.002, size=15)
    low_vol_rates = 0.14 + rng.normal(0, 0.0003, size=15)
    high_vol_rates = 0.138 + rng.normal(0, 0.005, size=15)
    tail_rates = 0.14 + rng.normal(0, 0.002, size=15)

    rates = np.concatenate([hist_rates, low_vol_rates, high_vol_rates, tail_rates])
    base_date = datetime(2024, 1, 1, tzinfo=timezone.utc)
    timestamps = [base_date + timedelta(days=i) for i in range(len(rates))]

    # 低波动期伪异常：偏离不够大，VR 自适应应过滤
    low_vol_spike_idx = 20
    rates[low_vol_spike_idx] += 0.0030
    # 高波动期真实异常：VR 自适应应更敏感地检出
    high_vol_spike_idx = 40
    rates[high_vol_spike_idx] += 0.015

    history = pd.DataFrame({"timestamp": timestamps, "rate": rates})

    fixed = FixedSigmaDetector(
        short_window=5, long_window=15, sigma_multiplier=3.0, min_abs_pct=0.0
    )
    adaptive = AdaptiveSigmaDetector(
        short_window=5,
        long_window=15,
        vr_high=1.5,
        vr_low=0.5,
        mult_high=2.0,
        mult_low=4.0,
        mult_normal=3.0,
        min_abs_pct=0.0,
    )

    fixed_anomalies = fixed.detect("SYNTHETIC", history)
    adaptive_anomalies = adaptive.detect("SYNTHETIC", history)

    return {
        "fixed_count": len(fixed_anomalies),
        "adaptive_count": len(adaptive_anomalies),
        "fixed_anomalies": fixed_anomalies,
        "adaptive_anomalies": adaptive_anomalies,
        "injected_indices": {
            "low_vol_spike": low_vol_spike_idx,
            "high_vol_spike": high_vol_spike_idx,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare Fixed 3σ vs VR Adaptive anomaly detectors"
    )
    parser.add_argument(
        "--config", type=str, default=None, help="Path to config.yaml"
    )
    parser.add_argument(
        "--long-window", type=int, default=None, help="Override long_window for real-data test"
    )
    parser.add_argument(
        "--min-abs", type=float, default=None, help="Override min_abs_pct for real-data test"
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Enable debug logging"
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        stream=sys.stdout,
    )

    config = load_config(args.config)
    pairs = ["CNY/USD", "CNY/EUR", "CNY/JPY", "CNY/HKD", "CNY/GBP"]

    adaptive_cfg = config["module_a"]["adaptive_sigma"]
    long_window = args.long_window if args.long_window is not None else int(adaptive_cfg["long_window"])
    min_abs_pct = args.min_abs if args.min_abs is not None else float(adaptive_cfg["min_abs_pct"])

    logger.info(f"=== Real-data comparison (long_window={long_window}, min_abs_pct={min_abs_pct}) ===")
    real_results = evaluate_on_real_data(config, pairs, min_abs_pct, long_window)

    for name, res in real_results.items():
        logger.info(
            f"{name:15s}: total={res['total']:3d}  hits={res['hits']:3d}  "
            f"recall={res['recall']:6.1%}  fp={res['fp']:3d}  fp_rate={res['fp_rate']:6.1%}"
        )

    logger.info("=== Synthetic volatility-regime demo ===")
    synth = synthetic_volatility_regime_demo()
    logger.info(
        f"Fixed 3σ detected: {synth['fixed_count']} anomalies | "
        f"VR Adaptive detected: {synth['adaptive_count']} anomalies"
    )
    for name, key in [("Fixed 3σ", "fixed_anomalies"), ("VR Adaptive", "adaptive_anomalies")]:
        for a in synth[key]:
            mult = a.get("adaptive_multiplier") or a.get("fixed_multiplier")
            vr = a.get("volatility_ratio")
            vr_txt = f"VR={vr:.2f}, " if vr is not None else ""
            logger.info(
                f"  {name} @ {a['timestamp']:%Y-%m-%d}: "
                f"{vr_txt}multiplier={mult:.1f}, rate={a['current_rate']:.5f}"
            )

    # Write markdown report
    report_path = Path(config["module_a"]["data_dir"]) / "sigma_comparison_report.md"
    lines = [
        "# 固定 3σ vs VR 自适应检测器对比报告",
        f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 真实模拟数据对比",
        f"参数: long_window={long_window}, min_abs_pct={min_abs_pct}",
        "",
        "| 检测器 | 检出总数 | 命中 | 召回率 | 误报 | 误报率 |",
        "|--------|----------|------|--------|------|--------|",
    ]
    for name, res in real_results.items():
        lines.append(
            f"| {name} | {res['total']} | {res['hits']} | {res['recall']:.1%} | "
            f"{res['fp']} | {res['fp_rate']:.1%} |"
        )

    injected = synth["injected_indices"]
    lines.extend([
        "",
        "## 合成波动率机制演示",
        "构造三段波动率机制不同的汇率序列：历史期（σ 正常）→ 低波动期（σ 收窄）→ 高波动期（σ 放大）。",
        f"- 低波动期注入点（索引 {injected['low_vol_spike']}）：模拟小幅噪声/伪异常",
        f"- 高波动期注入点（索引 {injected['high_vol_spike']}）：模拟真实大幅异常",
        f"- 固定 3σ 检出: {synth['fixed_count']} 个",
        f"- VR 自适应检出: {synth['adaptive_count']} 个",
        "",
        "VR 自适应逻辑：",
        "- 低波动期 VR < 0.5 → 乘数升至 4.0，阈值变宽，过滤随机噪声",
        "- 高波动期 VR > 1.5 → 乘数降至 2.0，阈值收窄，避免漏报真实异常",
        "",
        "## 结论",
        "- 在数据量充足（long_window 远小于总天数）时，VR 自适应能降低低波动期的误报；",
        "- 当前 30 天模拟数据下 long_window=30 导致有效检测点过少，建议生成 60 天以上历史数据做完整对比。",
    ])

    report_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"Report written to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
