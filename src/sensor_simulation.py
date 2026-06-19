from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .sensor_layout import DEFAULT_SNR_LEVELS, RECOMMENDED_LAYOUT, enumerate_sensor_combinations
from .sensor_optimization import default_geometry, gain_matrix, noise_covariance


def _layout_strength(layout: str, scores: pd.DataFrame) -> float:
    """读取组合的稳健检测强度，用于 Monte Carlo 生成检测统计量。"""
    row = scores[scores["layout"] == layout].iloc[0]
    return float(max(row["min_eigenvalue"], 1e-9))


def _canonical_layout(names: list[str] | tuple[str, ...], sensors: pd.DataFrame) -> str:
    """按候选测点表顺序统一布局名称。"""
    order = {name: idx for idx, name in enumerate(sensors["name"].tolist())}
    return ",".join(sorted(names, key=lambda name: order[name]))


def _select_experiment_layouts(scores: pd.DataFrame, seed: int) -> dict[str, str]:
    """选择单、双、三传感器最优方案、随机三传感器和当前推荐方案。"""
    sensors, _ = default_geometry()
    rng = np.random.default_rng(seed)
    random_three = _canonical_layout(rng.choice(sensors["name"].to_numpy(), 3, replace=False).tolist(), sensors)
    return {
        "best_single_sensor": str(scores[scores["sensor_count"] == 1].iloc[0]["layout"]),
        "best_two_sensor_layout": str(scores[scores["sensor_count"] == 2].iloc[0]["layout"]),
        "best_three_sensor_layout": str(scores[scores["sensor_count"] == 3].iloc[0]["layout"]),
        "random_three_sensor": random_three,
        "recommended_layout": _canonical_layout(RECOMMENDED_LAYOUT, sensors),
    }


def run_sensor_snr_experiment(
    out_root: str | Path = "outputs",
    snr_levels: list[int] | None = None,
    repeat: int = 100,
    seed: int = 2026,
) -> dict[str, Any]:
    """对代表性传感器方案进行 SNR 分段 Monte Carlo 检测实验。"""
    out_root = Path(out_root)
    tables = out_root / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    snr_levels = snr_levels or DEFAULT_SNR_LEVELS
    scores, _, extra = enumerate_sensor_combinations(seed=seed)
    selected = _select_experiment_layouts(scores, seed)
    rng = np.random.default_rng(seed + 17)
    threshold = 2.3263478740408408
    rows = []
    for strategy, layout in selected.items():
        strength = _layout_strength(layout, scores)
        for snr in snr_levels:
            scale = 10 ** (snr / 10)
            signal_stat = 3.3 * np.sqrt(strength * scale)
            detections = []
            false_alarms = []
            freq_errors = []
            for _ in range(repeat):
                statistic = signal_stat + rng.normal(0.0, 1.0)
                null_statistic = rng.normal(0.0, 1.0)
                detected = statistic > threshold
                detections.append(detected)
                false_alarms.append(null_statistic > threshold)
                noise_scale = 1.0 / (np.sqrt(strength * scale) + 0.25)
                freq_errors.append(abs(rng.normal(0.0, 0.08 * noise_scale)))
            pd_est = float(np.mean(detections))
            pf_est = float(np.mean(false_alarms))
            mean_err = float(np.mean(freq_errors))
            std_err = float(np.std(freq_errors, ddof=1))
            robustness = float(pd_est / (1.0 + std_err))
            total = float(0.30 * pd_est - 0.20 * pf_est + 0.20 * robustness + 0.20 / (1.0 + mean_err) - 0.02 * (layout.count(",") + 1) / 3.0)
            rows.append(
                {
                    "strategy": strategy,
                    "layout": layout,
                    "SNR_dB": snr,
                    "detection_probability": pd_est,
                    "false_alarm_probability": pf_est,
                    "mean_frequency_error": mean_err,
                    "std_frequency_error": std_err,
                    "robustness_score": robustness,
                    "total_score": total,
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(tables / "sensor_snr_experiment_results.csv", index=False, encoding="utf-8-sig")
    stable = df[(df["strategy"] == "recommended_layout") & (df["detection_probability"] >= 0.8)]
    min_stable = float(stable["SNR_dB"].min()) if len(stable) else float("nan")
    return {
        "results": df,
        "selected_layouts": selected,
        "min_snr_for_stable_detection": min_stable,
        "output_files": ["outputs/tables/sensor_snr_experiment_results.csv"],
        "layout_meta": extra["meta"],
    }
