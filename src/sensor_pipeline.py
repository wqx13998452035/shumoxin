from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .sensor_layout import RECOMMENDED_LAYOUT, save_sensor_layout_outputs
from .sensor_simulation import run_sensor_snr_experiment
from .visualization_sensor import plot_sensor_snr_curves


def run_sensor_layout_optimization(out_root: str | Path = "outputs", seed: int = 2026) -> dict[str, Any]:
    """把问题 4 的传感器打分、仿真和画图一次跑完。"""
    layout_outputs = save_sensor_layout_outputs(out_root=out_root, seed=seed)
    simulation_outputs = run_sensor_snr_experiment(out_root=out_root, seed=seed)
    curve_files = plot_sensor_snr_curves(simulation_outputs["results"], out_root=out_root)
    meta = layout_outputs["meta"]
    selected = simulation_outputs["selected_layouts"]
    recommended = list(RECOMMENDED_LAYOUT)
    best_layout = meta["best_layout"]
    rank = meta["recommended_layout_rank"]
    scores = layout_outputs["scores"]
    recommended_name = ",".join(RECOMMENDED_LAYOUT)
    if best_layout == recommended_name:
        reason = "当前推荐组合在多目标综合评分中排名第一，兼顾检测概率、信息量、鲁棒性和冗余控制。"
    else:
        best_score = float(scores[scores["layout"] == best_layout]["total_score"].iloc[0])
        rec_score = float(scores[scores["layout"] == recommended_name]["total_score"].iloc[0])
        reason = f"新的最优组合为 {best_layout}，原推荐组合排名第 {rank}，分差为 {best_score - rec_score:.6g}，主要来自综合信息量、鲁棒性或冗余项差异。"
    output_files = list(dict.fromkeys(layout_outputs["output_files"] + simulation_outputs["output_files"] + curve_files))
    stable = simulation_outputs["min_snr_for_stable_detection"]
    stable_text = "未达到 Pd>=0.8 的稳定检测阈值" if not np.isfinite(stable) else f"推荐布局在 SNR={stable:g} dB 及以上达到 Pd>=0.8"
    return {
        "objective_function": meta["objective_function"],
        "constraints": meta["constraints"],
        "weights": meta["weights"],
        "best_single_sensor": selected["best_single_sensor"],
        "best_two_sensor_layout": selected["best_two_sensor_layout"],
        "best_three_sensor_layout": selected["best_three_sensor_layout"],
        "recommended_layout": recommended,
        "recommended_layout_rank": rank,
        "new_best_layout": best_layout,
        "is_recommended_best": bool(meta["is_recommended_best"]),
        "snr_levels": [-20, -15, -12, -10, -8, -5, 0],
        "min_snr_for_stable_detection": stable,
        "robustness_summary": stable_text,
        "difference_reason": reason,
        "output_files": output_files,
    }
