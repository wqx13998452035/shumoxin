from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from .sensor_optimization import default_geometry, gain_matrix, noise_covariance


@dataclass(frozen=True)
class ObjectiveWeights:
    """问题(4)多目标优化权重。"""

    alpha: float = 0.30
    beta: float = 0.20
    gamma: float = 0.20
    eta: float = 0.20
    lam: float = 0.08
    mu: float = 0.02


RECOMMENDED_LAYOUT = ("S1_input_bearing", "S3_gearbox_side", "S4_output_bearing")
DEFAULT_SNR_LEVELS = [-20, -15, -12, -10, -8, -5, 0]


def _norm01(values: pd.Series) -> pd.Series:
    """把指标缩放到 0 到 1，避免量纲影响综合评分。"""
    lo = float(values.min())
    hi = float(values.max())
    if abs(hi - lo) < 1e-30:
        return pd.Series(np.ones(len(values)), index=values.index)
    return (values - lo) / (hi - lo)


def sensor_indices(layout: tuple[str, ...], sensors: pd.DataFrame) -> tuple[int, ...]:
    """把传感器名称组合转换为行索引组合。"""
    return tuple(int(sensors.index[sensors["name"] == name][0]) for name in layout)


def layout_name(indices: tuple[int, ...], sensors: pd.DataFrame) -> str:
    """把行索引组合转换为逗号分隔的布局名称。"""
    return ",".join(sensors.iloc[list(indices)]["name"])


def build_sensor_sensitivity_table(seed: int = 2026, decay: float = 0.72) -> pd.DataFrame:
    """构造测点对不同故障频率的敏感度表。

    敏感度采用 A_i(f)=A_0(f)*exp(-k*d_i)+epsilon_i。没有真实几何距离时，
    使用已有测点坐标，并根据 input_bearing、gearbox_side、output_bearing
    等名称加入工程先验修正。
    """
    sensors, faults = default_geometry()
    rng = np.random.default_rng(seed)
    fault_frequency = {
        "F1_input_gear": 4.0,
        "F2_middle_gear": 8.0,
        "F2_middle_gear_sideband": 13.0,
        "F3_output_gear": 14.0,
    }
    fault_rows = {
        "F1_input_gear": faults[faults["name"] == "F1_input_gear"].iloc[0],
        "F2_middle_gear": faults[faults["name"] == "F2_middle_gear"].iloc[0],
        "F2_middle_gear_sideband": faults[faults["name"] == "F2_middle_gear"].iloc[0],
        "F3_output_gear": faults[faults["name"] == "F3_output_gear"].iloc[0],
    }
    base_amp = {4.0: 1.0, 8.0: 0.85, 13.0: 0.65, 14.0: 0.95}
    rows = []
    for _, sensor in sensors.iterrows():
        sensor_name = str(sensor["name"])
        for fault_name, freq in fault_frequency.items():
            fault = fault_rows[fault_name]
            d = float(np.linalg.norm(sensor[["x", "y", "z"]].to_numpy(float) - fault[["x", "y", "z"]].to_numpy(float)))
            prior = 1.0
            if "input_bearing" in sensor_name and "input" in fault_name:
                prior *= 1.35
            if "gearbox_side" in sensor_name and ("middle" in fault_name or "sideband" in fault_name):
                prior *= 1.35
            if "gearbox_top" in sensor_name and ("middle" in fault_name or "sideband" in fault_name):
                prior *= 1.18
            if "output_bearing" in sensor_name and "output" in fault_name:
                prior *= 1.35
            if "base" in sensor_name:
                prior *= 0.82
            eps = float(rng.normal(0.0, 0.01))
            sensitivity = max(0.0, base_amp[freq] * np.exp(-decay * d) * prior + eps)
            rows.append(
                {
                    "sensor": sensor_name,
                    "fault_source": fault_name,
                    "frequency_hz": freq,
                    "equivalent_distance": d,
                    "sensitivity": sensitivity,
                }
            )
    return pd.DataFrame(rows)


def _layout_metric(indices: tuple[int, ...], sensors: pd.DataFrame, faults: pd.DataFrame, sensitivity: pd.DataFrame, snr_db: float = -10.0) -> dict[str, Any]:
    """计算一个传感器组合的基础检测、信息量、冗余和成本指标。"""
    gains = gain_matrix(sensors, faults)
    cov = noise_covariance(sensors)
    amps = faults["amplitude"].to_numpy(float)
    gs = gains[list(indices), :]
    cs = cov[np.ix_(indices, indices)]
    inv = np.linalg.pinv(cs)
    fisher = gs.T @ inv @ gs
    eigvals = np.linalg.eigvalsh(fisher + np.eye(fisher.shape[0]) * 1e-9)
    logdet = float(np.linalg.slogdet(fisher + np.eye(fisher.shape[0]) * 1e-9)[1])
    min_eigenvalue = float(np.min(eigvals))
    lambdas = np.array([amps[m] ** 2 * gs[:, m].T @ inv @ gs[:, m] for m in range(gs.shape[1])])
    scaled_lambda = float(np.min(lambdas) * 10 ** (snr_db / 10))
    threshold = norm.isf(0.01)
    pd_est = float(norm.sf(threshold - np.sqrt(max(scaled_lambda, 0.0))))
    redundancy = 0.0
    if len(indices) > 1:
        corr = cs / (np.sqrt(np.outer(np.diag(cs), np.diag(cs))) + 1e-30)
        redundancy = float((np.sum(np.abs(corr)) - len(indices)) / (len(indices) * (len(indices) - 1)))
    pf_est = float(min(0.20, 0.01 + 0.025 * redundancy + 0.006 * max(0, 3 - len(indices))))
    layout_sensors = sensors.iloc[list(indices)]["name"].tolist()
    sens = sensitivity[sensitivity["sensor"].isin(layout_sensors)].groupby("frequency_hz")["sensitivity"].max()
    sensitivity_score = float(sens.mean())
    robust_levels = np.array(DEFAULT_SNR_LEVELS, dtype=float)
    robust_pd = norm.sf(threshold - np.sqrt(np.maximum(np.min(lambdas) * 10 ** (robust_levels / 10), 0.0)))
    robustness = float(np.mean(robust_pd) * (1.0 - np.std(robust_pd)))
    cost = float(len(indices) / 3.0)
    return {
        "layout": layout_name(indices, sensors),
        "sensor_count": len(indices),
        "logdetF": logdet,
        "min_eigenvalue": min_eigenvalue,
        "redundancy": redundancy,
        "Pd": pd_est,
        "Pf": pf_est,
        "robustness_score": robustness,
        "sensitivity_score": sensitivity_score,
        "cost": cost,
    }


def enumerate_sensor_combinations(weights: ObjectiveWeights | None = None, seed: int = 2026) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """枚举所有单、双、三传感器组合并计算多目标综合评分。"""
    weights = weights or ObjectiveWeights()
    sensors, faults = default_geometry()
    sensitivity = build_sensor_sensitivity_table(seed=seed)
    rows = []
    for k in [1, 2, 3]:
        for indices in itertools.combinations(range(len(sensors)), k):
            rows.append(_layout_metric(indices, sensors, faults, sensitivity))
    df = pd.DataFrame(rows)
    df["Info"] = 0.55 * _norm01(df["logdetF"]) + 0.45 * _norm01(df["min_eigenvalue"])
    df["Pd_norm"] = _norm01(df["Pd"])
    df["Pf_norm"] = _norm01(df["Pf"])
    df["Robust_norm"] = _norm01(df["robustness_score"])
    df["Redundancy_norm"] = _norm01(df["redundancy"])
    df["Cost_norm"] = _norm01(df["cost"])
    df["Sensitivity_norm"] = _norm01(df["sensitivity_score"])
    df["total_score"] = (
        weights.alpha * df["Pd_norm"]
        - weights.beta * df["Pf_norm"]
        + weights.gamma * df["Info"]
        + weights.eta * df["Robust_norm"]
        - weights.lam * df["Redundancy_norm"]
        - weights.mu * df["Cost_norm"]
        + 0.12 * df["Sensitivity_norm"]
    )
    df = df.sort_values("total_score", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    top10 = df.head(10).copy()
    recommended_name = ",".join(RECOMMENDED_LAYOUT)
    recommended_rows = df[df["layout"] == recommended_name]
    recommended_rank = int(recommended_rows["rank"].iloc[0]) if len(recommended_rows) else None
    best = df.iloc[0].to_dict()
    best_by_count = {
        str(k): df[df["sensor_count"] == k].iloc[0]["layout"]
        for k in [1, 2, 3]
    }
    meta = {
        "objective_function": "J(S)=alpha*Pd(S)-beta*Pf(S)+gamma*Info(S)+eta*Robust(S)-lambda*Redundancy(S)-mu*Cost(S)",
        "constraints": "|S| <= 3; sensors must be selected from existing candidate measurement points; single/two/three-sensor layouts are compared.",
        "weights": weights.__dict__,
        "recommended_layout": list(RECOMMENDED_LAYOUT),
        "recommended_layout_rank": recommended_rank,
        "best_layout": best["layout"],
        "best_by_count": best_by_count,
        "is_recommended_best": best["layout"] == recommended_name,
    }
    return df, top10, {"meta": meta, "sensitivity": sensitivity}


def save_sensor_layout_outputs(out_root: str | Path = "outputs", seed: int = 2026) -> dict[str, Any]:
    """保存组合评分表、Top10 表和敏感度表。"""
    out_root = Path(out_root)
    tables = out_root / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    scores, top10, extra = enumerate_sensor_combinations(seed=seed)
    extra["sensitivity"].to_csv(tables / "sensor_sensitivity_table.csv", index=False, encoding="utf-8-sig")
    scores.to_csv(tables / "sensor_combination_scores.csv", index=False, encoding="utf-8-sig")
    top10.to_csv(tables / "sensor_top10_layouts.csv", index=False, encoding="utf-8-sig")
    return {
        "scores": scores,
        "top10": top10,
        "sensitivity": extra["sensitivity"],
        "meta": extra["meta"],
        "output_files": [
            "outputs/tables/sensor_sensitivity_table.csv",
            "outputs/tables/sensor_combination_scores.csv",
            "outputs/tables/sensor_top10_layouts.csv",
        ],
    }
