from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.stats import norm


def default_geometry() -> tuple[pd.DataFrame, pd.DataFrame]:
    sensors = pd.DataFrame([
        ("S1_input_bearing", 0.0, 0.0, 0.0, 1.00, 1.00),
        ("S2_gearbox_top", 0.8, 0.1, 0.4, 0.85, 1.20),
        ("S3_gearbox_side", 0.8, -0.35, 0.15, 0.95, 1.10),
        ("S4_output_bearing", 1.6, 0.0, 0.0, 1.00, 1.05),
        ("S5_base_left", 0.45, 0.55, -0.2, 0.70, 1.35),
        ("S6_base_right", 1.25, -0.55, -0.2, 0.72, 1.35),
        ("S7_motor_shell", -0.45, 0.05, 0.2, 0.65, 1.45),
        ("S8_coupling", 1.95, 0.1, 0.1, 0.80, 1.25),
    ], columns=["name", "x", "y", "z", "eta", "noise_std"])
    faults = pd.DataFrame([
        ("F1_input_gear", 0.25, 0.0, 0.05, 1.0),
        ("F2_middle_gear", 0.85, 0.0, 0.05, 0.8),
        ("F3_output_gear", 1.45, 0.0, 0.05, 0.7),
    ], columns=["name", "x", "y", "z", "amplitude"])
    return sensors, faults


def gain_matrix(sensors: pd.DataFrame, faults: pd.DataFrame, alpha: float = 0.7, p: float = 1.0, d0: float = 0.15) -> np.ndarray:
    g = np.zeros((len(sensors), len(faults)))
    for j, sj in sensors.iterrows():
        for m, fm in faults.iterrows():
            d = np.linalg.norm(sj[["x", "y", "z"]].to_numpy(float) - fm[["x", "y", "z"]].to_numpy(float))
            g[j, m] = sj["eta"] * np.exp(-alpha * d) / ((d + d0) ** p)
    return g


def noise_covariance(sensors: pd.DataFrame, corr_len: float = 0.9) -> np.ndarray:
    n = len(sensors)
    sig = sensors["noise_std"].to_numpy(float)
    cov = np.zeros((n, n))
    xyz = sensors[["x", "y", "z"]].to_numpy(float)
    for i in range(n):
        for j in range(n):
            d = np.linalg.norm(xyz[i] - xyz[j])
            cov[i, j] = sig[i] * sig[j] * np.exp(-d / corr_len)
    cov += np.eye(n) * 1e-6
    return cov


def score_layout(indices: tuple[int, int, int], g: np.ndarray, cov: np.ndarray, amplitudes: np.ndarray) -> dict:
    gs = g[list(indices), :]
    cs = cov[np.ix_(indices, indices)]
    inv = np.linalg.pinv(cs)
    lambdas = np.array([amplitudes[m] ** 2 * gs[:, m].T @ inv @ gs[:, m] for m in range(gs.shape[1])])
    fisher = gs.T @ inv @ gs
    redundancy = float(np.mean(np.abs(np.corrcoef(cs))))
    score = 0.45 * np.min(lambdas) + 0.25 * np.sum(lambdas) + 0.25 * np.linalg.slogdet(fisher + np.eye(fisher.shape[0]) * 1e-9)[1] - 0.05 * redundancy
    return {"score": float(score), "min_lambda": float(np.min(lambdas)), "sum_lambda": float(np.sum(lambdas)), "logdetF": float(np.linalg.slogdet(fisher + np.eye(fisher.shape[0]) * 1e-9)[1]), "redundancy": redundancy}


def optimize_sensors(cfg: dict) -> pd.DataFrame:
    sensors, faults = default_geometry()
    g = gain_matrix(sensors, faults)
    cov = noise_covariance(sensors)
    amps = faults["amplitude"].to_numpy(float)
    rows = []
    for comb in itertools.combinations(range(len(sensors)), 3):
        r = score_layout(comb, g, cov, amps)
        r["layout"] = ",".join(sensors.iloc[list(comb)]["name"])
        rows.append(r)
    df = pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)
    best = df.iloc[0]
    comp = []
    rng = np.random.default_rng(cfg["seed"])
    snrs = cfg["sensor"]["snrs_db"]
    selected = {
        "robust_optimal": best["layout"],
        "nearest": "S1_input_bearing,S2_gearbox_top,S4_output_bearing",
        "spread": "S1_input_bearing,S5_base_left,S8_coupling",
        "avg_snr": df.sort_values("sum_lambda", ascending=False).iloc[0]["layout"],
        "random": ",".join(rng.choice(sensors["name"], 3, replace=False)),
    }
    for name, layout in selected.items():
        idx = tuple(int(sensors.index[sensors["name"] == s][0]) for s in layout.split(","))
        base = score_layout(idx, g, cov, amps)
        for snr in snrs:
            scale = 10 ** (snr / 10)
            lam = base["min_lambda"] * scale
            pfa = 0.01
            threshold = norm.isf(pfa)
            pd_mean = norm.sf(threshold - np.sqrt(max(lam, 0)))
            comp.append({**base, "strategy": name, "layout": layout, "SNR_dB": snr, "P_D": float(pd_mean), "P_FA": pfa, "freq_rmse_proxy": float(1 / np.sqrt(lam + 1e-9)), "one_sensor_failure_min_lambda": base["min_lambda"] * 0.55})
    return df, pd.DataFrame(comp), sensors, faults
