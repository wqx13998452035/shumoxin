from __future__ import annotations

import numpy as np
import pandas as pd

from .multi_source import esprit_frequencies, variable_projection
from .spectral_analysis import fft_spectrum, welch_psd


def colored_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    e = rng.normal(size=n)
    y = np.zeros(n)
    for i in range(1, n):
        y[i] = 0.85 * y[i - 1] + e[i]
    return y / (np.std(y) + 1e-30)


def make_two_tone(t: np.ndarray, fc: float, delta: float, snr_db: float, noise_type: str, rng: np.random.Generator, residual_pool: np.ndarray | None = None) -> tuple[np.ndarray, list[float]]:
    f1, f2 = fc - delta / 2, fc + delta / 2
    clean = np.cos(2 * np.pi * f1 * t + 0.3) + 0.85 * np.cos(2 * np.pi * f2 * t - 0.9)
    if noise_type == "colored":
        noise = colored_noise(len(t), rng)
    elif noise_type == "residual" and residual_pool is not None and len(residual_pool) >= len(t):
        start = rng.integers(0, len(residual_pool) - len(t) + 1)
        noise = residual_pool[start : start + len(t)].copy()
        noise = (noise - np.mean(noise)) / (np.std(noise) + 1e-30)
    else:
        noise = rng.normal(size=len(t))
    noise *= np.sqrt(np.var(clean) / (10 ** (snr_db / 10)) / (np.var(noise) + 1e-30))
    return clean + noise, [f1, f2]


def estimate_two(method: str, t: np.ndarray, x: np.ndarray, fs: float, fmax: float) -> list[float]:
    if method == "fft":
        f, a = fft_spectrum(x, fs)
        idx = np.argsort(a[(f > 0) & (f < fmax)])[-2:]
        ff = f[(f > 0) & (f < fmax)][idx]
        return sorted(map(float, ff))
    if method == "welch":
        f, p = welch_psd(x, fs, min(4096, len(x)), 0.5, max(8192, len(x)))
        idx = np.argsort(p[(f > 0) & (f < fmax)])[-2:]
        ff = f[(f > 0) & (f < fmax)][idx]
        return sorted(map(float, ff))
    init = esprit_frequencies(x, fs, 2, min(120, len(x) // 3))
    if len(init) < 2:
        return []
    init = sorted(init, key=lambda z: abs(z - np.median(init)))[:2]
    if method == "esprit_lsq":
        return [c["f"] for c in variable_projection(t, x, init, fs)["components"]]
    return sorted(init[:2])


def run_resolution_experiment(fs: float, residual_pool: np.ndarray, cfg: dict) -> pd.DataFrame:
    rng = np.random.default_rng(cfg["seed"])
    seconds = cfg["resolution"]["segment_seconds"]
    t = np.arange(0, seconds, 1 / fs)
    fc = 3.0
    eps = max(1 / seconds, 0.002)
    rows = []
    repeats = int(cfg["resolution"]["fast_repeats"])
    for noise_type in ["white", "colored", "residual"]:
        for snr in cfg["resolution"]["snrs_db"]:
            for delta in cfg["resolution"]["deltas"]:
                for method in cfg["resolution"]["methods"]:
                    ok = 0
                    errs = []
                    count_ok = 0
                    for _ in range(repeats):
                        x, truth = make_two_tone(t, fc, float(delta), float(snr), noise_type, rng, residual_pool)
                        est = estimate_two(method, t, x, fs, fs / 2)
                        if len(est) >= 2:
                            est = sorted(est[:2])
                            e = max(abs(est[0] - truth[0]), abs(est[1] - truth[1]))
                            errs.append(e)
                            count_ok += 1
                            ok += int(e < eps)
                    rows.append({
                        "noise_type": noise_type,
                        "SNR_dB": snr,
                        "delta_f": delta,
                        "method": method,
                        "success_rate": ok / repeats,
                        "frequency_rmse": float(np.sqrt(np.mean(np.square(errs)))) if errs else np.nan,
                        "count_accuracy": count_ok / repeats,
                        "epsilon": eps,
                        "repeats": repeats,
                    })
    return pd.DataFrame(rows)
