from __future__ import annotations

import numpy as np
from scipy import optimize, signal

from .single_source import fit_given_freqs
from .model_selection import information_criteria


def candidate_peaks(freqs: np.ndarray, psd: np.ndarray, fs: float, min_distance_hz: float, prominence_factor: float, max_peaks: int) -> list[float]:
    mask = (freqs > 1e-6) & (freqs < fs / 2)
    f = freqs[mask]
    p = psd[mask]
    noise = np.median(p)
    step = np.median(np.diff(f))
    distance = max(1, int(min_distance_hz / step))
    peaks, props = signal.find_peaks(p, prominence=noise * prominence_factor, distance=distance)
    if len(peaks) == 0:
        peaks = np.argsort(p)[-max_peaks:]
        prominences = p[peaks]
    else:
        prominences = props["prominences"]
    order = np.argsort(prominences)[::-1]
    return sorted([float(f[peaks[i]]) for i in order[:max_peaks]])


def esprit_frequencies(x: np.ndarray, fs: float, order: int, embed_dim: int) -> list[float]:
    y = x - np.mean(x)
    n = len(y)
    m = min(embed_dim, n // 3)
    if m <= order + 2:
        return []
    cols = n - m + 1
    # Use a limited Hankel view for speed; long records do not need every column for initialization.
    step = max(1, cols // 2000)
    hankel = np.column_stack([y[i : i + m] for i in range(0, cols, step)])
    u, s, _ = np.linalg.svd(hankel, full_matrices=False)
    r = min(max(2 * order, 2), u.shape[1] - 1)
    us = u[:, :r]
    phi, *_ = np.linalg.lstsq(us[:-1, :], us[1:, :], rcond=None)
    eig = np.linalg.eigvals(phi)
    freqs = np.abs(np.angle(eig)) * fs / (2 * np.pi)
    freqs = sorted(set(round(float(f), 8) for f in freqs if 0 < f < fs / 2))
    return freqs[: order * 2]


def variable_projection(t: np.ndarray, x: np.ndarray, init_freqs: list[float], fs: float) -> dict:
    if len(init_freqs) == 0:
        return fit_given_freqs(t, x, [])
    init = np.array(sorted(init_freqs), dtype=float)
    bounds = [(1e-6, fs / 2 - 1e-6)] * len(init)

    def obj(fv: np.ndarray) -> float:
        fv = np.sort(fv)
        if len(fv) > 1 and np.min(np.diff(fv)) < 1e-5:
            return 1e300
        return fit_given_freqs(t, x, fv)["rss"]

    res = optimize.minimize(obj, init, method="Nelder-Mead", options={"maxiter": 220, "xatol": 1e-8, "fatol": 1e-6})
    freqs = np.sort(res.x if res.success else init)
    freqs = np.array([min(max(f, bounds[0][0]), bounds[0][1]) for f in freqs])
    out = fit_given_freqs(t, x, freqs)
    out["optimizer_success"] = bool(res.success)
    return out


def bic_select(t: np.ndarray, x: np.ndarray, candidate_freqs: list[float], k_max: int, fs: float) -> tuple[list[dict], dict]:
    n = len(x)
    rows = []
    fits: dict[int, dict] = {}
    ranked = sorted(candidate_freqs)
    for k in range(0, k_max + 1):
        init = ranked[:k]
        fit = variable_projection(t, x, init, fs) if k > 0 else fit_given_freqs(t, x, [])
        fits[k] = fit
        rows.append(information_criteria(n, fit["rss"], k))
    best_k = int(min(rows, key=lambda r: r["BIC"])["K"])
    return rows, {"K": best_k, "fit": fits[best_k], "all_fits": fits}
