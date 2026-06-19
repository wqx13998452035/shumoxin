from __future__ import annotations

import numpy as np
from scipy import optimize, stats

from .utils import wrap_phase


def design_matrix(t: np.ndarray, freqs: list[float] | np.ndarray) -> np.ndarray:
    cols = [np.ones_like(t)]
    for f in np.asarray(freqs, dtype=float):
        w = 2 * np.pi * f * t
        cols.append(np.cos(w))
        cols.append(np.sin(w))
    return np.column_stack(cols)


def fit_given_freqs(t: np.ndarray, x: np.ndarray, freqs: list[float] | np.ndarray) -> dict:
    h = design_matrix(t, freqs)
    theta, *_ = np.linalg.lstsq(h, x, rcond=None)
    yhat = h @ theta
    resid = x - yhat
    rss = float(np.dot(resid, resid))
    params = []
    for i, f in enumerate(freqs):
        a = theta[1 + 2 * i]
        b = theta[2 + 2 * i]
        params.append(
            {
                "f": float(f),
                "a": float(a),
                "b": float(b),
                "A": float(np.hypot(a, b)),
                "phi": float(wrap_phase(np.arctan2(-b, a))),
            }
        )
    return {"theta": theta, "fit": yhat, "residual": resid, "rss": rss, "components": params, "c": float(theta[0])}


def rss_for_frequency(f: float, t: np.ndarray, x: np.ndarray) -> float:
    return fit_given_freqs(t, x, [f])["rss"]


def glrt_single(t: np.ndarray, x: np.ndarray, f_center: float, half_width: float, points: int) -> dict:
    lo = max(1e-9, f_center - half_width)
    hi = f_center + half_width
    grid = np.linspace(lo, hi, points)
    rss = np.array([rss_for_frequency(float(f), t, x) for f in grid])
    best = float(grid[np.argmin(rss)])
    bracket_lo = max(lo, best - (grid[1] - grid[0]) * 3)
    bracket_hi = min(hi, best + (grid[1] - grid[0]) * 3)
    opt = optimize.minimize_scalar(lambda f: rss_for_frequency(f, t, x), bounds=(bracket_lo, bracket_hi), method="bounded")
    f_hat = float(opt.x if opt.success else best)
    fit = fit_given_freqs(t, x, [f_hat])
    null = fit_given_freqs(t, x, [])
    n = len(x)
    f_stat = ((null["rss"] - fit["rss"]) / 2) / (fit["rss"] / (n - 3))
    p_value = float(stats.f.sf(f_stat, 2, n - 3))
    return {"grid_freq": grid, "grid_rss": rss, "f_hat": f_hat, "fit": fit, "null_rss": null["rss"], "f_stat": float(f_stat), "p_value": p_value}


def bootstrap_params(t: np.ndarray, fit: dict, runs: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    fitted = fit["fit"]
    residual = fit["residual"] - np.mean(fit["residual"])
    f0 = fit["components"][0]["f"]
    vals = []
    n = len(t)
    for _ in range(runs):
        xb = fitted + rng.choice(residual, size=n, replace=True)
        fb = fit_given_freqs(t, xb, [f0])["components"][0]
        vals.append([fb["f"], fb["A"], fb["phi"]])
    arr = np.asarray(vals)
    return {
        "f_ci": [float(f0), float(f0)],
        "A_ci": [float(np.percentile(arr[:, 1], 2.5)), float(np.percentile(arr[:, 1], 97.5))],
        "phi_ci": [float(np.percentile(arr[:, 2], 2.5)), float(np.percentile(arr[:, 2], 97.5))],
    }


def fit_quality(x: np.ndarray, yhat: np.ndarray, resid: np.ndarray) -> dict:
    var_x = float(np.var(x, ddof=1))
    var_r = float(np.var(resid, ddof=1))
    return {
        "rss": float(np.dot(resid, resid)),
        "residual_variance": var_r,
        "r2": float(1 - np.dot(resid, resid) / (np.dot(x - np.mean(x), x - np.mean(x)) + 1e-30)),
        "explained_variance": float(1 - var_r / (var_x + 1e-30)),
        "snr_est_db": float(10 * np.log10((np.var(yhat) + 1e-30) / (var_r + 1e-30))),
    }
