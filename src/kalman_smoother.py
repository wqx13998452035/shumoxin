from __future__ import annotations

import numpy as np


def harmonic_kalman_rts(t: np.ndarray, x: np.ndarray, f: float, q: float = 1e-7, r: float | None = None) -> dict:
    dt = float(np.median(np.diff(t)))
    w = 2 * np.pi * f
    a = np.array([[np.cos(w * dt), -np.sin(w * dt)], [np.sin(w * dt), np.cos(w * dt)]])
    h = np.array([[1.0, 0.0]])
    qmat = np.eye(2) * q
    rvar = float(np.var(x) * 0.5 if r is None else r)
    n = len(x)
    xf = np.zeros((n, 2)); pf = np.zeros((n, 2, 2))
    xp = np.zeros((n, 2)); pp = np.zeros((n, 2, 2))
    xf[0] = [x[0], 0]; pf[0] = np.eye(2)
    for k in range(1, n):
        xp[k] = a @ xf[k - 1]; pp[k] = a @ pf[k - 1] @ a.T + qmat
        s = float(h @ pp[k] @ h.T + rvar)
        kg = pp[k] @ h.T / s
        xf[k] = xp[k] + (kg[:, 0] * (x[k] - float(h @ xp[k])))
        pf[k] = (np.eye(2) - kg @ h) @ pp[k]
    xs = xf.copy(); ps = pf.copy()
    for k in range(n - 2, -1, -1):
        c = pf[k] @ a.T @ np.linalg.pinv(pp[k + 1])
        xs[k] = xf[k] + c @ (xs[k + 1] - xp[k + 1])
        ps[k] = pf[k] + c @ (ps[k + 1] - pp[k + 1]) @ c.T
    return {"smoothed": xs[:, 0], "state": xs, "cov": ps}
