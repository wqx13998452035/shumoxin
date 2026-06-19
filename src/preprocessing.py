from __future__ import annotations

import numpy as np
from scipy import signal


def preprocess_signal(t: np.ndarray, x: np.ndarray) -> dict[str, np.ndarray]:
    demeaned = x - np.mean(x)
    detrended = signal.detrend(demeaned, type="linear")
    med = np.median(detrended)
    mad = np.median(np.abs(detrended - med)) + 1e-30
    z = (detrended - med) / (1.4826 * mad)
    # Only winsorize extreme numerical spikes; the default signal for modeling remains detrended.
    robust = detrended.copy()
    mask = np.abs(z) > 10
    if np.any(mask):
        lo, hi = np.percentile(detrended[~mask], [0.1, 99.9])
        robust[mask] = np.clip(robust[mask], lo, hi)
    return {"raw": x, "demeaned": demeaned, "detrended": detrended, "robust": robust}
