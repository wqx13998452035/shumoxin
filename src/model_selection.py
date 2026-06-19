from __future__ import annotations

import numpy as np


def information_criteria(n: int, rss: float, k: int) -> dict[str, float]:
    p = 3 * k + 1
    sigma2 = max(rss / n, 1e-300)
    return {
        "K": k,
        "p": p,
        "RSS": float(rss),
        "AIC": float(n * np.log(sigma2) + 2 * p),
        "BIC": float(n * np.log(sigma2) + p * np.log(n)),
    }
