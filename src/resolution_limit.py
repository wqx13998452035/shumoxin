from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

from .spectral_analysis import welch_psd
from .visualization import savefig, setup_style


def _detect_two_peaks(x: np.ndarray, fs: float, f_low: float = 8.0, f_high: float = 13.0) -> list[float]:
    """使用当前 Welch 频谱峰值思路检测 8-13 Hz 范围内的两个主峰。"""
    freqs, power = welch_psd(x, fs, nperseg=min(8192, len(x)), overlap=0.5, nfft=max(65536, len(x)))
    mask = (freqs >= f_low) & (freqs <= f_high)
    f = freqs[mask]
    p = power[mask]
    if len(f) < 3:
        return []
    step = float(np.median(np.diff(f)))
    peaks, props = signal.find_peaks(p, prominence=np.median(p) * 3.0, distance=max(1, int(0.03 / step)))
    if len(peaks) < 2:
        peaks = np.argsort(p)[-2:]
        strengths = p[peaks]
    else:
        strengths = props["prominences"]
    order = np.argsort(strengths)[::-1][:2]
    return sorted(float(f[int(peaks[i])]) for i in order)


def run_resolution_limit_experiment(
    out_root: str | Path = "outputs",
    fs: float = 100.0,
    duration: float = 400.0,
    deltas: list[float] | None = None,
    snr_db: float = -5.0,
    seed: int = 2026,
) -> dict[str, Any]:
    """运行近邻频率分辨率实验，并保存表格和曲线。"""
    deltas = deltas or [1.0, 0.8, 0.5, 0.3, 0.2, 0.1, 0.05]
    out_root = Path(out_root)
    tables = out_root / "tables"
    figures = out_root / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    t = np.arange(0, duration + 1 / fs, 1 / fs)
    rows = []
    for delta in deltas:
        f1 = 10.0
        f2 = 10.0 + float(delta)
        clean = np.cos(2 * np.pi * f1 * t) + np.cos(2 * np.pi * f2 * t)
        noise = rng.normal(size=len(t))
        noise *= np.sqrt(np.var(clean) / (10 ** (snr_db / 10)) / (np.var(noise) + 1e-30))
        x = clean + noise
        detected = _detect_two_peaks(x, fs)
        if len(detected) >= 2:
            error = max(abs(detected[0] - f1), abs(detected[1] - f2))
            success = bool(error <= max(0.05, delta / 3))
            note = "成功分离两个近邻峰" if success else "检测到两个峰但频率误差偏大"
        else:
            error = np.nan
            success = False
            note = "未能稳定分离两个频率峰"
        rows.append(
            {
                "delta_f": float(delta),
                "detected_frequencies": ",".join(f"{v:.6g}" for v in detected),
                "success": success,
                "frequency_error": float(error) if np.isfinite(error) else np.nan,
                "note": note,
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(tables / "resolution_limit_results.csv", index=False, encoding="utf-8-sig")
    ok = df[df["success"]].sort_values("delta_f")
    min_delta = float(ok["delta_f"].iloc[0]) if len(ok) else float("nan")

    setup_style()
    plt.figure(figsize=(7.5, 3.8))
    plt.plot(df["delta_f"], df["success"].astype(int), marker="o", lw=1.2)
    plt.gca().invert_xaxis()
    plt.yticks([0, 1], ["Failed", "Separated"])
    plt.xlabel("Frequency spacing delta_f (Hz)")
    plt.ylabel("Separation result")
    plt.title("Resolution limit experiment")
    savefig(figures / "resolution_limit_curve")
    return {
        "min_resolvable_delta_f": min_delta,
        "table": str(tables / "resolution_limit_results.csv"),
        "figure": str(figures / "resolution_limit_curve.png"),
        "rows": df.to_dict(orient="records"),
    }
