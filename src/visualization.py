from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal, stats

from .spectral_analysis import fft_spectrum, stft_map, welch_psd


def setup_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.unicode_minus": False,
    })


def savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path.with_suffix(".png"), dpi=300)
    plt.savefig(path.with_suffix(".pdf"))
    plt.close()


def plot_eda(prefix: str, t: np.ndarray, x: np.ndarray, fs: float, out: Path, cfg: dict) -> None:
    setup_style()
    plt.figure(figsize=(9, 3.2)); plt.plot(t, x, lw=0.6); plt.xlabel("Time (s)"); plt.ylabel("Acceleration"); plt.title(f"{prefix} full time signal"); savefig(out / f"{prefix}_time_full")
    nloc = int(cfg["signal"]["local_seconds"] * fs)
    plt.figure(figsize=(9, 3.2)); plt.plot(t[:nloc], x[:nloc], lw=0.8); plt.xlabel("Time (s)"); plt.ylabel("Acceleration"); plt.title(f"{prefix} local time signal"); savefig(out / f"{prefix}_time_local")
    f, a = fft_spectrum(x, fs)
    plt.figure(figsize=(8, 3.2)); plt.plot(f, a, lw=0.8); plt.xlim(0, fs / 2); plt.xlabel("Frequency (Hz)"); plt.ylabel("Amplitude"); plt.title(f"{prefix} FFT amplitude"); savefig(out / f"{prefix}_fft_spectrum")
    fw, p = welch_psd(x, fs, cfg["signal"]["welch_nperseg"], cfg["signal"]["welch_overlap"], cfg["signal"]["welch_nfft"])
    plt.figure(figsize=(8, 3.2)); plt.semilogy(fw, p, lw=0.8); plt.xlim(0, fs / 2); plt.xlabel("Frequency (Hz)"); plt.ylabel("PSD"); plt.title(f"{prefix} Welch PSD"); savefig(out / f"{prefix}_welch_psd")
    ac = signal.correlate(x - np.mean(x), x - np.mean(x), mode="full", method="fft")[len(x)-1:]
    ac = ac / (ac[0] + 1e-30)
    lags = np.arange(min(len(ac), int(30 * fs))) / fs
    plt.figure(figsize=(8, 3.2)); plt.plot(lags, ac[:len(lags)], lw=0.8); plt.xlabel("Lag (s)"); plt.ylabel("Autocorrelation"); plt.title(f"{prefix} autocorrelation"); savefig(out / f"{prefix}_autocorrelation")
    f0 = fw[np.argmax(p[fw > 1e-6]) + np.where(fw > 1e-6)[0][0]]
    mask = (fw >= max(0, f0 - 1)) & (fw <= f0 + 1)
    plt.figure(figsize=(8, 3.2)); plt.semilogy(fw[mask], p[mask], lw=0.9); plt.xlabel("Frequency (Hz)"); plt.ylabel("PSD"); plt.title(f"{prefix} local spectrum near {f0:.4f} Hz"); savefig(out / f"{prefix}_spectrum_zoom")
    fst, tst, z = stft_map(x, fs)
    plt.figure(figsize=(8, 3.6)); plt.pcolormesh(tst, fst, 20*np.log10(np.abs(z)+1e-12), shading="auto", cmap="viridis"); plt.ylim(0, fs/2); plt.xlabel("Time (s)"); plt.ylabel("Frequency (Hz)"); plt.colorbar(label="Magnitude (dB)"); plt.title(f"{prefix} STFT"); savefig(out / f"{prefix}_stft")
    win = max(16, int(10 * fs)); step = max(1, win // 4)
    centers=[]; means=[]; stds=[]; dom=[]
    for i in range(0, len(x)-win+1, step):
        seg=x[i:i+win]; centers.append(t[i+win//2]); means.append(np.mean(seg)); stds.append(np.std(seg))
        ff, aa = fft_spectrum(seg, fs); dom.append(ff[1:][np.argmax(aa[1:])])
    plt.figure(figsize=(9, 4.2))
    plt.plot(centers, means, label="mean"); plt.plot(centers, stds, label="std"); plt.plot(centers, dom, label="dominant freq (Hz)")
    plt.xlabel("Time (s)"); plt.legend(); plt.title(f"{prefix} sliding statistics"); savefig(out / f"{prefix}_sliding_stats")


def plot_single_results(t: np.ndarray, x: np.ndarray, fit: dict, glrt: dict, fs: float, out: Path) -> None:
    setup_style()
    n = min(len(t), int(10 * fs))
    plt.figure(figsize=(9, 3.4)); plt.plot(t[:n], x[:n], lw=0.7, label="observed"); plt.plot(t[:n], fit["fit"][:n], lw=1.1, label="recovered"); plt.xlabel("Time (s)"); plt.ylabel("Acceleration"); plt.legend(); plt.title("single reconstruction local"); savefig(out / "single_reconstruction")
    plt.figure(figsize=(9, 3.2)); plt.plot(t, fit["fit"], lw=0.7); plt.xlabel("Time (s)"); plt.ylabel("Recovered"); plt.title("single recovered full signal"); savefig(out / "single_recovered_full")
    plt.figure(figsize=(9, 3.2)); plt.plot(t, fit["residual"], lw=0.5); plt.xlabel("Time (s)"); plt.ylabel("Residual"); plt.title("single residual"); savefig(out / "single_residual")
    plt.figure(figsize=(8, 3.2)); plt.plot(glrt["grid_freq"], glrt["grid_rss"], lw=0.9); plt.axvline(glrt["f_hat"], color="crimson", lw=1); plt.xlabel("Frequency (Hz)"); plt.ylabel("RSS"); plt.title("GLRT/matched detection RSS spectrum"); savefig(out / "single_glrt_spectrum")
    for name, arr in [("observed", x), ("recovered", fit["fit"]), ("residual", fit["residual"])]:
        f, a = fft_spectrum(arr, fs); plt.plot(f, a, lw=0.8, label=name)
    plt.xlim(0, fs/2); plt.xlabel("Frequency (Hz)"); plt.ylabel("Amplitude"); plt.legend(); plt.title("single spectral comparison"); savefig(out / "single_residual_spectrum")
    plt.figure(figsize=(7, 3.2)); plt.hist(fit["residual"], bins=80, density=True, alpha=0.75); plt.xlabel("Residual"); plt.ylabel("Density"); plt.title("single residual distribution"); savefig(out / "single_residual_distribution")


def plot_multi_results(t: np.ndarray, x: np.ndarray, fit: dict, bic_rows: list[dict], fs: float, out: Path) -> None:
    setup_style()
    plt.figure(figsize=(7, 3.2)); plt.plot([r["K"] for r in bic_rows], [r["BIC"] for r in bic_rows], marker="o"); plt.xlabel("K"); plt.ylabel("BIC"); plt.title("multi-source BIC curve"); savefig(out / "multi_bic_curve")
    n = min(len(t), int(10 * fs))
    plt.figure(figsize=(9, 3.4)); plt.plot(t[:n], x[:n], lw=0.6, label="observed"); plt.plot(t[:n], fit["fit"][:n], lw=1.1, label="reconstruction"); plt.legend(); plt.xlabel("Time (s)"); plt.ylabel("Acceleration"); plt.title("multi reconstruction local"); savefig(out / "multi_reconstruction")
    plt.figure(figsize=(9, 4.2))
    for comp in fit["components"]:
        s = comp["A"] * np.cos(2*np.pi*comp["f"]*t + comp["phi"])
        plt.plot(t[:n], s[:n], lw=0.9, label=f"{comp['f']:.4f} Hz")
    plt.xlabel("Time (s)"); plt.ylabel("Component"); plt.legend(); plt.title("multi-source components"); savefig(out / "multi_components")
