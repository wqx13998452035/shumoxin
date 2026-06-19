from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import signal


def _preprocess_for_envelope(x: np.ndarray) -> np.ndarray:
    """在 Hilbert 包络提取前去除均值和线性趋势。"""
    y = np.asarray(x, dtype=float)
    y = y - np.mean(y)
    return signal.detrend(y, type="linear")


def _bandpass_filter(x: np.ndarray, fs: float, bandpass: tuple[float, float]) -> np.ndarray:
    """使用零相位 Butterworth 带通滤波，并检查奈奎斯特频率约束。"""
    low, high = map(float, bandpass)
    nyquist = fs / 2.0
    if low <= 0:
        raise ValueError("带通滤波低截止频率必须为正数。")
    if high <= low:
        raise ValueError("带通滤波高截止频率必须大于低截止频率。")
    if high >= nyquist:
        raise ValueError(f"带通滤波高截止频率必须低于奈奎斯特频率 ({nyquist:g} Hz)。")
    b, a = signal.butter(4, [low / nyquist, high / nyquist], btype="bandpass")
    return signal.filtfilt(b, a, x)


def compute_envelope(x: np.ndarray, fs: float, bandpass: tuple[float, float] | None = None) -> dict[str, np.ndarray]:
    """计算振动信号的 Hilbert 包络。

    参数
    ----------
    x:
        输入振动信号。
    fs:
        采样频率，单位 Hz。
    bandpass:
        可选的 ``(low, high)`` Butterworth 带通频段，单位 Hz。当轴承或齿轮
        冲击调制较高共振频带时，带通滤波有助于包络解调。
    """
    if fs <= 0:
        raise ValueError("采样频率 fs 必须为正数。")
    preprocessed = _preprocess_for_envelope(x)
    filtered = _bandpass_filter(preprocessed, fs, bandpass) if bandpass is not None else preprocessed
    analytic_signal = signal.hilbert(filtered)
    envelope = np.abs(analytic_signal)
    envelope = envelope - np.mean(envelope)
    return {
        "preprocessed": preprocessed,
        "filtered": filtered,
        "analytic_signal": analytic_signal,
        "envelope": envelope,
    }


def envelope_spectrum(
    x: np.ndarray,
    fs: float,
    method: str = "welch",
    nperseg: int | None = None,
    overlap: float = 0.5,
    nfft: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """使用 FFT 或 Welch PSD 估计包络信号频谱。"""
    y = np.asarray(x, dtype=float) - np.mean(x)
    if method == "fft":
        win = signal.windows.hann(len(y), sym=False)
        fft_len = int(nfft or len(y))
        spec = np.fft.rfft(y * win, n=fft_len)
        freqs = np.fft.rfftfreq(fft_len, 1 / fs)
        power = np.square(np.abs(spec)) / (np.sum(win) ** 2 + 1e-30)
        return freqs, power
    if method != "welch":
        raise ValueError("包络谱方法必须为 'welch' 或 'fft'。")
    nperseg = min(int(nperseg or 4096), len(y))
    noverlap = int(nperseg * overlap)
    nfft = max(int(nfft or nperseg), nperseg)
    freqs, power = signal.welch(
        y,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=nfft,
        detrend="constant",
        scaling="density",
    )
    return freqs, power


def detect_envelope_peaks(freqs: np.ndarray, power: np.ndarray, max_peaks: int = 5) -> pd.DataFrame:
    """检测包络谱中的主要峰值。

    返回包含频率、峰值强度和相对能量占比的表格。直流分量会被忽略，因为
    包络解调后常出现较大的非诊断性低频偏置。
    """
    freqs = np.asarray(freqs, dtype=float)
    power = np.asarray(power, dtype=float)
    mask = freqs > 1e-9
    f = freqs[mask]
    p = power[mask]
    if len(f) == 0:
        return pd.DataFrame(columns=["rank", "frequency_hz", "peak_power", "relative_energy"])
    baseline = np.median(p) + 1e-30
    peaks, props = signal.find_peaks(p, prominence=baseline * 3.0)
    if len(peaks) == 0:
        peaks = np.argsort(p)[-max_peaks:]
        strengths = p[peaks]
    else:
        strengths = props["prominences"]
    order = np.argsort(strengths)[::-1][:max_peaks]
    total = float(np.sum(p) + 1e-30)
    rows = []
    for rank, idx in enumerate(order, start=1):
        peak_idx = int(peaks[idx])
        rows.append(
            {
                "rank": rank,
                "frequency_hz": float(f[peak_idx]),
                "peak_power": float(p[peak_idx]),
                "relative_energy": float(p[peak_idx] / total),
            }
        )
    return pd.DataFrame(rows)


def run_envelope_analysis(
    t: np.ndarray,
    x: np.ndarray,
    fs: float,
    bandpass: tuple[float, float] | None = None,
    method: str = "welch",
    max_peaks: int = 5,
    nperseg: int | None = None,
    overlap: float = 0.5,
    nfft: int | None = None,
) -> dict[str, Any]:
    """对一条振动记录运行完整 Hilbert 包络谱分析。"""
    env = compute_envelope(x, fs, bandpass=bandpass)
    freqs, power = envelope_spectrum(
        env["envelope"],
        fs,
        method=method,
        nperseg=nperseg,
        overlap=overlap,
        nfft=nfft,
    )
    peaks = detect_envelope_peaks(freqs, power, max_peaks=max_peaks)
    dominant = float(peaks["frequency_hz"].iloc[0]) if len(peaks) else float("nan")
    return {
        "t": np.asarray(t, dtype=float),
        "fs": float(fs),
        "bandpass": bandpass,
        "method": method,
        "filtered": env["filtered"],
        "envelope": env["envelope"],
        "freqs": freqs,
        "power": power,
        "peaks": peaks,
        "dominant_frequency_hz": dominant,
    }
