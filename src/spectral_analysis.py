from __future__ import annotations

import numpy as np
from scipy import signal


def sampling_rate(t: np.ndarray) -> float:
    return float(1.0 / np.median(np.diff(t)))


def fft_spectrum(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    n = len(x)
    win = signal.windows.hann(n, sym=False)
    spec = np.fft.rfft((x - np.mean(x)) * win)
    freqs = np.fft.rfftfreq(n, 1 / fs)
    amp = 2 * np.abs(spec) / np.sum(win)
    return freqs, amp


def welch_psd(x: np.ndarray, fs: float, nperseg: int, overlap: float, nfft: int) -> tuple[np.ndarray, np.ndarray]:
    nperseg = min(int(nperseg), len(x))
    noverlap = int(nperseg * overlap)
    return signal.welch(
        x - np.mean(x),
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=max(nfft, nperseg),
        detrend="constant",
        scaling="density",
    )


def dominant_frequency(freqs: np.ndarray, values: np.ndarray, min_freq: float = 1e-6, max_freq: float | None = None) -> float:
    mask = freqs > min_freq
    if max_freq is not None:
        mask &= freqs <= max_freq
    idx = np.argmax(values[mask])
    return float(freqs[mask][idx])


def autocorr_frequency(x: np.ndarray, fs: float, f_hint: float | None = None) -> float:
    y = x - np.mean(x)
    ac = signal.correlate(y, y, mode="full", method="fft")[len(y) - 1 :]
    ac /= ac[0] + 1e-30
    min_lag = max(1, int(fs / 50))
    max_lag = int(fs / 0.02)
    if f_hint and f_hint > 0:
        lag0 = int(fs / f_hint)
        min_lag = max(1, int(lag0 * 0.5))
        max_lag = min(len(ac) - 1, int(lag0 * 1.5))
    peaks, _ = signal.find_peaks(ac[min_lag:max_lag])
    if len(peaks) == 0:
        return float("nan")
    lag = min_lag + peaks[np.argmax(ac[min_lag:max_lag][peaks])]
    return float(fs / lag)


def stft_map(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nperseg = min(2048, len(x) // 4)
    return signal.stft(x - np.mean(x), fs=fs, nperseg=nperseg, noverlap=nperseg // 2)
