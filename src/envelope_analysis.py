from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import signal


def _preprocess_for_envelope(x: np.ndarray) -> np.ndarray:
    """Remove offset and linear trend before Hilbert envelope extraction."""
    y = np.asarray(x, dtype=float)
    y = y - np.mean(y)
    return signal.detrend(y, type="linear")


def _bandpass_filter(x: np.ndarray, fs: float, bandpass: tuple[float, float]) -> np.ndarray:
    """Apply a zero-phase Butterworth bandpass filter with Nyquist checks."""
    low, high = map(float, bandpass)
    nyquist = fs / 2.0
    if low <= 0:
        raise ValueError("Bandpass low cutoff must be positive.")
    if high <= low:
        raise ValueError("Bandpass high cutoff must be greater than low cutoff.")
    if high >= nyquist:
        raise ValueError(f"Bandpass high cutoff must be below Nyquist frequency ({nyquist:g} Hz).")
    b, a = signal.butter(4, [low / nyquist, high / nyquist], btype="bandpass")
    return signal.filtfilt(b, a, x)


def compute_envelope(x: np.ndarray, fs: float, bandpass: tuple[float, float] | None = None) -> dict[str, np.ndarray]:
    """Compute the Hilbert envelope of a vibration signal.

    Parameters
    ----------
    x:
        Input vibration signal.
    fs:
        Sampling frequency in Hz.
    bandpass:
        Optional ``(low, high)`` Butterworth bandpass range in Hz. Bandpass
        filtering is useful when bearing or gear impacts modulate a higher
        resonance band.
    """
    if fs <= 0:
        raise ValueError("Sampling frequency fs must be positive.")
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
    """Estimate the spectrum of an envelope signal with FFT or Welch PSD."""
    y = np.asarray(x, dtype=float) - np.mean(x)
    if method == "fft":
        win = signal.windows.hann(len(y), sym=False)
        fft_len = int(nfft or len(y))
        spec = np.fft.rfft(y * win, n=fft_len)
        freqs = np.fft.rfftfreq(fft_len, 1 / fs)
        power = np.square(np.abs(spec)) / (np.sum(win) ** 2 + 1e-30)
        return freqs, power
    if method != "welch":
        raise ValueError("Envelope spectrum method must be 'welch' or 'fft'.")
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
    """Detect dominant peaks in an envelope spectrum.

    Returns a table containing frequency, peak strength and relative energy
    share. The DC bin is ignored because envelope demodulation often leaves a
    large non-diagnostic low-frequency offset.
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
    """Run complete Hilbert envelope analysis for a vibration record."""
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
