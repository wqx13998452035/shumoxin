# Hilbert Envelope Spectrum Analysis

## Engineering Motivation

Mechanical faults such as bearing defects, gear tooth damage and rubbing often
produce repeated impacts. The impact train may excite a higher structural
resonance, so the raw vibration spectrum can be dominated by carrier or
resonance frequencies rather than the actual fault repetition frequency.
Hilbert envelope analysis demodulates the vibration signal and makes this
low-frequency repetition pattern easier to inspect.

## Principle

The signal is first demeaned and detrended. If a bandpass range is configured,
a zero-phase Butterworth bandpass filter is applied before demodulation. The
analytic signal is then computed by `scipy.signal.hilbert`, and its magnitude is
used as the envelope:

`envelope(t)=abs(hilbert(x(t)))`.

The envelope spectrum is estimated with `welch` and dominant envelope
peaks are ranked by peak power and relative energy.

## Single-Source Result

GLRT final frequency: `2.000001612` Hz.

Dominant envelope frequency: `1.173400879` Hz.

Absolute difference: `0.826601` Hz.

The single-source envelope result is **not fully consistent** with the
FFT/Welch/GLRT line. If consistent, the fault frequency is supported by both the
raw-spectrum model and the demodulated impact-envelope model. If not fully
consistent, the signal may contain impact modulation, sidebands or nonstationary
components that are not well represented by a single stable sinusoid.

## Multi-Source Result

BIC-selected source count: `4`.

Dominant envelope frequency: `5.999755859` Hz.

Nearest ESPRIT/BIC/NLS component difference: `1.99973` Hz.

The multi-source envelope result is **not fully consistent** with the
ESPRIT/BIC/NLS components. Agreement indicates that the same fault repetition
frequencies are visible after demodulation. Disagreement suggests possible
impulse modulation, close sidebands, weak transient faults or a nonstationary
fault component that the sinusoidal model only partly captures.

Detailed peak tables are saved to
`outputs/tables/single_envelope_peaks.csv`,
`outputs/tables/multi_envelope_peaks.csv`, and
`outputs/tables/envelope_model_frequency_comparison.csv`.
Figures are saved as `outputs/figures/envelope_time.png` and
`outputs/figures/envelope_spectrum.png`.
