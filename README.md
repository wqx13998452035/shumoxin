# Mechanical Fault Detection

Reproducible Python project for weak periodic mechanical fault detection.

## Environment

```bash
cd /home/wqx/mechanical_fault_detection
python3 -m pip install -r requirements.txt
```

PyTorch is optional for the default run. The statistical signal-processing
pipeline runs without it.

## Run

```bash
python3 scripts/run_all.py --config configs/default.yaml
```

The command generates:

- EDA figures under `outputs/figures/`
- Hilbert envelope time/spectrum figures under `outputs/figures/`
- result tables as CSV and Excel under `outputs/tables/`
- logs under `outputs/logs/`
- final JSON results under `outputs/results/`
- paper drafting materials under `report/`

## Hilbert Envelope Spectrum

The pipeline includes a Hilbert envelope analysis module in
`src/envelope_analysis.py`. It demeans and detrends the vibration signal,
optionally applies a Butterworth bandpass filter, computes the analytic signal
with `scipy.signal.hilbert`, extracts the envelope, and estimates the envelope
spectrum with FFT or Welch PSD.

Configuration is controlled in `configs/default.yaml`:

```yaml
envelope:
  method: "welch"
  bandpass:
  max_peaks: 5
  nperseg: 8192
  overlap: 0.5
  nfft: 65536
```

Set `bandpass` to a frequency pair such as `[50, 500]` when a known resonance
band should be demodulated. Leave it empty to analyze the detrended signal
directly.

Envelope outputs include:

- `outputs/figures/envelope_time.png`
- `outputs/figures/envelope_spectrum.png`
- `outputs/tables/single_envelope_peaks.csv`
- `outputs/tables/multi_envelope_peaks.csv`
- `outputs/tables/envelope_model_frequency_comparison.csv`
- `report/envelope_analysis.md`

## Notes

The actual Excel data do not provide clean ground-truth fault waveforms, so the
project does not fabricate true RMSE for real data. Real-data evaluation uses
residual variance, explained variance, SNR estimates, significance tests and
parameter stability. True RMSE is reserved for simulation experiments.
