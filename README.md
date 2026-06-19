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
- result tables as CSV and Excel under `outputs/tables/`
- logs under `outputs/logs/`
- final JSON results under `outputs/results/`
- paper drafting materials under `report/`

## Notes

The actual Excel data do not provide clean ground-truth fault waveforms, so the
project does not fabricate true RMSE for real data. Real-data evaluation uses
residual variance, explained variance, SNR estimates, significance tests and
parameter stability. True RMSE is reserved for simulation experiments.
