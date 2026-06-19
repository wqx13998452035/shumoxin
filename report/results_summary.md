# Results Summary

## Data

Excel sheets: 单源故障, 多故障源.

Sampling interval is 0.01 s, sampling frequency
is 100 Hz, and Nyquist frequency is
50 Hz. No missing values were found in the loaded
signal columns.

## Single-Source Fault

Final frequency: `2.000001612` Hz.

Hilbert envelope dominant frequency: `1.173400879` Hz.

Amplitude: `0.03519031727`.

Initial phase: `0.002762798295` rad.

Recovered expression:

`s_hat(t) = 0.035190317 cos(2*pi*2.000001612*t +0.0027627983)`.

GLRT/F-test p-value: `0.000e+00`. Actual data have no provided clean
ground truth, so reported fit metrics are residual variance, explained variance,
R2 and SNR estimate, not true RMSE against an unavailable clean signal.

## Multi-Source Fault

BIC-selected source count: `4`.

Recovered expression:

`s_hat(t) = 0.019098558 cos(2*pi*4.000027831*t -0.23569808) + 0.024837383 cos(2*pi*7.999840964*t +1.8359282) + 0.010500106 cos(2*pi*13.00012202*t +2.510915) + 0.040051179 cos(2*pi*14.0000373*t -1.4759929)`.

See `outputs/tables/multi_parameter_estimates.csv` for each component's
frequency, amplitude, phase and energy contribution.

## Frequency Resolution

The default run uses a quick Monte Carlo setting for reproducibility and speed.
Increase `resolution.fast_repeats` or use `formal_repeats` for a paper-grade
run. Limits are saved in
`outputs/tables/frequency_resolution_limits.csv`.

## Sensor Optimization

Best simulated layout:

`S1_input_bearing,S3_gearbox_side,S4_output_bearing`.

This is a simulation based on assumed geometry, propagation decay and spatially
correlated noise; it is not a claim about real equipment coordinates.
