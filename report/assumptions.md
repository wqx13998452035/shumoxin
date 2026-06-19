# Assumptions

1. The Excel time column is in seconds and the signal column is vibration
   acceleration in a consistent unit.
2. Main periodic components are well approximated by sinusoids over the analyzed
   record.
3. Detrending and demeaning do not materially change the target amplitude and
   phase.
4. BIC is preferred over AIC for source-count selection because it penalizes
   extra weak components more strongly.
5. Sensor-layout coordinates are synthetic engineering assumptions for
   simulation only.
6. Neural residual learning is an extension, not a replacement for GLRT, BIC,
   ESPRIT and joint least squares.
7. Hilbert envelope analysis is used as a demodulation-based diagnostic
   cross-check, especially for impact or amplitude-modulated faults.
