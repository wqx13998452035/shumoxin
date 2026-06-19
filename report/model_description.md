# Model Description

The project models vibration observations as

`x(t)=c+sum_i A_i cos(2*pi*f_i*t+phi_i)+n(t)`.

The main line is statistical signal processing: Welch PSD is used only for
coarse localization; GLRT/matched least squares and continuous frequency
optimization give the final single-source frequency; BIC selects the number of
multi-source components; ESPRIT provides close-frequency initial values; and
variable-projection nonlinear least squares jointly refines all frequencies.

No explicit matrix inverse is used. Linear subproblems are solved by
`numpy.linalg.lstsq`, and the outer frequency problem is optimized separately.

The neural module is a post-hoc residual correction extension. It is disabled in
the default quick configuration unless PyTorch is installed and
`neural.enabled=true`.
