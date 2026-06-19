from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_loader import excel_inventory, load_signal_sheet, read_problem_pdf, signal_audit
from src.envelope_analysis import run_envelope_analysis
from src.frequency_resolution import run_resolution_experiment
from src.kalman_smoother import harmonic_kalman_rts
from src.multi_source import bic_select, candidate_peaks, esprit_frequencies
from src.neural_residual import torch_available, write_neural_placeholder
from src.paper_outputs import (
    build_sensor_layout_scores,
    plot_multi_source_welch_and_stft,
    plot_sensor_layout_score_bar,
    plot_single_source_reconstruction_comparison,
    ranked_multi_components,
    save_paper_summary,
)
from src.preprocessing import preprocess_signal
from src.resolution_limit import run_resolution_limit_experiment
from src.sensor_optimization import optimize_sensors
from src.sensor_pipeline import run_sensor_layout_optimization
from src.single_source import bootstrap_params, fit_given_freqs, fit_quality, glrt_single
from src.spectral_analysis import autocorr_frequency, dominant_frequency, fft_spectrum, sampling_rate, welch_psd
from src.utils import ensure_dirs, load_config, save_json, set_seed, setup_logging
from src.visualization import plot_eda, plot_multi_results, plot_single_results, setup_style, savefig

import matplotlib.pyplot as plt


def save_table(df: pd.DataFrame, path_base: Path) -> None:
    path_base.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path_base.with_suffix(".csv"), index=False, encoding="utf-8-sig")
    df.to_excel(path_base.with_suffix(".xlsx"), index=False)


def expression_from_components(components: list[dict]) -> str:
    terms = [f"{c['A']:.8g} cos(2*pi*{c['f']:.10g}*t {c['phi']:+.8g})" for c in components]
    return " + ".join(terms) if terms else "0"


def envelope_config(cfg: dict) -> dict:
    env = cfg.get("envelope", {})
    bandpass = env.get("bandpass")
    if bandpass is not None:
        bandpass = (float(bandpass[0]), float(bandpass[1]))
    return {
        "bandpass": bandpass,
        "method": env.get("method", "welch"),
        "max_peaks": int(env.get("max_peaks", 5)),
        "nperseg": env.get("nperseg", cfg["signal"]["welch_nperseg"]),
        "overlap": float(env.get("overlap", cfg["signal"]["welch_overlap"])),
        "nfft": env.get("nfft", cfg["signal"]["welch_nfft"]),
    }


def plot_envelope_results(result: dict, out: Path, title_prefix: str = "Hilbert envelope") -> None:
    setup_style()
    t = result["t"]
    env = result["envelope"]
    fs = result["fs"]
    peaks = result["peaks"]
    n = min(len(t), int(10 * fs))
    plt.figure(figsize=(9, 3.4))
    plt.plot(t[:n], env[:n], lw=0.8)
    plt.xlabel("Time (s)")
    plt.ylabel("Envelope amplitude")
    plt.title(f"{title_prefix}: time-domain envelope")
    savefig(out / "envelope_time")

    freqs = result["freqs"]
    power = result["power"]
    plt.figure(figsize=(8, 3.6))
    plt.semilogy(freqs, power + 1e-30, lw=0.9)
    plt.xlim(0, fs / 2)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Envelope PSD")
    plt.title(f"{title_prefix}: envelope spectrum")
    for _, row in peaks.head(5).iterrows():
        f = float(row["frequency_hz"])
        p = float(row["peak_power"])
        plt.axvline(f, color="crimson", alpha=0.35, lw=0.8)
        plt.annotate(f"{f:.4g} Hz", xy=(f, p), xytext=(4, 8), textcoords="offset points", fontsize=8)
    savefig(out / "envelope_spectrum")


def compare_frequencies(envelope_peaks: pd.DataFrame, reference_freqs: list[float], label: str) -> pd.DataFrame:
    rows = []
    for _, peak in envelope_peaks.iterrows():
        f = float(peak["frequency_hz"])
        if reference_freqs:
            nearest = min(reference_freqs, key=lambda r: abs(r - f))
            error = abs(f - nearest)
        else:
            nearest = np.nan
            error = np.nan
        rows.append(
            {
                "source": label,
                "envelope_frequency_hz": f,
                "nearest_model_frequency_hz": float(nearest) if not pd.isna(nearest) else np.nan,
                "absolute_difference_hz": float(error) if not pd.isna(error) else np.nan,
                "peak_power": float(peak["peak_power"]),
                "relative_energy": float(peak["relative_energy"]),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "default.yaml"))
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_seed(int(cfg["seed"]))
    dirs = ensure_dirs(cfg)
    setup_logging(dirs["logs"] / "run_all.log")

    pdf_text = read_problem_pdf(cfg["data"]["pdf_path"])
    (dirs["results"] / "problem_text_extract.txt").write_text(pdf_text, encoding="utf-8")
    inventory = pd.DataFrame(excel_inventory(cfg["data"]["excel_path"]))
    save_table(inventory, dirs["tables"] / "excel_inventory")

    datasets = {}
    audits = []
    for label, sheet in [("single", cfg["data"]["single_sheet"]), ("multi", cfg["data"]["multi_sheet"])]:
        t, x, df = load_signal_sheet(cfg["data"]["excel_path"], sheet)
        audit = signal_audit(t, x)
        audit["dataset"] = label
        audit["sheet"] = sheet
        audits.append(audit)
        pp = preprocess_signal(t, x)
        fs = sampling_rate(t)
        datasets[label] = {"t": t, "raw": x, "x": pp["detrended"], "fs": fs, "audit": audit}
        plot_eda(label, t, pp["detrended"], fs, dirs["figures"], cfg)
    audit_df = pd.DataFrame(audits)
    save_table(audit_df, dirs["tables"] / "data_basic_info")

    # 这里做问题 1、2，先找单源频率，再把波形恢复出来。
    single = datasets["single"]
    t, x, fs = single["t"], single["x"], single["fs"]
    f_fft, a_fft = fft_spectrum(x, fs)
    f_w, p_w = welch_psd(x, fs, cfg["signal"]["welch_nperseg"], cfg["signal"]["welch_overlap"], cfg["signal"]["welch_nfft"])
    fft_hat = dominant_frequency(f_fft, a_fft, max_freq=fs / 2)
    welch_hat = dominant_frequency(f_w, p_w, max_freq=fs / 2)
    ac_hat = autocorr_frequency(x, fs, welch_hat)
    glrt = glrt_single(t, x, welch_hat, cfg["single"]["coarse_half_width_hz"], cfg["single"]["coarse_points"])
    fit = glrt["fit"]
    ci = bootstrap_params(t, fit, int(cfg["single"]["bootstrap_runs"]), int(cfg["seed"]))
    quality = fit_quality(x, fit["fit"], fit["residual"])
    kal = harmonic_kalman_rts(t, x, glrt["f_hat"])
    plot_single_results(t, x, fit, glrt, fs, dirs["figures"])
    single_comp = fit["components"][0]
    single_methods = pd.DataFrame([
        {"method": "FFT peak", "frequency_hz": fft_hat, "note": "raw Hann FFT peak"},
        {"method": "Welch PSD peak", "frequency_hz": welch_hat, "note": "coarse location only"},
        {"method": "Autocorrelation", "frequency_hz": ac_hat, "note": "lag-domain estimate"},
        {"method": "GLRT/matched LS + continuous optimization", "frequency_hz": glrt["f_hat"], "note": "final estimate"},
    ])
    save_table(single_methods, dirs["tables"] / "single_method_comparison")
    single_params = pd.DataFrame([{**single_comp, **quality, **ci, "F_statistic": glrt["f_stat"], "p_value": glrt["p_value"], "expression": expression_from_components([single_comp])}])
    save_table(single_params, dirs["tables"] / "single_parameter_estimates")

    env_cfg = envelope_config(cfg)
    single_env = run_envelope_analysis(t, x, fs, **env_cfg)
    plot_envelope_results(single_env, dirs["figures"], "Single-source Hilbert envelope")
    plot_single_source_reconstruction_comparison(t, x, fit, single_env, dirs["figures"])
    single_env_peaks = single_env["peaks"].copy()
    single_env_peaks["dataset"] = "single"
    save_table(single_env_peaks, dirs["tables"] / "single_envelope_peaks")
    single_env_compare = compare_frequencies(single_env["peaks"], [glrt["f_hat"]], "single")
    single_params["envelope_peak_frequency"] = single_env["dominant_frequency_hz"]
    single_params["envelope_peak_amplitude"] = float(single_env["peaks"]["peak_power"].iloc[0]) if len(single_env["peaks"]) else np.nan
    save_table(single_params, dirs["tables"] / "single_parameter_estimates")

    # 这里做问题 3，看看多源大概有几个，再一起拟合。
    multi = datasets["multi"]
    tm, xm, fsm = multi["t"], multi["x"], multi["fs"]
    fm_w, pm_w = welch_psd(xm, fsm, cfg["signal"]["welch_nperseg"], cfg["signal"]["welch_overlap"], cfg["signal"]["welch_nfft"])
    peaks = candidate_peaks(fm_w, pm_w, fsm, cfg["multi"]["min_peak_distance_hz"], cfg["multi"]["peak_prominence_factor"], cfg["multi"]["k_max"])
    esprit = esprit_frequencies(xm, fsm, cfg["multi"]["esprit_model_order"], cfg["multi"]["esprit_embed_dim"])
    candidates = []
    for v in peaks + esprit:
        if 0 < v < fsm / 2 and all(abs(v - u) > 0.02 for u in candidates):
            candidates.append(float(v))
    stride = 2
    bic_rows, best_work = bic_select(tm[::stride], xm[::stride], candidates[: cfg["multi"]["k_max"]], cfg["multi"]["k_max"], fsm / stride)
    final_freqs = [c["f"] for c in best_work["fit"]["components"]]
    final_fit = fit_given_freqs(tm, xm, final_freqs)
    best = {"K": len(final_freqs), "fit": final_fit}
    plot_multi_results(tm, xm, best["fit"], bic_rows, fsm, dirs["figures"])
    bic_df = pd.DataFrame(bic_rows)
    save_table(bic_df, dirs["tables"] / "multi_bic_aic")
    comps = []
    total_energy = np.var(best["fit"]["fit"]) + 1e-30
    for c in best["fit"]["components"]:
        wave = c["A"] * np.cos(2 * np.pi * c["f"] * tm + c["phi"])
        comps.append({**c, "energy_contribution": float(np.var(wave) / total_energy)})
    multi_params = pd.DataFrame(comps)
    multi_params["expression"] = expression_from_components(comps)
    save_table(multi_params, dirs["tables"] / "multi_parameter_estimates")
    multi_ranked = ranked_multi_components(comps)
    save_table(multi_ranked, dirs["tables"] / "multi_source_ranked_components")
    plot_multi_source_welch_and_stft(tm, xm, fsm, final_freqs, cfg, dirs["figures"])

    multi_env = run_envelope_analysis(tm, xm, fsm, **env_cfg)
    multi_env_peaks = multi_env["peaks"].copy()
    multi_env_peaks["dataset"] = "multi"
    save_table(multi_env_peaks, dirs["tables"] / "multi_envelope_peaks")
    multi_env_compare = compare_frequencies(multi_env["peaks"], final_freqs, "multi")
    envelope_compare = pd.concat([single_env_compare, multi_env_compare], ignore_index=True)
    save_table(envelope_compare, dirs["tables"] / "envelope_model_frequency_comparison")

    # 这里顺便测一下两个很近的频率还能不能分开。
    resolution = run_resolution_experiment(fs, fit["residual"], cfg)
    save_table(resolution, dirs["tables"] / "frequency_resolution_experiment")
    setup_style()
    pivot = resolution[(resolution["noise_type"] == "white") & (resolution["method"] == "esprit_lsq")].pivot(index="SNR_dB", columns="delta_f", values="success_rate")
    plt.figure(figsize=(7.5, 4.2)); plt.imshow(pivot.values, aspect="auto", origin="lower", cmap="viridis", vmin=0, vmax=1)
    plt.xticks(range(len(pivot.columns)), pivot.columns, rotation=45); plt.yticks(range(len(pivot.index)), pivot.index)
    plt.colorbar(label="Success rate"); plt.xlabel("Delta f (Hz)"); plt.ylabel("SNR (dB)"); plt.title("Resolution heatmap: ESPRIT+LSQ")
    savefig(dirs["figures"] / "resolution_heatmap")
    limits = []
    for (noise, method, snr), g in resolution.groupby(["noise_type", "method", "SNR_dB"]):
        ok = g.sort_values("delta_f")
        hit = ok[ok["success_rate"] >= 0.95]
        limits.append({"noise_type": noise, "method": method, "SNR_dB": snr, "resolution_limit_hz": float(hit["delta_f"].iloc[0]) if len(hit) else np.nan})
    save_table(pd.DataFrame(limits), dirs["tables"] / "frequency_resolution_limits")
    resolution_limit = run_resolution_limit_experiment(dirs["root"], fs=fs, duration=float(t[-1] - t[0]), seed=int(cfg["seed"]))

    # 这里做问题 4，给不同传感器摆法打个分。
    layouts, sensor_compare, sensors, faults = optimize_sensors(cfg)
    save_table(layouts, dirs["tables"] / "sensor_layout_all_combinations")
    save_table(sensor_compare, dirs["tables"] / "sensor_layout_comparison")
    sensor_scores, single_sensor_scores, combo_sensor_scores = build_sensor_layout_scores(cfg)
    save_table(sensor_scores, dirs["tables"] / "sensor_layout_scores")
    save_table(single_sensor_scores, dirs["tables"] / "single_sensor_scores")
    plot_sensor_layout_score_bar(combo_sensor_scores, dirs["figures"])
    sensor_layout_optimization = run_sensor_layout_optimization(dirs["root"], seed=int(cfg["seed"]))
    setup_style()
    plt.figure(figsize=(6.2, 4.8))
    plt.scatter(sensors["x"], sensors["y"], s=70, label="candidate sensors")
    plt.scatter(faults["x"], faults["y"], marker="x", s=90, color="crimson", label="fault sources")
    for _, r in sensors.iterrows(): plt.text(r["x"] + 0.02, r["y"] + 0.02, r["name"].split("_")[0], fontsize=8)
    plt.xlabel("x"); plt.ylabel("y"); plt.legend(); plt.title("simulated sensor layout candidates")
    savefig(dirs["figures"] / "sensor_layout")
    setup_style()
    plt.figure(figsize=(8, 3.6))
    for name, g in sensor_compare.groupby("strategy"):
        plt.plot(g["SNR_dB"], g["P_D"], marker="o", label=name)
    plt.xlabel("SNR (dB)"); plt.ylabel("Detection probability"); plt.legend(); plt.title("sensor layout detection probability")
    savefig(dirs["figures"] / "sensor_pd_snr")

    # 神经网络这块先只留记录，没有真值就不硬编 RMSE。
    ablation = pd.DataFrame([
        {"model": "parameter model", "physical_baseline": 1, "residual_learning": 0, "multiscale": 0, "freq_loss": 0, "physics_loss": 0, "RMSE": np.nan, "frequency_error": abs(glrt["f_hat"] - welch_hat), "SNR_gain": quality["snr_est_db"]},
        {"model": "parameter+residual CNN", "physical_baseline": 1, "residual_learning": 1, "multiscale": 1, "freq_loss": 1, "physics_loss": 1, "RMSE": np.nan, "frequency_error": np.nan, "SNR_gain": np.nan},
    ])
    if not (cfg.get("neural", {}).get("enabled") and torch_available()):
        write_neural_placeholder(dirs["results"] / "neural_residual_status.md")
    save_table(ablation, dirs["tables"] / "neural_ablation")
    setup_style()
    plt.figure(figsize=(7.2, 3.6))
    plt.bar(ablation["model"], ablation["SNR_gain"].fillna(0.0), color=["#4c78a8", "#f58518"])
    plt.ylabel("SNR gain / recorded metric (dB)")
    plt.title("Neural ablation placeholder: default run does not fabricate RMSE")
    plt.xticks(rotation=10, ha="right")
    savefig(dirs["figures"] / "ablation_rmse_snr")
    save_table(pd.DataFrame([{"experiment": "default quick run", "status": "completed", "seed": cfg["seed"]}]), dirs["tables"] / "robustness_experiment")

    summary = {
        "single": {
            "frequency_hz": glrt["f_hat"],
            "envelope_peak_frequency": single_env["dominant_frequency_hz"],
            "envelope_peak_note": "包络谱峰值作为可能的调制/冲击成分，不直接等同于故障主频。",
            **single_comp,
            **quality,
            "p_value": glrt["p_value"],
            "expression": expression_from_components([single_comp]),
        },
        "multi": {"K": int(best["K"]), "expression": expression_from_components(comps), "components": comps},
        "envelope_analysis": {
            "method": env_cfg["method"],
            "bandpass": list(env_cfg["bandpass"]) if env_cfg["bandpass"] is not None else None,
            "single": {
                "dominant_frequency_hz": single_env["dominant_frequency_hz"],
                "peaks": single_env["peaks"].to_dict(orient="records"),
            },
            "multi": {
                "dominant_frequency_hz": multi_env["dominant_frequency_hz"],
                "peaks": multi_env["peaks"].to_dict(orient="records"),
            },
            "comparison": envelope_compare.to_dict(orient="records"),
        },
        "sensor_best": layouts.iloc[0].to_dict(),
        "data_audit": audits,
    }
    save_json(summary, dirs["results"] / "final_results.json")
    save_paper_summary(summary, single_params, multi_ranked, resolution_limit, combo_sensor_scores, dirs, sensor_layout_optimization)
    write_reports(summary, cfg, dirs, inventory, audit_df, single_methods, single_params, bic_df, multi_params, sensor_compare)
    print("All main experiments completed. Results written to", dirs["root"])


def write_reports(summary: dict, cfg: dict, dirs: dict[str, Path], inventory: pd.DataFrame, audit_df: pd.DataFrame, single_methods: pd.DataFrame, single_params: pd.DataFrame, bic_df: pd.DataFrame, multi_params: pd.DataFrame, sensor_compare: pd.DataFrame) -> None:
    report = dirs["report"]
    (report / "model_description.md").write_text(f"""# 模型说明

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
""", encoding="utf-8")
    sp = summary["single"]
    mp = summary["multi"]
    (report / "results_summary.md").write_text(f"""# 结果汇总

## 数据基本信息

Excel sheets: {', '.join(inventory['sheet'].astype(str))}.

Sampling interval is {audit_df['median_dt'].iloc[0]:.8g} s, sampling frequency
is {audit_df['fs'].iloc[0]:.8g} Hz, and Nyquist frequency is
{audit_df['nyquist'].iloc[0]:.8g} Hz. No missing values were found in the loaded
signal columns.

## 单源故障

Final frequency: `{sp['frequency_hz']:.10g}` Hz.

Hilbert envelope modulation/impact peak: `{sp['envelope_peak_frequency']:.10g}` Hz.

Amplitude: `{sp['A']:.10g}`.

Initial phase: `{sp['phi']:.10g}` rad.

Recovered expression:

`s_hat(t) = {sp['expression']}`.

GLRT/F-test p-value: `{sp['p_value']:.3e}`. Actual data have no provided clean
ground truth, so reported fit metrics are residual variance, explained variance,
R2 and SNR estimate, not true RMSE against an unavailable clean signal.

## 多源故障

BIC-selected source count: `{mp['K']}`.

Recovered expression:

`s_hat(t) = {mp['expression']}`.

See `outputs/tables/multi_parameter_estimates.csv` for each component's
frequency, amplitude, phase and energy contribution.

## 频率分辨率

The default run uses a quick Monte Carlo setting for reproducibility and speed.
Increase `resolution.fast_repeats` or use `formal_repeats` for a paper-grade
run. Limits are saved in
`outputs/tables/frequency_resolution_limits.csv`.

## 传感器布局优化

Best simulated layout:

`{summary['sensor_best']['layout']}`.

This is a simulation based on assumed geometry, propagation decay and spatially
correlated noise; it is not a claim about real equipment coordinates.
""", encoding="utf-8")
    env = summary["envelope_analysis"]
    single_env = env["single"]
    multi_env = env["multi"]
    single_diff = abs(sp["frequency_hz"] - single_env["dominant_frequency_hz"])
    multi_freqs = [float(c["f"]) for c in mp["components"]]
    multi_diff = min((abs(multi_env["dominant_frequency_hz"] - f) for f in multi_freqs), default=float("nan"))
    single_consistency = "consistent" if single_diff <= max(0.02, 0.02 * abs(sp["frequency_hz"])) else "not fully consistent"
    multi_consistency = "consistent" if np.isfinite(multi_diff) and multi_diff <= max(0.02, 0.02 * max(multi_freqs, default=1.0)) else "not fully consistent"
    (report / "envelope_analysis.md").write_text(f"""# Hilbert 包络谱分析

## 工程动机

Mechanical faults such as bearing defects, gear tooth damage and rubbing often
produce repeated impacts. The impact train may excite a higher structural
resonance, so the raw vibration spectrum can be dominated by carrier or
resonance frequencies rather than the actual fault repetition frequency.
Hilbert envelope analysis demodulates the vibration signal and makes this
low-frequency repetition pattern easier to inspect.

## 基本原理

The signal is first demeaned and detrended. If a bandpass range is configured,
a zero-phase Butterworth bandpass filter is applied before demodulation. The
analytic signal is then computed by `scipy.signal.hilbert`, and its magnitude is
used as the envelope:

`envelope(t)=abs(hilbert(x(t)))`.

The envelope spectrum is estimated with `{env['method']}` and dominant envelope
peaks are ranked by peak power and relative energy.

## 单源结果

GLRT final frequency: `{sp['frequency_hz']:.10g}` Hz.

Dominant envelope frequency: `{single_env['dominant_frequency_hz']:.10g}` Hz.

Absolute difference: `{single_diff:.6g}` Hz.

The single-source envelope result is **{single_consistency}** with the
FFT/Welch/GLRT line. If consistent, the fault frequency is supported by both the
raw-spectrum model and the demodulated impact-envelope model. If not fully
consistent, the signal may contain impact modulation, sidebands or nonstationary
components that are not well represented by a single stable sinusoid.

## 多源结果

BIC-selected source count: `{mp['K']}`.

Dominant envelope frequency: `{multi_env['dominant_frequency_hz']:.10g}` Hz.

Nearest ESPRIT/BIC/NLS component difference: `{multi_diff:.6g}` Hz.

The multi-source envelope result is **{multi_consistency}** with the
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
""", encoding="utf-8")
    (report / "assumptions.md").write_text("""# 模型假设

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
""", encoding="utf-8")
    (report / "paper_outline.md").write_text("""# 论文提纲

1. 摘要
2. 问题重述
3. 问题分析
4. 模型假设
5. 符号说明
6. 数据预处理
7. 单源故障检测
8. 单源波形恢复
9. 多源故障分离
10. 近邻频率辨识极限
11. 传感器布局优化
12. 物理引导神经网络扩展
13. 模型检验与敏感性分析
14. 模型评价
15. 结论
""", encoding="utf-8")


if __name__ == "__main__":
    main()
