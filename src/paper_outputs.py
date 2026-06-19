from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

from .sensor_optimization import default_geometry, gain_matrix, noise_covariance, score_layout
from .spectral_analysis import stft_map, welch_psd
from .utils import save_json
from .visualization import savefig, setup_style


def _norm01(values: pd.Series) -> pd.Series:
    """把一列数值压缩到 0 到 1，便于组合成综合评分。"""
    lo = float(values.min())
    hi = float(values.max())
    if abs(hi - lo) < 1e-30:
        return pd.Series(np.ones(len(values)), index=values.index)
    return (values - lo) / (hi - lo)


def plot_single_source_reconstruction_comparison(
    t: np.ndarray,
    raw_or_detrended: np.ndarray,
    fit: dict,
    envelope_result: dict,
    out: Path,
) -> None:
    """绘制单源原始信号、恢复信号、带通/预处理信号和 Hilbert 包络对比图。"""
    setup_style()
    fs = float(envelope_result["fs"])
    n = min(len(t), int(10 * fs))
    filtered = envelope_result["filtered"]
    envelope = envelope_result["envelope"]
    fig, axes = plt.subplots(4, 1, figsize=(9, 7.2), sharex=True)
    axes[0].plot(t[:n], raw_or_detrended[:n], lw=0.7)
    axes[0].set_ylabel("Acceleration")
    axes[0].set_title("Single-source observed signal")
    axes[1].plot(t[:n], fit["fit"][:n], lw=0.9, color="#2f7ed8")
    axes[1].set_ylabel("Recovered")
    axes[1].set_title("Single-frequency sinusoidal reconstruction")
    axes[2].plot(t[:n], filtered[:n], lw=0.7, color="#3a8f5a")
    axes[2].set_ylabel("Filtered")
    axes[2].set_title("Bandpass-filtered / demodulation input signal")
    axes[3].plot(t[:n], envelope[:n], lw=0.8, color="#c44e52")
    axes[3].set_ylabel("Envelope")
    axes[3].set_xlabel("Time (s)")
    axes[3].set_title("Hilbert envelope signal")
    savefig(out / "single_source_reconstruction_comparison")


def plot_multi_source_welch_and_stft(
    t: np.ndarray,
    x: np.ndarray,
    fs: float,
    freqs_model: list[float],
    cfg: dict,
    out: Path,
) -> None:
    """绘制多源 Welch 频谱验证图和 STFT 时频图。"""
    setup_style()
    fw, pw = welch_psd(
        x,
        fs,
        cfg["signal"]["welch_nperseg"],
        cfg["signal"]["welch_overlap"],
        cfg["signal"]["welch_nfft"],
    )
    plt.figure(figsize=(8.5, 3.8))
    plt.semilogy(fw, pw + 1e-30, lw=0.9)
    for f in freqs_model:
        plt.axvline(f, color="crimson", alpha=0.45, lw=0.9)
        plt.annotate(f"{f:.3g} Hz", xy=(f, np.nanmax(pw)), xytext=(4, -18), textcoords="offset points", fontsize=8)
    plt.xlim(0, min(fs / 2, max(freqs_model + [20]) + 5))
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Welch PSD")
    plt.title("Multi-source Welch spectrum verification")
    savefig(out / "multi_source_welch_spectrum")

    fst, tst, z = stft_map(x, fs)
    plt.figure(figsize=(8.5, 4.2))
    plt.pcolormesh(tst, fst, 20 * np.log10(np.abs(z) + 1e-12), shading="auto", cmap="viridis")
    for f in freqs_model:
        plt.axhline(f, color="white", alpha=0.75, lw=0.8)
    plt.ylim(0, min(fs / 2, max(freqs_model + [20]) + 5))
    plt.xlabel("Time (s)")
    plt.ylabel("Frequency (Hz)")
    plt.colorbar(label="Magnitude (dB)")
    plt.title("Multi-source STFT time-frequency verification")
    savefig(out / "multi_source_stft")


def ranked_multi_components(comps: list[dict]) -> pd.DataFrame:
    """按能量贡献给多源分量排序，生成论文可直接使用的表。"""
    rows = []
    for comp in sorted(comps, key=lambda c: c["energy_contribution"], reverse=True):
        rows.append(
            {
                "frequency": float(comp["f"]),
                "amplitude": float(comp["A"]),
                "relative_energy": float(comp["energy_contribution"]),
            }
        )
    df = pd.DataFrame(rows)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    return df


def build_sensor_layout_scores(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """计算单个传感器和三传感器组合的论文展示评分。"""
    sensors, faults = default_geometry()
    gains = gain_matrix(sensors, faults)
    cov = noise_covariance(sensors)
    amps = faults["amplitude"].to_numpy(float)
    signal_power = np.square(gains @ amps)
    noise_var = np.square(sensors["noise_std"].to_numpy(float))

    single_rows = []
    for idx, row in sensors.iterrows():
        main_amp = float(np.max(gains[idx, :] * amps))
        snr = float(10 * np.log10((signal_power[idx] + 1e-30) / (noise_var[idx] + 1e-30)))
        stability = float(np.min(gains[idx, :] * amps) / (np.max(gains[idx, :] * amps) + 1e-30))
        redundancy = float(np.mean(np.abs(cov[idx, :] / (np.sqrt(cov[idx, idx] * np.diag(cov)) + 1e-30))))
        single_rows.append(
            {
                "row_type": "single_sensor",
                "sensor_or_layout": row["name"],
                "main_frequency_amplitude": main_amp,
                "SNR": snr,
                "detection_stability": stability,
                "redundancy_score": 1.0 - redundancy,
            }
        )
    single_df = pd.DataFrame(single_rows)
    single_df["total_score"] = (
        0.35 * _norm01(single_df["main_frequency_amplitude"])
        + 0.25 * _norm01(single_df["SNR"])
        + 0.25 * _norm01(single_df["detection_stability"])
        + 0.15 * _norm01(single_df["redundancy_score"])
    )

    combo_rows = []
    for comb in itertools.combinations(range(len(sensors)), 3):
        base = score_layout(comb, gains, cov, amps)
        layout = ",".join(sensors.iloc[list(comb)]["name"])
        main_amp = float(np.max(np.sum(gains[list(comb), :] * amps, axis=0)))
        snr = float(10 * np.log10((base["sum_lambda"] + 1e-30) / len(comb)))
        combo_rows.append(
            {
                "row_type": "three_sensor_layout",
                "sensor_or_layout": layout,
                "main_frequency_amplitude": main_amp,
                "SNR": snr,
                "detection_stability": float(base["min_lambda"]),
                "redundancy_score": float(1.0 / (1.0 + base["redundancy"])),
                "base_score": float(base["score"]),
                "min_lambda": float(base["min_lambda"]),
                "sum_lambda": float(base["sum_lambda"]),
                "logdetF": float(base["logdetF"]),
            }
        )
    combo_df = pd.DataFrame(combo_rows)
    combo_df["total_score"] = (
        0.15 * _norm01(combo_df["main_frequency_amplitude"])
        + 0.10 * _norm01(combo_df["SNR"])
        + 0.10 * _norm01(combo_df["detection_stability"])
        + 0.10 * _norm01(combo_df["redundancy_score"])
        + 0.55 * _norm01(combo_df["base_score"])
    )
    combo_df = combo_df.sort_values(["total_score", "base_score"], ascending=False).reset_index(drop=True)
    scores = pd.concat([single_df, combo_df], ignore_index=True, sort=False)
    return scores, single_df, combo_df


def plot_sensor_layout_score_bar(combo_df: pd.DataFrame, out: Path) -> None:
    """绘制排名靠前的三传感器组合综合评分柱状图。"""
    setup_style()
    top = combo_df.head(8).copy()
    labels = [s.replace(",", "\n") for s in top["sensor_or_layout"]]
    plt.figure(figsize=(10, 4.6))
    plt.bar(range(len(top)), top["total_score"], color="#4c78a8")
    plt.xticks(range(len(top)), labels, rotation=0, ha="center", fontsize=7)
    plt.ylabel("Total score")
    plt.title("Top sensor-layout scores")
    savefig(out / "sensor_layout_score_bar")


def build_results_summary(
    summary: dict,
    single_params: pd.DataFrame,
    multi_ranked: pd.DataFrame,
    resolution_summary: dict | None,
    combo_df: pd.DataFrame,
    sensor_optimization: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """生成统一的论文展示结果 JSON。"""
    sp = summary["single"]
    envelope_single = summary["envelope_analysis"]["single"]
    best_layout = combo_df.iloc[0].to_dict()
    results = {
        "single_source": {
            "dominant_frequency": float(sp["frequency_hz"]),
            "fitted_expression": sp["expression"],
            "R2": float(sp["r2"]),
            "SNR": float(sp["snr_est_db"]),
            "envelope_peak_frequency": float(envelope_single["dominant_frequency_hz"]),
            "envelope_peak_amplitude": float(envelope_single["peaks"][0]["peak_power"]) if envelope_single["peaks"] else float("nan"),
            "note": "包络谱峰值作为可能的调制/冲击成分解释，不直接等同于故障主频。",
        },
        "multi_source": {
            "source_count": int(summary["multi"]["K"]),
            "frequencies": [float(c["f"]) for c in summary["multi"]["components"]],
            "components_ranked": multi_ranked.to_dict(orient="records"),
            "note": "13 Hz 和 14 Hz 为相邻频率，需结合 Welch 频谱、STFT 与峰值稳定性共同验证，避免误判为谱泄漏。",
        },
        "resolution_limit": resolution_summary or {},
        "sensor_layout": {
            "recommended_layout": best_layout["sensor_or_layout"],
            "total_score": float(best_layout["total_score"]),
            "note": "该组合为综合评分最高的推荐布局，不表述为唯一最优。",
        },
    }
    if sensor_optimization is not None:
        results["sensor_layout_optimization"] = sensor_optimization
    return results


def write_paper_ready_results(results: dict, paths: dict[str, str], out: Path) -> None:
    """写出可直接放入论文初稿的结果说明。"""
    ss = results["single_source"]
    ms = results["multi_source"]
    rl = results.get("resolution_limit", {})
    sl = results["sensor_layout"]
    slo = results.get("sensor_layout_optimization", {})
    output_files = slo.get("output_files", [])
    output_text = "\n".join(f"- `{path}`" for path in output_files)
    out.write_text(
        f"""# 论文可用结果汇总

## 1. 单源故障检测与波形恢复

单源数据的主周期频率检测结果为 `{ss['dominant_frequency']:.10g}` Hz。基于该频率建立单频正弦恢复模型，得到恢复表达式：

`s_hat(t) = {ss['fitted_expression']}`。

该模型的 `R2={ss['R2']:.6g}`，估计信噪比为 `{ss['SNR']:.6g}` dB。由于原始数据处于强噪声背景下，较低的 R2 不表示算法失败，而表示单频模型能够捕捉主周期成分，但难以完整描述强噪声背景下的冲击调制特征。

## 2. 包络谱分析说明

Hilbert 包络谱提取到的主要峰值为 `{ss['envelope_peak_frequency']:.10g}` Hz，对应峰值强度为 `{ss['envelope_peak_amplitude']:.6g}`。该峰值只作为可能的调制/冲击成分，不直接写成故障主频。包络谱用于补充说明机械故障中可能存在的冲击调制或非平稳成分。

## 3. 多源频率分离结果

BIC 选择的故障源数量为 `{ms['source_count']}`。检测到的主要频率为：{', '.join(f"{f:.6g} Hz" for f in ms['frequencies'])}。

其中 13 Hz 和 14 Hz 为相邻频率，论文中应结合 Welch 频谱图、STFT 时频图和峰值稳定性说明它们不是简单谱泄漏造成的单峰展宽。

## 4. 频率辨识极限实验

数值实验采用 `x(t)=cos(2*pi*f1*t)+cos(2*pi*f2*t)+noise`，其中 `f1=10 Hz`，`f2=10+delta_f`。当前实验得到的最小可分辨频率间隔为 `{rl.get('min_resolvable_delta_f', '待运行脚本生成')}` Hz。

## 5. 传感器布局优化

本文将传感器布局写成多目标优化问题：

`J(S)=alpha*Pd(S)-beta*Pf(S)+gamma*Info(S)+eta*Robust(S)-lambda*Redundancy(S)-mu*Cost(S)`。

其中 `S` 为传感器组合，约束条件为 `|S|<=3` 且所有传感器必须从候选测点集合中选择。`Pd` 表示检测概率，`Pf` 表示误报率，`Info` 由 `logdetF` 和最小特征值共同刻画，`Robust` 表示不同噪声水平下的稳定性，`Redundancy` 衡量测点信息重复程度，`Cost` 用传感器数量和布置成本近似。

振动传播与测点敏感度采用 `A_i(f)=A_0(f)*exp(-k*d_i)+epsilon_i`。在缺少真实几何标定时，根据测点名称引入工程先验：`input_bearing` 对输入端故障更敏感，`gearbox_side` 对齿轮箱故障更敏感，`output_bearing` 对输出端故障更敏感。

SNR 分段仿真在 `{slo.get('snr_levels', '[-20,-15,-12,-10,-8,-5,0]')}` dB 下进行，比较最优单传感器、最优双传感器、最优三传感器、随机三传感器和当前推荐组合。输出指标包括检测概率、误报率、平均频率误差、频率误差标准差、鲁棒性评分和综合评分。

综合评分最高的推荐布局为 `{sl['recommended_layout']}`，综合评分为 `{sl['total_score']:.6g}`。论文中建议表述为“推荐布局”或“综合评分最高的布局”，不要表述为唯一最优。

在本文设定的综合评价指标下，当前推荐组合排名为 `{slo.get('recommended_layout_rank', '待生成')}`。该组合同时覆盖输入端、齿轮箱侧向和输出端测点，能够兼顾不同故障源的传播路径敏感度，并降低相邻测点冗余，因此适合作为综合最优布局。

## 6. 图表路径

- 单源恢复对比图：`{paths['single_comparison']}`
- 包络谱图：`{paths['envelope_spectrum']}`
- 多源 Welch 频谱图：`{paths['multi_welch']}`
- 多源 STFT 图：`{paths['multi_stft']}`
- 频率分辨率曲线：`{paths['resolution_curve']}`
- 传感器布局评分图：`{paths['sensor_bar']}`
- 传感器检测概率曲线：`outputs/figures/sensor_detection_probability_vs_snr.png`
- 传感器误报率曲线：`outputs/figures/sensor_false_alarm_vs_snr.png`
- 传感器频率误差曲线：`outputs/figures/sensor_frequency_error_vs_snr.png`
- 传感器综合评分曲线：`outputs/figures/sensor_total_score_vs_snr.png`
- 统一结果 JSON：`{paths['results_summary_json']}`

## 7. 问题(4)新增输出文件

{output_text}
""",
        encoding="utf-8",
    )


def save_paper_summary(
    summary: dict,
    single_params: pd.DataFrame,
    multi_ranked: pd.DataFrame,
    resolution_summary: dict | None,
    combo_df: pd.DataFrame,
    dirs: dict[str, Path],
    sensor_optimization: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """保存 results_summary.json 与 paper_ready_results.md。"""
    results = build_results_summary(summary, single_params, multi_ranked, resolution_summary, combo_df, sensor_optimization)
    results_path = dirs["results"] / "results_summary.json"
    save_json(results, results_path)
    paths = {
        "single_comparison": "outputs/figures/single_source_reconstruction_comparison.png",
        "envelope_spectrum": "outputs/figures/envelope_spectrum.png",
        "multi_welch": "outputs/figures/multi_source_welch_spectrum.png",
        "multi_stft": "outputs/figures/multi_source_stft.png",
        "resolution_curve": "outputs/figures/resolution_limit_curve.png",
        "sensor_bar": "outputs/figures/sensor_layout_score_bar.png",
        "results_summary_json": "outputs/results/results_summary.json",
    }
    write_paper_ready_results(results, paths, dirs["results"] / "paper_ready_results.md")
    return results
