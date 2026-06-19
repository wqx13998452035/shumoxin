from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .visualization import savefig, setup_style


def _plot_metric(df: pd.DataFrame, y: str, ylabel: str, title: str, path: Path) -> None:
    """画一张 SNR 变化时指标怎么变的图。"""
    setup_style()
    plt.figure(figsize=(8.5, 4.2))
    for strategy, group in df.groupby("strategy"):
        group = group.sort_values("SNR_dB")
        plt.plot(group["SNR_dB"], group[y], marker="o", lw=1.1, label=strategy)
    plt.xlabel("SNR (dB)")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend(fontsize=8)
    savefig(path)


def plot_sensor_snr_curves(df: pd.DataFrame, out_root: str | Path = "outputs") -> list[str]:
    """把传感器 SNR 实验的几张曲线存下来。"""
    out = Path(out_root) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    specs = [
        ("detection_probability", "Detection probability Pd", "Sensor detection probability vs SNR", "sensor_detection_probability_vs_snr"),
        ("false_alarm_probability", "False alarm probability Pf", "Sensor false alarm probability vs SNR", "sensor_false_alarm_vs_snr"),
        ("mean_frequency_error", "Mean frequency error (Hz)", "Sensor frequency error vs SNR", "sensor_frequency_error_vs_snr"),
        ("total_score", "Total score", "Sensor total score vs SNR", "sensor_total_score_vs_snr"),
    ]
    files = []
    for y, ylabel, title, name in specs:
        _plot_metric(df, y, ylabel, title, out / name)
        files.append(f"outputs/figures/{name}.png")
    return files
