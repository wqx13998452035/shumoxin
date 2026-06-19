# 论文可用结果汇总

## 1. 单源故障检测与波形恢复

单源数据的主周期频率检测结果为 `2.000001612` Hz。基于该频率建立单频正弦恢复模型，得到恢复表达式：

`s_hat(t) = 0.035190317 cos(2*pi*2.000001612*t +0.0027627983)`。

该模型的 `R2=0.0582941`，估计信噪比为 `-12.083` dB。由于原始数据处于强噪声背景下，较低的 R2 不表示算法失败，而表示单频模型能够捕捉主周期成分，但难以完整描述强噪声背景下的冲击调制特征。

## 2. 包络谱分析说明

Hilbert 包络谱提取到的主要峰值为 `2.224731445` Hz，对应峰值强度为 `0.00037476`。该峰值只作为可能的调制/冲击成分，不直接写成故障主频。包络谱用于补充说明机械故障中可能存在的冲击调制或非平稳成分。

## 3. 多源频率分离结果

BIC 选择的故障源数量为 `4`。检测到的主要频率为：4.00003 Hz, 7.99984 Hz, 13.0001 Hz, 14 Hz。

其中 13 Hz 和 14 Hz 为相邻频率，论文中应结合 Welch 频谱图、STFT 时频图和峰值稳定性说明它们不是简单谱泄漏造成的单峰展宽。

## 4. 频率辨识极限实验

数值实验采用 `x(t)=cos(2*pi*f1*t)+cos(2*pi*f2*t)+noise`，其中 `f1=10 Hz`，`f2=10+delta_f`。当前实验得到的最小可分辨频率间隔为 `0.05` Hz。

## 5. 传感器布局优化

本文将传感器布局写成多目标优化问题：

`J(S)=alpha*Pd(S)-beta*Pf(S)+gamma*Info(S)+eta*Robust(S)-lambda*Redundancy(S)-mu*Cost(S)`。

其中 `S` 为传感器组合，约束条件为 `|S|<=3` 且所有传感器必须从候选测点集合中选择。`Pd` 表示检测概率，`Pf` 表示误报率，`Info` 由 `logdetF` 和最小特征值共同刻画，`Robust` 表示不同噪声水平下的稳定性，`Redundancy` 衡量测点信息重复程度，`Cost` 用传感器数量和布置成本近似。

振动传播与测点敏感度采用 `A_i(f)=A_0(f)*exp(-k*d_i)+epsilon_i`。在缺少真实几何标定时，根据测点名称引入工程先验：`input_bearing` 对输入端故障更敏感，`gearbox_side` 对齿轮箱故障更敏感，`output_bearing` 对输出端故障更敏感。

SNR 分段仿真在 `[-20, -15, -12, -10, -8, -5, 0]` dB 下进行，比较最优单传感器、最优双传感器、最优三传感器、随机三传感器和当前推荐组合。输出指标包括检测概率、误报率、平均频率误差、频率误差标准差、鲁棒性评分和综合评分。

综合评分最高的推荐布局为 `S1_input_bearing,S3_gearbox_side,S4_output_bearing`，综合评分为 `0.961144`。论文中建议表述为“推荐布局”或“综合评分最高的布局”，不要表述为唯一最优。

在本文设定的综合评价指标下，当前推荐组合排名为 `1`。该组合同时覆盖输入端、齿轮箱侧向和输出端测点，能够兼顾不同故障源的传播路径敏感度，并降低相邻测点冗余，因此适合作为综合最优布局。

## 6. 图表路径

- 单源恢复对比图：`outputs/figures/single_source_reconstruction_comparison.png`
- 包络谱图：`outputs/figures/envelope_spectrum.png`
- 多源 Welch 频谱图：`outputs/figures/multi_source_welch_spectrum.png`
- 多源 STFT 图：`outputs/figures/multi_source_stft.png`
- 频率分辨率曲线：`outputs/figures/resolution_limit_curve.png`
- 传感器布局评分图：`outputs/figures/sensor_layout_score_bar.png`
- 传感器检测概率曲线：`outputs/figures/sensor_detection_probability_vs_snr.png`
- 传感器误报率曲线：`outputs/figures/sensor_false_alarm_vs_snr.png`
- 传感器频率误差曲线：`outputs/figures/sensor_frequency_error_vs_snr.png`
- 传感器综合评分曲线：`outputs/figures/sensor_total_score_vs_snr.png`
- 统一结果 JSON：`outputs/results/results_summary.json`

## 7. 问题(4)新增输出文件

- `outputs/tables/sensor_sensitivity_table.csv`
- `outputs/tables/sensor_combination_scores.csv`
- `outputs/tables/sensor_top10_layouts.csv`
- `outputs/tables/sensor_snr_experiment_results.csv`
- `outputs/figures/sensor_detection_probability_vs_snr.png`
- `outputs/figures/sensor_false_alarm_vs_snr.png`
- `outputs/figures/sensor_frequency_error_vs_snr.png`
- `outputs/figures/sensor_total_score_vs_snr.png`
