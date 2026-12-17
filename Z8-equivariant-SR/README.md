# Z=8 六极化费米子 Flow 与 PIMC 对照

完整研究叙述见 [RESEARCH_NOTE.md](RESEARCH_NOTE.md)。本 README 用于快速浏览结果，研究记录说明每个对照的起点、训练协议、参考数据和已知限制。

本目录记录二维谐振阱、六个同自旋电子、库仑强度 Z=8、beta=6 下，Flow 相对 PIMC 的逐步改进。重点展示 100 到 900 步的两层 O(2) 等变 Flow 固定 SR 训练，以及第 850、900 步检查点的径向结构。

## 主要结果

| 训练步数 | N(1<r<2) | 第二内侧电子在壳层的概率 | 峰区减谷区 dN/dr |
|---:|---:|---:|---:|
| 400 | 0.9456 | 44.45% | -0.0244 |
| 850 | 0.9224 ± 0.0152 | 42.77% ± 0.57% | +0.0627 ± 0.0277 |
| 900 | 0.9155 ± 0.0153 | 42.48% ± 0.58% | +0.0610 ± 0.0277 |
| PIMC | 0.8950 ± 0.0234 | 40.73% ± 0.97% | +0.0565 ± 0.0176 |

Flow 的第 850、900 步几何值来自本地对检查点生成的 4,096 个构型，分为 8 批，每批 512 个。基态 Slater 链每批运行 65,536 步。误差为批间标准误。统一坐标尺度由检查点训练历史最后 20 步的动能、阱势、库仑势估计。PIMC 径向曲线使用高阶 SC P=16 参考，几何统计使用 primitive M=56 参考。

PIMC 与 Flow 的总壳层计数和峰谷差在此评估精度下接近。第二内侧电子落在壳层的概率仍比 PIMC 高约 1.75 个百分点。归档中的训练历史记录到第 912 步，但打包的最后完整周期检查点为第 900 步；本仓库的几何评估只使用第 850 和 900 步检查点。

这不是自由能的独立复算。第 850、900 步的自由能数值仍是训练日志中的估计。Virial 几何比较也未用独立局部能量程序重算。这里的尺度校正使用训练过程能量分量，因此径向和几何结果用于检查结构趋势，不应替代完整的独立能量评估。

## 我们如何逐步改进模型

1. **先统一可信基准。** 对不同 Z 建立 PIMC 对照，检查切片数和统计误差，并确认 Z=0 的解析参考。此后只对通过收敛检查的 PIMC 量作比较。
2. **先处理优化误差。** 固定 Adam 和梯度裁剪导致 Virial 呼吸模振荡。改用 SR 与统一尺度校正后，整体尺度误差更可控，但壳层偏差仍在。
3. **检查现有邻居方向特征。** 在固定半径条件下，邻居朝向阱心的分量能区分最内侧和第二内侧电子。但把单一方向特征接入径向速度后，壳层峰谷没有显著改善，说明单粒子径向输入不足以表达壳层协同形变。
4. **比较惯量投影。** 对新增后段解除转动惯量投影没有改善壳层，因此保留投影作为后续架构对照的共同条件。
5. **加入两层标量–矢量等变速度场。** 新后段具有标量和二维矢量通道，层间传递邻居方向与角度关联，并以自动微分对新增场计算精确散度。与单层 shape_post 对照相比，第 100 步壳层电子数从约 1.032 降到 0.994，内峰区减谷区差从 -0.165 提高到 -0.103。
6. **延长 SR 训练并跟踪检查点。** 固定 SR 从 100 步延至 400 步后，壳层计数、第二内侧电子概率、峰谷差仍在改善。继续训练到第 850、900 步后，峰谷差转为正值并接近 PIMC。这个结果说明短训练步数会低估架构潜力，不能仅凭 100 步结论判定表达能力上限。

## 图表

- [第 850、900 步径向曲线与 PIMC](figures/radial_850_900_vs_pimc.png)
- [第 400、850、900 步壳层指标变化](figures/convergence_400_850_900.png)
- [训练自由能、Virial 与 SR 信任域](figures/training_loss_and_sr.png)
- [优化器与架构控制对照](figures/controlled_experiment_contrasts.png)
- [逐项几何数值与 PIMC 参考](results/geometry_checkpoints.csv)
- [优化器汇总](results/optimization_ab.csv)
- [控制实验差值](results/controlled_contrasts.csv)

### 径向分布

![第 850、900 步 Flow 与 PIMC 的径向分布](figures/radial_checkpoint_comparison.png)

### 训练与优化过程

![训练自由能、Virial 残差和 SR 信任域记录](figures/training_loss_and_sr.png)

### 架构和优化器对照

![Z=8 控制实验的壳层与峰谷配对差](figures/controlled_experiment_contrasts.png)

图中的 Flow 置信带表示 8 个批次之间的标准误。第 400 步的指标来自 200 到 400 步检查点配对评估表，原表没有可用于此汇总的 8 批边际误差，因此不画误差棒。

## 目录内容

- FermiFlow-code/：训练使用的速度场、SR、解析参考、PIMC 对照数据及许可证。
- checkpoint_epoch_0900.pkl：epoch 900 检查点。
- training.tsv 与 run.json：训练轨迹和运行元数据。
- geometry_epoch_0850_samples.npz、geometry_epoch_0900_samples.npz：本地几何评估构型。
- sample_geometry_local.py 与 summarize_saved_geometry.py：检查点几何评估及汇总代码。
- make_figures.py：用随包的训练记录、检查点样本和 PIMC 参考重画全部图。

重新生成图表需要 Python、NumPy 和 Matplotlib：

```text
python make_figures.py
```

重新采样第 900 步几何（需要 JAX 项目环境）：

```text
python sample_geometry_local.py --checkpoint checkpoint_epoch_0900.pkl --reference-dir FermiFlow-code/references --output geometry_epoch_0900.json
python summarize_saved_geometry.py
```
