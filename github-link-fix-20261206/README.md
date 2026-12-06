# FermiFlow N=6：ODE Flow 与 PIMC 对照研究

二维谐振阱中六个全极化费米子的有限温度变分计算。整理日期：**2026-12-06**。

本仓库归档当前模型设计、实际训练源码、参考与最终 checkpoint、主要结果及对比图，供研究讨论和复核。它是本地研究实现与实验记录，不是上游 FermiFlow 项目的官方发布。

**当前状态：Z=4→8 逐级训练已完成；Z=8 的能量和部分结构指标有所改善，但径向结构偏差仍在，尚不能断言已经达到表达能力上限或完全排除优化误差。**

## Flow 设计：给老师的阅读入口

**[打开完整 Flow 设计说明 → FLOW_DESIGN.md](FLOW_DESIGN.md)**

这份独立文档集中说明参考 Slater 态、524态概率、两段ODE、一体/二体/邻域/显式三体输入、网络宽深与参数量、对称性和形状投影约束，并区分已实现的设计与尚需验证的表达能力假设。

当前计算路径：**选择多体态 → 参考态坐标采样 → 主段径向与环境ODE → 三体形状ODE → 能量/熵估计 → 联合更新Flow与态概率**。

## 阅读导航

| 内容 | 入口 |
|---|---|
| 当前网络、输入特征、物理约束与待核查问题 | [Flow设计说明](FLOW_DESIGN.md) |
| 模块及关键函数 | [代码索引](github-upload-folders-20261206/docs/CODE_GUIDE.md) |
| 结果、图的适用范围与不确定性 | [结果说明](github-upload-folders-20261206/docs/RESULTS.md) |
| 依赖、校验、评估与重新训练 | [复现指南](github-upload-folders-20261206/docs/REPRODUCIBILITY.md) |
| 将本目录上传到自己的仓库 | [GitHub上传步骤](github-upload-folders-20261206/docs/UPLOAD_TO_GITHUB.md) |

## 物理体系与当前模型

```math
H=\sum_{i=1}^{6}\left(-\frac{1}{2}\nabla_i^2+\frac{1}{2}\lvert\mathbf{r}_i\rvert^2\right)+Z\sum_{i \lt j}\frac{1}{\lvert\mathbf{r}_i-\mathbf{r}_j\rvert},\qquad\beta=6.
```

- 固定 N=6、全极化，采用二维谐振子 Slater 参考基，共524个多体态。
- 跨态共享两段速度场ODE：主段包含一体、二体和邻域环境；后段包含显式三角形特征，并保持质心与内部总尺寸。
- 当前态概率使用可训练 **table**，与Flow联合优化；本轮未使用自回归概率网络。
- 所有MLP均为单隐藏层。Flow参数1232个，态概率logit524个，共1756个原始标量参数。
- 从已有Z=4、500步模型出发，在Z=5/6/7/8各新增500步；累计继承2500次更新。
- 训练目标为变分自由能，PIMC仅作独立对照，没有用于监督训练。

## 最新Z=8结果

统一最终Flow评估：主段RK4=16、后段8步，16批×2048份公共提案构型，含p/q修正及独立固定控制变量。±表示所列统计SE。

| 模型 | E | F | N(1<r<2) | 最大网格CDF差 |
|---|---:|---:|---:|---:|
| 历史径向ODE | 60.61174 ± 0.00447 | 60.54272 ± 0.00447 | 1.05995 ± 0.00635 | 1.95个百分点 |
| 历史shape 1000步 | 60.57893 ± 0.00471 | 60.50809 ± 0.00471 | 1.06729 ± 0.00649 | 2.21个百分点 |
| 本轮Z4→8逐级训练 | **60.55004 ± 0.00310** | **60.47464 ± 0.00310** | 1.02301 ± 0.00637 | 1.54个百分点 |
| PIMC有限切片参考 | 60.54293 ± 0.02561 | 未提供 | 0.88998 ± 0.01489 | — |

![Z8径向分布与CDF对比](github-upload-folders-20261206/figures/Z8_radial_and_CDF.png)

![Z8能量与区间计数](github-upload-folders-20261206/figures/Z8_energy_and_shell.png)

本轮相对历史径向ODE和shape模型的配对自由能差分别为−0.06808±0.00410和−0.03346±0.00400。历史模型的训练预算及可训练范围不同，因此不能把全部改善归因于热启动。

**能量接近不等于结构全面一致。** 最大CDF差下降，但分箱半L1从历史shape的3.29%变为本轮3.78%；误差在径向区间之间发生转移。PIMC为SC P16、32链接有限切片参考，尚未认证严格连续极限能量。完整限制见[结果说明](github-upload-folders-20261206/docs/RESULTS.md)。

## Z=0审查与原Z=0–7扫描

Z=0新增16条SC链、384万次生产sweep，比较2/4/6链接；能量与可分辨径向统计在本轮诊断精度下与理想费米子解析参考相容。[Z=0审查说明](github-upload-folders-20261206/results/Z0_audit_README.md)列出误差处理及范围。

![Z0到7历史扫描及Z0 PIMC审查](github-upload-folders-20261206/figures/Z0to7_with_Z0_PIMC.png)

**上图展示原先各Z独立500步扫描；Z6紫线为早期Z5→6、100步试验。它不是最新Z4→8逐级训练的中间结果。** 最新中间阶段另见[逐级汇总](github-upload-folders-20261206/results/ladder_summary.tsv)和[结构比较](github-upload-folders-20261206/results/intermediate_comparison.tsv)。Z=0审查也不能代替Z>0的相互作用传播与采样收敛检查。

## 目录

```text
.
├── README.md
├── FLOW_DESIGN.md                  完整Flow设计
├── requirements.txt
├── github-upload-folders-20261206/
│   ├── docs/                       代码、结果、复现和上传说明
│   ├── flow_code/                  自包含训练入口、源码与参考模型
│   ├── latest_Z8/                  最终模型、配置、训练表及源码快照
│   ├── figures/                    PNG与PDF结果图
│   ├── results/                    结果汇总及审查记录
│   ├── checks/                     参数审计、来源及整理校验
│   └── tools/verify_package.py     文件和Markdown结构校验
└── SHA256SUMS
```

保留`github-upload-folders-20261206/latest_Z8/code/`及Z4参考代码，是为了满足原训练程序的源码一致性检查。未附十万构型等大体积原始样本、完整PIMC逐链数据或编译缓存；本仓库可查看图与汇总、评估模型并重新运行训练，但不声称仅凭这些文件就能重建全部历史图的每个像素。

## 校验与复现入口

在仓库根目录运行：

```bash
python github-upload-folders-20261206/tools/verify_package.py
```

该检查无需JAX，也不会加载pickle或启动训练。GPU依赖与长任务指令见[复现指南](github-upload-folders-20261206/docs/REPRODUCIBILITY.md)。原始AutoDL记录中的绝对路径仅记录历史位置；正式训练入口根据当前目录解析文件。

## 来源与许可

研究背景参考[上游CoulombGas项目](https://github.com/fermiflow/CoulombGas)。第三方forward-Laplacian实现保留原版权头与[Apache-2.0许可证](github-upload-folders-20261206/flow_code/LICENSE.fwdlap)。其余来源及许可边界见[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。本次整理没有替整个研究仓库指定新许可证。
