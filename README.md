# FermiFlow N=6：ODE Flow 与 PIMC 对照研究

本项目比较二维谐振阱中六个同自旋电子的 ODE Flow 与 PIMC 参考结果。

## 最新实验 · 近似等参数的架构与优化器对照

种子 81213 的 9 组训练和 18 次检查点评估已完成。主要结构指标为半径 1 到 2 区间的平均电子数（PIMC 约 0.8950）和内峰减谷区的径向密度差（PIMC 约 +0.0565）。第 200 步，固定 SR 下把旧三体后段从 80 个参数加宽到 330 个，尺度校正后的壳层数只变化 −0.00024 ± 0.00061。使用近似相同的参数量，两轮纯标量消息的壳层数为 0.9936，一轮矢量为 1.0095，两轮矢量为 0.9744。两轮相对一轮降低壳层数 0.03503 ± 0.00132，提高内峰减谷差 0.05514 ± 0.00655。

架构收益也取决于优化策略。宽三体换成两轮矢量后段，固定 SR 下壳层数下降 0.04083，退火 Adam 下下降 0.00146。两种下降幅度的配对差为 0.03937 ± 0.00206。误差为同一训练种子的留出批次配对标准误。第二个种子的复现性待评估。[九组结果、径向图、训练曲线与配对数据](Z8-controls/seed81213/README.md)

![固定 SR 的架构对照与 PIMC 壳层参考](Z8-controls/seed81213/architecture_and_shell.png)

### 本轮对照设置

此前的两层等变模型和单层投影后段对照同时改变了后段参数量、网络深度和矢量通道，不能单独确定哪项设计带来改善。本轮从同一个旧架构 SR 检查点开始，新增后段零输出初始化，旧流、新后段和 524 个态占据参数共同训练。默认计划为 9 组配置、2 个配对种子，共 18 次训练。每组训练 200 步，在第 100 和 200 步独立评估，每 50 步保存检查点。

| 对照 | 固定条件与待检验因素 |
|---|---|
| `shape80_sr` vs. `shape330_sr` | 同一旧三体标量后段，检查宽度和参数量从 80 增至 330 的作用 |
| `shape330_sr` vs. `scalar333_sr` vs. `vector330_sr` | 约 330 个新增参数下，比较旧三体特征、两轮纯标量消息、两轮标量–矢量消息 |
| `vector327_sr` vs. `vector330_sr` | 参数量近似匹配，比较一轮与两轮标量–矢量消息设计 |
| `shape330_adam_cos` vs. `shape330_sr`，以及 `vector330_adam_cos` vs. `vector330_sr` | 固定架构比较余弦退火 Adam 与 SR |
| `vector330_adam_fixed` vs. `vector330_adam_cos` | 固定架构、Adam 优化器下单独比较学习率退火 |
| `vector330_sr` vs. `vector330_sr_cos` | 固定架构、SR 优化器下比较 flow 信任域半径退火 |

近似等参数组新增后段参数量为 327–333。各配置共用旧流的 1232 个参数和 524 个占据参数。SR 与 Adam 对照会同时改变 flow 和占据参数的优化方法，因此估计的是联合优化方案差异。每组 200 步是相同更新预算下的筛选，不能据此直接判定架构收敛上限；第 100 到 200 步仍持续改善的组，后续需在匹配的更长预算下比较。

优化器比较中，固定 SR 的 flow 与占据块度规步长平方上限均为 $10^{-4}$。`vector330_sr_cos` 将 flow 信任域半径降至初值的 0.2 倍；Adam 退火组把 flow 学习率从 $10^{-3}$ 余弦降至 $5\times10^{-5}$，占据参数学习率保持 $10^{-3}$。

## 早期 Z=8 对照与模型设计

表中第一行对应本轮种子 81213 的 `vector330_sr` 和 `shape80_sr` 在第 100 步的比较，两次汇总得到相同的壳层差和峰谷差。单一朝内特征和解除旧后段惯量投影是早期独有的两组对照。早期 SR 与 Adam 对照使用共同的原架构，早期 SR 退火从第 100 步才开始。本轮在指定新增后段上比较优化器，并从共同起点运行 200 步。

### 早期实验的配对结果

壳层数是每个构型中落在区间 1<r<2 的平均电子数，PIMC 参考约为 0.895。内峰减谷差是区间 [0.6,0.9) 与 [1.2,1.5) 的平均径向密度 dN/dr 之差。下表取整体尺度校正后的配对差，符号为实验组减对照组，± 为评估批次的配对标准误。

| 实验组与对照组 | 固定条件 | 壳层数差 | 内峰减谷差的变化 |
|---|---|---:|---:|
| 两层等变后段 vs. 单层投影后段 | 同起点、同 SR、100 步 | −0.03790 ± 0.00111 | +0.06144 ± 0.01423 |
| 加单一朝内方向特征 vs. 投影对照 | 同起点、同 SR、100 步 | +0.00085 ± 0.00071 | +0.00366 ± 0.00474 |
| 解除惯量投影 vs. 保留投影 | 同起点、同 SR、100 步 | +0.00372 ± 0.00108 | +0.00122 ± 0.00488 |
| 分块 SR vs. 余弦退火 Adam | 同一原架构与起点、100 步 | −0.01300 ± 0.00329 | +0.02645 ± 0.00441 |
| 退火 SR vs. 固定 SR | 同一等变模型，从第 100 步续训至 200 步 | +0.00787 ± 0.00131 | −0.00488 ± 0.00290 |

原架构优化器对照的峰谷差由归档评估坐标补算。沿用各组原有的尺度因子，对留出批次 8–15 逐批计算上述两个区间的密度差，再按批次配对。退火 Adam 和 SR 的平均峰谷差分别为 −0.21301 和 −0.18656。

SR 在原架构上也降低了自由能（−0.02471 ± 0.00278）。等变模型上，收紧 SR 信任域使第 151–200 步的 Virial 残差标准差从 0.271 降至 0.140，而固定 SR 得到了更接近 PIMC 的壳层数。各行回答不同的对照问题，不能相加为贡献百分比。架构实验同时改变了深度、矢量通道和后段参数量（80 → 330），现有误差棒也只包含评估采样误差。[配对差值](Z8-equivariant-SR/results/controlled_contrasts.csv) · [优化器原始汇总](Z8-equivariant-SR/results/optimization_ab.csv)

### 速度场怎样表达内外壳的协同位移？

在一个内侧、五个外侧电子的典型构型中，内侧电子周围的邻居方向容易相互抵消，外侧电子的邻居方向则往往集中在一侧。两轮 `vector330` 的第一层对每个有序电子对 `(i,j)` 读取五个标量。去质心坐标和粒子间距定义为：

$$
q_i=x_i-\bar{x},
\qquad
r_{ij}=\lVert q_j-q_i\rVert.
$$

两个半径特征定义为：

$$
\rho_i=\frac{\lVert q_i\rVert^2}{9+\lVert q_i\rVert^2},
\qquad
\rho_j=\frac{\lVert q_j\rVert^2}{9+\lVert q_j\rVert^2},
$$

间距特征和距离高斯特征定义为：

$$
s_{ij}=\frac{r_{ij}^2}{9+r_{ij}^2},
\qquad
g_{ij}=\exp\left(-\frac{r_{ij}^2}{18}\right).
$$

第五个输入是当前 ODE 时间 `t`。

将它们组成输入向量：

$$
z_{ij}=[\rho_i,\rho_j,s_{ij},g_{ij},t]\in\mathbb{R}^5.
$$

两轮 `vector330` 的第一层 MLP 隐藏宽度为 6，输出宽度为 9：

$$
\begin{aligned}
h_{ij} &= \tanh(z_{ij}W_1+b_1),\\
m_{ij} &= \tanh(h_{ij}W_2),\\
W_1 &\in \mathbb{R}^{5\times6},\\
b_1 &\in \mathbb{R}^{6},\\
W_2 &\in \mathbb{R}^{6\times9}.
\end{aligned}
$$

输出的前 6 个分量是标量消息，后 3 个分量是方向权重。方向通道编号为 `c=1,2,3`：

$$
a_{ijc}=m_{ij,6+c}.
$$

这些权重可以为正或负。每个权重乘以平滑的相对方向，再对电子 `i` 的所有邻居求和：

$$
d_{ij}=
\frac{q_j-q_i}
{\sqrt{9+\lVert q_j-q_i\rVert^2}},
\qquad
v_{ic}^{(1)}=
\frac{1}{N-1}\sum_{j\ne i}a_{ijc}d_{ij}.
$$

因此，每个电子汇总邻居贡献后得到 6 个标量环境分量和 3 个二维环境向量。第一层的 `a_ijc` 只读取这一对电子的五个输入，第三个电子不会直接改变这对电子的第一层权重。其他电子会通过各自方向贡献进入求和结果 `v_i^(1)`，第二层再读取汇总后的环境表示。单轮 `vector327` 的第一层仍输入 5 个标量、输出 9 个分量，隐藏宽度为 21。

第二层使用两侧电子的标量环境、粒子间距和环境方向关系。用到的旋转与镜像不变量包括：

$$
v_{ic}^{(1)}\cdot v_{jc}^{(1)},
\qquad
d_{ij}\cdot v_{ic}^{(1)},
\qquad
d_{ij}\cdot v_{jc}^{(1)}.
$$

网络根据这些不变量和标量环境生成权重 `b_ijc`、`g_ijc`，再更新向量环境：

$$
v_{ic}^{(2)}=
v_{ic}^{(1)}+
\frac{1}{N-1}\sum_{j\ne i}
\left(
b_{ijc}d_{ij}+g_{ijc}v_{jc}^{(1)}
\right).
$$

最后一项把邻居自身的环境方向纳入电子 `i` 的表示。因此，即使电子对 `(i,j)` 间距相同，周围其他电子仍可能通过改变两侧汇总的环境向量，影响第二层消息和最终速度。

读出层将径向位移与环境向量组合，减去所有电子速度的平均值，得到原始速度 `u_i`。新增后段的 ODE 为：

$$
I=\sum_k\lVert q_k\rVert^2,
\qquad
\dot{x}_i=
\frac{Iu_i-q_i\sum_k q_k\cdot u_k}{I+1}.
$$

连续时间下，质心速度为零，内部惯量不变：

$$
\sum_i\dot{x}_i=0,
\qquad
\frac{dI}{dt}=0.
$$

单个电子仍可向内或向外移动，只要电子间位移相互补偿。新增后段可以调整壳层形状，同时保持整体尺寸。初始读出权重为零，因此新增后段从恒等映射开始学习。新速度场的散度由 JAX 自动微分计算完整的 12×12 坐标雅可比矩阵的迹。[速度场源码](Z8-equivariant-SR/FermiFlow-code/equivariant_field.py)

### SR 怎样选择一步更新？

随机重构（stochastic reconfiguration，SR）根据波函数对参数变化的敏感度调整自由能下降方向。令 `O_a` 表示对数振幅对参数 `theta_a` 的导数：

$$
O_a=\frac{\partial\log|\psi(x,s)|}{\partial\theta_a},
$$

其中 `s` 是离散参考态。代码用重要性加权样本估计 Flow 参数块的协方差，并用类别分布的 Fisher 矩阵处理态占据参数：

$$
G_{\mathrm{flow}}=
\langle OO^\top\rangle_w-
\langle O\rangle_w\langle O\rangle_w^\top,
\qquad
G_{\mathrm{occ}}=\mathrm{diag}(p)-pp^\top.
$$

对每个参数块加入阻尼，得到矩阵 `H`，再计算下降方向和原始更新：

$$
H=G+\lambda I,
\qquad
d=-\eta H^{-1}\nabla F.
$$

SR 将更新在该度规下的平方长度限制在上限 `epsilon` 内：

$$
\Delta\theta=
d\min\left(
1,
\sqrt{\frac{\epsilon}{d^\top H d}}
\right).
$$

当前固定 SR 使用 `lambda=1e-3`、`eta=0.1`、`epsilon=1e-4`。度规会调整不同参数方向的步幅，信任域则限制单次更新对模型分布造成的变化。[SR 源码](Z8-equivariant-SR/FermiFlow-code/sr.py) · [运行参数](Z8-equivariant-SR/run.json)

### 长训练后，与 PIMC 接近到什么程度？

等变模型沿固定 SR 轨迹从第 100 步训练到第 400 步，在相同评估协议下，壳层数从 0.9942 降到 0.9456，内峰减谷差从 −0.1034 升到 −0.0244。第 900 步本地重采样得到壳层数 **0.9155 ± 0.0153**、峰谷差 **+0.0610 ± 0.0277**，相应 PIMC 参考为 **0.8950 ± 0.0234**、**+0.0565 ± 0.0176**。第 900 步只复算了几何量，整体尺度取自训练能量分量。壳层数的 PIMC 参考采用 primitive M=56，径向曲线及峰谷差采用 SC P=16。

![第 850、900 步的径向分布与 PIMC 参考](Z8-equivariant-SR/figures/radial_checkpoint_comparison.png)

- [后续实验首页与径向分布图](Z8-equivariant-SR/README.md)
- [研究记录与控制实验](Z8-equivariant-SR/RESEARCH_NOTE.md)
- [训练自由能、Virial 残差与 SR 步长控制](Z8-equivariant-SR/figures/training_loss_and_sr.png)

以下各节保留[原始基线研究](Fermiflow-pimc-comparison-FINAL/)的结果与复现入口。

## Flow 设计与研究说明

- **[完整 Flow 设计说明](Fermiflow-pimc-comparison-FINAL/FLOW_DESIGN.md)**：Slater参考态、两段ODE、一体/二体/邻域/显式三体特征、网络宽深与参数量、物理约束及待检验限制。
- [基线研究首页与结果](Fermiflow-pimc-comparison-FINAL/README.md)
- [结果与不确定性说明](Fermiflow-pimc-comparison-FINAL/docs/RESULTS.md)
- [代码阅读索引](Fermiflow-pimc-comparison-FINAL/docs/CODE_GUIDE.md)
- [训练源码](Fermiflow-pimc-comparison-FINAL/flow_code/scripts/)
- [基线 Z=8 模型及配置](Fermiflow-pimc-comparison-FINAL/latest_Z8/)
- [依赖和复现方法](Fermiflow-pimc-comparison-FINAL/docs/REPRODUCIBILITY.md)

## 基线 Z=8 对照图

![Z8径向分布与CDF对比](Fermiflow-pimc-comparison-FINAL/figures/Z8_radial_and_CDF.png)

![Z8能量与结构量对比](Fermiflow-pimc-comparison-FINAL/figures/Z8_energy_and_shell.png)

能量接近不代表结构全面一致；统计误差、历史训练预算差别和PIMC有限切片限制，请结合[结果说明](Fermiflow-pimc-comparison-FINAL/docs/RESULTS.md)阅读。

## 早期 Z=0—7 扫描

![Z0到7历史扫描与Z0 PIMC审查](Fermiflow-pimc-comparison-FINAL/figures/Z0to7_with_Z0_PIMC.png)

这张图是早期各Z独立500步扫描，Z6紫线为早期Z5→6、100步热启动；不是最新Z4→8逐级训练的中间结果。

## 运行前的工作目录

下载或克隆仓库后，先进入完整资料目录，再执行内部文档中的命令：

```bash
cd Fermiflow-pimc-comparison-FINAL
python tools/verify_package.py
```

基线包内的 SHA256 清单用于核对原始资料。复现本次增量的图表时，请从仓库根目录进入 Z8-equivariant-SR，再按该目录 README 的命令运行。
