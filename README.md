# FermiFlow N=6：ODE Flow 与 PIMC 对照研究

本项目比较二维谐振阱中六个同自旋电子的 ODE Flow 与 PIMC 参考结果。

## Z=8 后续实验 · 等变 Flow 与 SR

**在相同训练预算的架构对照中，两层标量–矢量速度场带来了最大的壳层改善。** 从同一 Z=8 检查点出发，采用相同的 SR 设置与种子，各更新 100 步。相对单层投影后段，新后段将壳层电子数从 1.0321 降到 0.9942，将内峰减谷差从 −0.1648 提高到 −0.1034，自由能也降低了 0.01402 ± 0.00167。训练目标是变分自由能；PIMC 提供独立的结构参照。

### 哪一项改动有可测收益？

壳层数是每个构型中落在 $1<r<2$ 的平均电子数，PIMC 参考约为 0.895。内峰减谷差是 $[0.6,0.9)$ 与 $[1.2,1.5)$ 两段平均 $dN/dr$ 之差。下表取整体尺度校正后的配对差，符号为实验组减对照组，± 为评估批次的配对标准误。

| 实验组与对照组 | 固定条件 | 壳层数差 | 内峰减谷差的变化 |
|---|---|---:|---:|
| 两层等变后段 vs. 单层投影后段 | 同起点、同 SR、100 步 | −0.03790 ± 0.00111 | +0.06144 ± 0.01423 |
| 加单一朝内方向特征 vs. 投影对照 | 同起点、同 SR、100 步 | +0.00085 ± 0.00071 | +0.00366 ± 0.00474 |
| 解除惯量投影 vs. 保留投影 | 同起点、同 SR、100 步 | +0.00372 ± 0.00108 | +0.00122 ± 0.00488 |
| 分块 SR vs. 余弦退火 Adam | 同一原架构与起点、100 步 | −0.01300 ± 0.00329 | — |
| 退火 SR vs. 固定 SR | 同一等变模型，从第 100 步续训至 200 步 | +0.00787 ± 0.00131 | −0.00488 ± 0.00290 |

SR 在原架构上也降低了自由能（−0.02471 ± 0.00278）。等变模型上，收紧 SR 信任域使第 151–200 步的 Virial 残差标准差从 0.271 降至 0.140，而固定 SR 得到了更接近 PIMC 的壳层数。各行回答不同的对照问题，不能相加为贡献百分比。架构实验同时改变了深度、矢量通道和后段参数量（80 → 330），现有误差棒也只包含评估采样误差。[配对差值](Z8-equivariant-SR/results/controlled_contrasts.csv) · [优化器原始汇总](Z8-equivariant-SR/results/optimization_ab.csv)

### 速度场怎样表达内外壳的协同位移？

在一个内侧、五个外侧电子的典型构型中，内侧电子的邻居方向容易相互抵消，外侧电子的邻居往往集中在一侧。第一轮消息传递为每个电子保留 6 个不变标量和 3 个二维矢量。令 $q_i=x_i-\bar{x}$，以 $c$ 表示矢量通道，$a_{ijc}$ 是由两个半径、粒子间距和 ODE 时间算出的标量权重：

$$
d_{ij}=\frac{q_j-q_i}{\sqrt{9+\lVert q_j-q_i\rVert^2}},\qquad
v_{ic}^{(1)}=\frac{1}{N-1}\sum_{j\ne i}a_{ijc}\,d_{ij}.
$$

第二轮用两个电子的标量环境，以及邻居方向与两侧环境矢量的内积，生成新的标量权重。用于构造消息的旋转与镜像不变量写为

$$
v_{ic}^{(1)}\cdot v_{jc}^{(1)},\qquad
d_{ij}\cdot v_{ic}^{(1)},\qquad
d_{ij}\cdot v_{jc}^{(1)}.
$$

网络根据这些不变量计算标量权重 $b_{ijc}$ 和 $g_{ijc}$：

$$
v_{ic}^{(2)}=v_{ic}^{(1)}+\frac{1}{N-1}\sum_{j\ne i}
\left(b_{ijc}\,d_{ij}+g_{ijc}\,v_{jc}^{(1)}\right).
$$

最后一项把邻居自身的环境方向传给电子 $i$。因此，即使某对电子间距相同，第三个电子的位置也能改变这对电子对速度的贡献。读出层组合径向位移与上述矢量，减去平均速度，得到 $u_i$。新增后段的 ODE 为

$$
I=\sum_k\lVert q_k\rVert^2,\qquad
\dot{x}_i=\frac{Iu_i-q_i\sum_k q_k\cdot u_k}{I+1}.
$$

连续时间下有 $\sum_i\dot{x}_i=0$ 且 $\dot I=0$。电子仍可向内或向外作补偿位移，因而能在整体大小固定时重排壳层。初始读出权重为零，后段从恒等映射开始学习。新增场用 JAX 自动微分计算完整 $12\times12$ 速度 Jacobian 的迹作为散度。[速度场源码](Z8-equivariant-SR/FermiFlow-code/equivariant_field.py)

### SR 怎样选择一步更新？

随机重构（stochastic reconfiguration，SR）按波函数对参数变化的敏感度调整自由能下降方向。对实波函数，令 $O_a=\partial_{\theta_a}\log|\psi_\theta(x,s)|$，其中 $s$ 是离散参考态。代码从重要性加权样本估计 Flow 块的协方差，态占据 logits 使用类别分布的 Fisher 矩阵：

$$
G_{\rm flow}=\langle OO^\top\rangle_w-\langle O\rangle_w\langle O\rangle_w^\top,\qquad
G_{\rm occ}=\operatorname{diag}(p)-pp^\top.
$$

对每个块，记 $H=G+\lambda\mathbb{1}$，先求带阻尼的下降步 $d$，再把更新的度量平方长度限制在 $\epsilon$ 以内：

$$
d=-\eta H^{-1}\nabla F,\qquad
\Delta\theta=d\min\left(1,\sqrt{\frac{\epsilon}{d^\top H d}}\right).
$$

零梯度对应零更新。固定 SR 使用 $\lambda=10^{-3}$、$\eta=0.1$、$\epsilon=10^{-4}$。这允许相互补偿的参数协同移动，同时约束会大幅改变当前波函数的更新。[SR 源码](Z8-equivariant-SR/FermiFlow-code/sr.py) · [运行参数](Z8-equivariant-SR/run.json)

### 长训练后，与 PIMC 接近到什么程度？

等变模型沿固定 SR 轨迹从第 100 步训练到第 400 步，在相同评估协议下，壳层数从 0.9942 降到 0.9456，内峰减谷差从 −0.1034 升到 −0.0244。第 900 步本地重采样得到壳层数 **0.9155 ± 0.0153**、峰谷差 **+0.0610 ± 0.0277**，相应 PIMC 参考为 **0.8950 ± 0.0234**、**+0.0565 ± 0.0176**。第 900 步只复算了几何量，整体尺度取自训练能量分量。壳层数的 PIMC 参考采用 primitive M=56，径向曲线及峰谷差采用 SC P=16。

![第 850、900 步的径向分布与 PIMC 参考](Z8-equivariant-SR/figures/radial_checkpoint_comparison.png)

**下一项能区分机制的对照**是在相同起点、训练预算、惯量投影与固定 SR 下，用参数量匹配的两层纯标量消息后段，对比目前的两层标量–矢量后段；两组使用多组配对训练种子。这样可以检验在相同深度与相近容量下，跨层传递环境矢量是否仍有额外收益。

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
