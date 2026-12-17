# N6、Z8 受控消融实验

本包用于量化参数量、消息传递架构、优化器及退火对自由能和壳层结构的贡献。所有实验从相同的旧架构 SR 检查点出发，新增后段零输出初始化，旧流、新后段和 524 个离散态的占据概率共同训练。

## 实验矩阵

默认 `core` 包含 9 组配置、2 个训练种子，共 18 次训练。每次新增 200 步，在第 100、200 步独立评估，每 50 步保存检查点。步数相对于包内共同起点计数。

| 配置名 | 新后段 | 新增参数 | 优化策略 |
| --- | --- | --- | --- |
| shape80_sr | 原三体标量后段，隐藏宽度 8 | 80 | 固定 SR |
| shape330_sr | 原三体标量后段，隐藏宽度 33 | 330 | 固定 SR |
| scalar333_sr | 两轮纯标量消息，中间无矢量通道 | 333 | 固定 SR |
| vector327_sr | 一轮标量与矢量消息，隐藏宽度 21 | 327 | 固定 SR |
| vector330_sr | 已取得改善的两轮标量与矢量消息 | 330 | 固定 SR |
| shape330_adam_cos | 宽标量后段 | 330 | 余弦退火 Adam |
| vector330_adam_cos | 两轮标量与矢量消息 | 330 | 余弦退火 Adam |
| vector330_adam_fixed | 两轮标量与矢量消息 | 330 | 固定学习率 Adam |
| vector330_sr_cos | 两轮标量与矢量消息 | 330 | SR 的 flow 信任域半径余弦退火 |

`--matrix full` 再加入 `shape80_adam_cos`、`scalar333_adam_cos`、`vector327_adam_cos`，共 12 组配置、24 次训练。共同旧流有 1232 个参数，总 flow 参数量为 1312、1562、1565、1559、1562，另有共同的 524 个占据参数。

## 各组回答的问题

- `shape80_sr → shape330_sr` 检验相同旧后段的增宽收益。
- `shape330_sr → scalar333_sr` 检验近似等参数量下标量消息传递这一整套设计的收益。
- `scalar333_sr → vector330_sr` 检验近似等参数量、两轮消息下加入中间矢量通道及其内积特征的收益。
- `vector327_sr → vector330_sr` 检验近似等参数量下一轮与两轮消息的设计差异。
- `shape330_adam_cos → shape330_sr` 与 `vector330_adam_cos → vector330_sr` 检验优化方案收益。
- `vector330_adam_fixed → vector330_adam_cos` 单独检验 flow 学习率退火。
- `vector330_sr → vector330_sr_cos` 单独检验 flow 信任域半径退火。
- 架构与优化器交互量为 $(\mathrm{vector}-\mathrm{shape})_{\rm SR}-(\mathrm{vector}-\mathrm{shape})_{\rm Adam}$，用来检查架构优势是否依赖优化方案。

参数匹配采用 327–333 的窄范围。一轮与两轮消息之间同时重新分配隐藏宽度，纯标量与矢量模型之间同时重新分配通道。相应结论应表述为这些具体设计之间的比较。SR 与 Adam 的对照同时改变 flow 和占据参数的优化器，因此衡量的是联合优化方案收益。

## 共同起点和训练设置

起点为 `references/checkpoint.pkl`，SHA256 为

```text
2b06d8c994a31ace30c9cc17b7cd3de97c4b204039c4dbc65c10b14729d62f6e
```

物理体系统一为二维、6 个全极化电子、$Z=8$、$\beta=6$、524 个参考态。训练种子默认是 81213 和 91317。同种子配置共享训练随机数序列，新增后段采用零输出 readout，以保持初始分布一致。Adam 动量从零初始化。

训练统一采用 float64、有效 batch=8192（2048×4 累积）、microbatch=8、参考态 MCMC=2048、tau=0.1、探索比例 0.2。主流 RK4=8，新增后段 RK4=4。所有新增后段保留质心和内部惯量投影。旧流使用既有解析散度，消息模型使用完整 12×12 坐标雅可比的精确迹。

固定 Adam 的 flow 学习率为 0.001。退火 Adam 在本次计划长度内将 flow 学习率余弦降低至 0.00005，占据参数学习率保持 0.001。两个参数块各自采用 L2 梯度裁剪 1.0。

## 矢量消息速度场如何生成第一轮方向权重

以两轮 `vector330` 为例。对每个有序电子对 $(i,j)$，第一层输入是 5 个标量：质心坐标半径特征 $\rho_i=\lVert q_i\rVert^2/(9+\lVert q_i\rVert^2)$、邻居半径特征 $\rho_j$、粒子间距特征 $s_{ij}=r_{ij}^2/(9+r_{ij}^2)$、距离高斯特征 $g_{ij}=\exp(-r_{ij}^2/18)$，以及当前 ODE 时间 $t$。这里 $q_i=x_i-\bar x$，$r_{ij}=\lVert q_j-q_i\rVert$。因此第一轮的 $a_{ijc}$ 只由电子对 $(i,j)$ 的这 5 个量决定，同一对电子的权重不会直接读取第三个电子的位置。第三个及更多电子通过对所有邻居方向贡献求和，进入 $v_i^{(1)}$，再由第二轮读取这些环境向量。

记 $z_{ij}=[\rho_i,\rho_j,s_{ij},g_{ij},t]\in\mathbb R^5$。第一层小型 MLP 的隐藏宽度为 6，输出宽度为 9：

$$
\begin{aligned}
h_{ij} &= \tanh(z_{ij}W_1+b_1),\\
m_{ij} &= \tanh(h_{ij}W_2),\\
W_1 &\in \mathbb R^{5\times6},\quad b_1\in\mathbb R^6,\quad
W_2\in\mathbb R^{6\times9}.
\end{aligned}
$$

输出 $m_{ij}$ 的前 6 个数是标量消息，后 3 个数是方向权重 $a_{ijc}=m_{ij,6+c}$（$c=1,2,3$）。它们是可正可负的网络权重，不是概率。每个权重乘以同一条平滑相对方向

$$
d_{ij}=\frac{q_j-q_i}{\sqrt{9+\lVert q_j-q_i\rVert^2}},\qquad
v_{ic}^{(1)}=\frac{1}{N-1}\sum_{j\ne i}a_{ijc}d_{ij}.
$$

因此，MLP 输出的是 9 个标量，其中最后 3 个标量分别调节 3 个二维方向通道。对邻居 $j$ 的方向贡献加权并求和后，每个电子 $i$ 得到 3 个二维环境向量 $v_{ic}^{(1)}$。近似对称的邻居方向会相互抵消，方向集中的邻居则留下较大的合成环境向量。单轮 `vector327` 使用相同的 5 维输入和 9 维输出，但隐藏宽度为 21。

第一层网络权重 $W_1,W_2,b_1$ 在所有电子对之间共享，并随训练更新；具体的 $a_{ijc}$ 则由当前构型中的 $z_{ij}$ 逐对计算，所以会随粒子位置及 ODE 时间变化。第二轮再把两侧标量环境、距离，以及 $v_i^{(1)}\cdot v_j^{(1)}$、$d_{ij}\cdot v_i^{(1)}$、$d_{ij}\cdot v_j^{(1)}$ 等旋转不变量作为输入，生成新的标量与向量消息。内积使网络可判断方向对齐关系，而标量权重乘向量并对邻居求和，让更新后的向量环境继续满足旋转和镜像等变性。

SR 使用 log-amplitude score 协方差作为 flow 度规，table Fisher 作为占据度规，分块独立求解。阻尼为 0.001，step_size 为 0.1，两个块的阻尼度规步长平方上限均为 0.0001。`vector330_sr_cos` 将 flow 半径余弦降低至初值的 0.2 倍，平方上限最终为 0.000004，占据块上限仍为 0.0001。

设阻尼矩阵为 $A=C+\lambda I$，更新公式为

$$
d=A^{-1}g,\qquad
\Delta\theta=-\eta\min\left(1,\sqrt{\frac{c}{\eta^2g^\top d}}\right)d.
$$

记录 `sr_flow_damped_norm2`、`sr_flow_metric_norm2`、`sr_flow_cap` 和欧氏更新范数，便于核对退火实际作用。信任域约束使用加阻尼的度规，flow score 的常数因子约定由代码和超参数共同定义。

## 评估、误差条与收敛

每个检查点采用相同的独立评估种子，16 批×2048 个构型，参考态 MCMC=65536，主流 RK4=16、新后段=8。前 8 批通过动能、阱势与库伦势拟合整体尺度，后 8 批报告原尺度 `before` 和校正尺度 `scaled` 的指标。尺度拟合仅使用能量分量。

重点比较自由能 F、Virial 残差、$N(1<r<2)$、第二内侧电子的壳层概率、内峰减谷区密度、径向分布与 CDF。原尺度结果反映实际训练产物，校正尺度结果用于观察整体呼吸模调整后的内部结构差异。held-out Virial 残差会有抽样波动。

`paired_MC_SE` 来自同一评估重复编号下的差值，描述固定训练结果的 Monte Carlo 波动。`training_seed_SE` 单独汇总训练种子差异，2 个种子只能初步估计这种变异。尺度拟合不确定度、MCMC 未热化或相关性造成的系统误差需要单独研究。

200 步是统一预算筛选。先看第 100→200 步的 F 和几何指标是否还在变化，再决定对表现有区分度的配置用匹配预算继续到 400、800 步，或新增训练种子。既往两轮矢量模型到约 900 步仍有改善，本包的 200 步结果应结合这段收敛历史解释。比较训练步数时，也同时查看每步耗时和累计计算成本。

本轮固定 MCMC 和 RK4 配置，以便解释架构及优化对照。训练冷启动采样的剩余偏差、强流下的 RK4 收敛，以及 SR 的 flow/occupation 分块归因，可由后续专门对照检验。

## AutoDL 启动

将 zip 上传到 `/root/autodl-tmp/`，执行

```bash
(
  set -euo pipefail
  cd "/root/autodl-tmp"
  ZIP="FermiFlow-n6-Z8-factorial-controls-20261217.zip"
  unzip -t "$ZIP"
  WORK="$(mktemp -d "/root/autodl-tmp/fermiflow-controls.XXXXXX")"
  unzip -q "$ZIP" -d "$WORK"
  bash "$WORK/FermiFlow-n6-Z8-factorial-controls/launch_autodl.sh"
)
```

这会顺序运行默认 18 次训练。按既往矢量模型约 75 秒/步估算，若每组都按此速度计算，纯训练约 75 小时，再加编译和评估。旧标量组实际更快，完整时间以运行日志为准，建议预留数天。

可在启动命令后追加选项，例如

```bash
# 单训练种子，共 9 次训练
bash "$WORK/FermiFlow-n6-Z8-factorial-controls/launch_autodl.sh" --seeds 81213

# 完整矩阵，共 24 次训练
bash "$WORK/FermiFlow-n6-Z8-factorial-controls/launch_autodl.sh" --matrix full

# 更长的匹配预算，从共同起点开始
bash "$WORK/FermiFlow-n6-Z8-factorial-controls/launch_autodl.sh" \
  --epochs 800 --eval-every 200
```

以上是不同启动选项，每次启动生成独立结果目录。正式运行强制 CUDA。默认 Python 为 `/root/autodl-tmp/envs/rotflow-a100/bin/python`，复用已有 JAX CUDA、NumPy、Matplotlib 环境。包内附有 fwdlap 源码和许可证。

## 监控、恢复与结果

```bash
RUN="$(cat "/root/autodl-tmp/n6_Z8_controls_latest.txt")"
watch -n 30 bash "$RUN/package/monitor_autodl.sh" "$RUN"
```

按 Ctrl+C 退出监控。若运行器已经退出且任务未完成，可恢复同一计划

```bash
RUN="$(cat "/root/autodl-tmp/n6_Z8_controls_latest.txt")"
bash "$RUN/package/launch_autodl.sh" --resume
```

恢复会校验代码和计划，跳过完成组，从失败组最新阶段检查点继续。各次训练保存在 `training_001`、`training_002` 等目录。原 attempt 和不完整评估会保留。缺少可恢复快照的组会从共同起点重跑。GPU 组失败后继续其他组，最终状态标为 `partial_failure`。

主日志路径为 `${RUN}.launcher.log`，详细日志在 `$RUN/logs/`。最终下载 `${RUN}_analysis.zip`。

| 产物 | 内容 |
| --- | --- |
| plan.json / status.json | 预定计划、当前阶段、每组状态 |
| preflight.json | 参数计数、非零场等变性、投影、散度核对 |
| evaluation_summary.tsv | 各配置、种子、检查点的独立评估 |
| paired_contrasts.tsv | 同种子各对照差值及配对 MC 标准误 |
| optimizer_architecture_interaction.tsv | 架构与优化方案的交互 |
| contrasts_across_seeds.tsv | 训练种子层面的汇总 |
| checkpoint_progress.tsv | 100→200 等阶段变化 |
| pimc_CDF_comparison.tsv | 相对存档 PIMC 的 CDF 最大及积分差距 |
| figures/training_seed*.png | F loss、Virial、每步耗时曲线 |
| figures/evaluation_seed*.png | 阶段 F、壳层计数、峰谷差 |
| figures/radial_seed*.png | 最终径向密度与 CDF |

径向参考来自既有存档，joint reference 的 group1 为 PIMC M56、5 条链，壳层计数约 0.89496±0.02341。径向参考和 joint reference 各自保留原估计及误差。结果包包含检查点、评估样本和代码副本，便于后续绘图。

## 本地验证范围

见 `VALIDATION.json`。本地 CPU 小批量测试核对训练、优化调度、续跑、独立评估和汇总的执行路径。正式 8192 批量的 CUDA 实验需上传 AutoDL 后执行。`--smoke` 使用 CPU、极小批量和短 MCMC，其输出仅用于程序验证。
