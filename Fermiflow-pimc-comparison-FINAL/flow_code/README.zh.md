# 从已有 Z=4 模型逐级训练到原目标 Z=8

固定物理体系：N=6、全极化、beta=6、二维谐振阱加原始库伦相互作用。最终目标一直是 Z=8。

## 新增训练预算

直接使用包内的原 Z=4、500步checkpoint，随后执行：

| 阶段 | 参数和态权重来源 | 训练哈密顿量 | 新增更新 |
|---|---|---:|---:|
| Z5 | 已有 Z4 的500步模型 | Z=5 | 500 |
| Z6 | 本轮刚训练完成的 Z5 | Z=6 | 500 |
| Z7 | 本轮刚训练完成的 Z6 | Z=7 | 500 |
| Z8 | 本轮刚训练完成的 Z7 | Z=8 | 500 |

新增共2000步；加上起点继承的500步，共2500次继承更新。不会在中间阶段重新调用原独立扫描的Z5、Z6或Z7模型。

单隐藏层；ODE参数1232个、524个态权重全部训练。每次改变Z完整继承速度场和态权重，重置两个Adam、随机数、逐态基线与访问计数。新目标的常数控制变量仅按库伦项对Z的线性关系缩放，不把小Z能量当成大Z能量。

本轮沿用已经有效的配置：Flow和态权重学习率均0.001，batch=2048、梯度累计4、有效批量8192、microbatch=8、base MCMC=512、训练RK4=8。学习率和网络结构不与逐级路径一起更换。

数学核心来自已运行的Z扫描和相邻耦合试验；生产训练入口只把允许的Z上限由7扩展到8。原始文件、原模型和旧运行目录均不覆盖。

## 参考模型及最终比较

包内包含已有Z4起点及其原代码，也包含两个历史Z8参考：

- `historical_Z8_radial_joint200`：之前联合优化态权重与径向ODE得到的Z8源模型，保存在邻居环境试验的初始checkpoint中。不是本轮新训练结果。
- `historical_Z8_shape1000`：之前Z8 shape后组合训练到1000步的最终模型。

历史原始checkpoint保持不变。径向模型通过添加零输出环境/shape头适配共同参数结构，其坐标映射和log概率已做等价性测试。历史shape模型的速度场推断核心与本包逐字节一致，态基顺序相同。

每段结束导出10万份目标分布构型（base MCMC=8192），并进行4次独立阶段评估。最终Z8对三个模型统一做：

- RK4=8及16两档；每档16次独立评估、每次2048构型、base MCMC=4096。
- 相同的态标签与base构型，公共混合提案 `q=.8*mean(p_model)+.2/K`，使用正确的重要性权重。
- 自由能、能量分量、熵、径向区间计数与五重序等的均值、统计SE，以及逐次配对差值。
- 控制变量由独立校准样本确定；最终估计器不使用自归一化重要性权重。
- 保存构型、标签、base、能量分量、权重、径向分布及PIMC叠图，方便下载后重新画图。

PIMC仅用于事后对照，不进入训练损失或checkpoint选择。本包Z8 PIMC是已审查的有限步径向参考，不是严格无误差连续极限能量。

历史模型训练预算和冻结策略不同，因此最终比较首先回答“Z8最终性能有没有改善”，不能独自证明改善完全来自逐级路径。等预算直接Z8对照没有默认额外启动，避免把用户指定的2000步新训练翻倍。

## AutoDL启动

上传 `FermiFlow-n6-Z4-to8-ladder-e500-v1.zip` 到 `/root/autodl-tmp`，完整执行：

```bash
(
set -euo pipefail
cd "/root/autodl-tmp"
ZIP="/root/autodl-tmp/FermiFlow-n6-Z4-to8-ladder-e500-v1.zip"
test -s "$ZIP"
WORK="$(mktemp -d "/root/autodl-tmp/fermiflow-Z4to8.XXXXXX")"
unzip -q "$ZIP" -d "$WORK"
CODE="$WORK/FermiFlow-n6-Z4-to8-ladder"
PY="/root/autodl-tmp/envs/rotflow-a100/bin/python"
test -f "$CODE/run_autodl.sh"
test -x "$PY"

OUT="/root/autodl-tmp/n6_Z4to8_ladder_e500_$(date +%Y%m%d_%H%M%S)"
printf '%s\n' "$OUT" > "/root/autodl-tmp/n6_Z4to8_latest_out.txt"
printf '%s\n' "$CODE" > "/root/autodl-tmp/n6_Z4to8_latest_code.txt"

EPOCHS=500 FLOW_LR=0.001 STATE_LR=0.001 MICROBATCH=8 \
nohup bash "$CODE/run_autodl.sh" "$OUT" "$PY" \
  > "${OUT}.launcher.log" 2>&1 < /dev/null &
PID=$!
printf '%s\n' "$PID" > "${OUT}.pid"
printf 'OUT=%s\nPID=%s\nLOG=%s\n' "$OUT" "$PID" "${OUT}.launcher.log"
tail -f "${OUT}.launcher.log"
)
```

脚本先检查压缩包SHA256和CUDA，然后依次运行四段。JAX编译缓存限定在本次结果目录内；缓存是否命中仍取决于实际计算图、版本和设备。编译缓冲检查沿用24GiB上限，不冒充显存实测保证。

换终端后监控：

```bash
OUT="$(cat "/root/autodl-tmp/n6_Z4to8_latest_out.txt")"
tail -f "${OUT}.launcher.log"
```

`Ctrl+C`只退出上述日志查看，后台nohup任务继续。

## 结果

- `Z5/training`、`Z6/training`、`Z7/training`、`Z8/training`：各500步模型、每50步checkpoint、完整训练表和各10万构型。
- `Z*/input/transfer.json`：实际父模型SHA256、源Z、目标Z和继承更新数。
- `ladder_summary.tsv`：四段独立评估及实际父子关系。
- `final_Z8_rk4_16/summary.tsv`：最终自由能、能量和结构量。
- `final_Z8_rk4_16/paired_differences.tsv`：新Z8减历史Z8，负自由能差表示本轮最终值更低。
- `final_Z8_rk4_16/Z8_comparison.png`：径向与独立自由能初图。
- `final_Z8_rk4_16/evaluation.npz`：共同提案下的最终原始评估数据。
- `integration_check.tsv`：各模型RK4=16减8的能量差及配对统计SE。
- `LADDER_COMPLETE.json`：四段训练、采样和最终比较全部执行完成的标记；不是优化收敛证明。

采样或评估失败会停止后续阶段，并保留数据。重新使用相同输出目录会复用已完整完成且校验匹配的阶段；未完成训练目录不会覆盖，需使用保留的最新checkpoint在新目录恢复。`checkpoint_epoch_*.pkl`每50步保存。

500步是首轮固定预算。最终结论使用同一Z8哈密顿量的独立评估，不比较不同Z之间的裸能量，也不挑最低训练F作为结果。一次训练种子的比较不包含训练种子变动的不确定性。

## 本地验证

实际通过内容以 `VALIDATION.json` 为准。CPU微小批量检查只证明脚本能运行、逐级传递模型并到达Z8，不是正式500步CUDA计算。本地没有启动AutoDL任务。
