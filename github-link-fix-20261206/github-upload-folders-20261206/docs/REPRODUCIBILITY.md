# 复现与数据说明

## 范围

当前GitHub仓库将训练代码、图和结果放在`github-upload-folders-20261206/`下；本页相对链接与以下命令均按这个实际目录编写。首页、完整Flow设计与依赖文件位于仓库根目录。

本仓库保留实际运行的15个Python脚本、Z4起点及其原始代码、历史Z8参考模型、最新Z8初末模型、主要结果表与成图。科研Python代码和二进制checkpoint与审阅包逐字节一致。

只有两份来源JSON中的Windows本机绝对路径改为`historical-sources/...`标签；这是来源标识，不是仓库中的可访问目录。原始文件哈希、公开文件哈希及其变化记在[来源清单](../checks/SOURCE_MANIFEST.json)。历史AutoDL路径保留作运行记录；不要求本机存在这些路径。

当前仓库没有完整PIMC程序及逐链原始数据，也没有全部历史坐标样本和绘图中间数组。它支持审阅、模型独立评估与Flow重新训练；完整历史PIMC重算及逐像素重建全部图仍需原始实验归档。`references/anchor_Z4/code`中的旧PIMC调度脚本也不构成完整PIMC项目。

## 1. 文件完整性

从仓库根目录运行：

```bash
python github-upload-folders-20261206/tools/verify_package.py
```

仅需Python标准库：校验根目录和运行目录SHA256清单、Python语法、Markdown本地链接、当前训练/快照源码一致性及记录中的源码哈希。该操作不加载pickle、不导入JAX、不运行采样；因此不构成数值收敛验证。

## 2. 依赖

[实际运行记录](../latest_Z8/run.json)给出的JAX版本为`0.9.0.1`，计算使用CUDA、float64及fwdlap动能后端。原GPU环境的完整`pip freeze`、Python和jaxlib版本没有归档，不能由JAX版本推断出全部环境。

[requirements.txt](../../requirements.txt)是最小依赖集合；其中JAX按记录固定版本，NumPy和Matplotlib没有完整版本锁定。它不等同于经过全平台验证的环境锁文件。

新建隔离环境后，CPU检查或阅读所需的依赖可安装为：

```bash
python -m pip install -r requirements.txt
```

GPU正式计算需要按设备、驱动和Python版本安装相容的JAX GPU插件/运行库，参照[JAX官方安装说明](https://docs.jax.dev/en/latest/installation.html)。不要仅根据`nvidia-smi`显示的CUDA兼容版本就任意换到最新版JAX。本次打包未重新安装环境或验证新的GPU组合。原代码的adaptive solver分支另需diffrax；当前RK4路线不需要它。

在准备好的GPU环境中检查：

```bash
python -c "import jax; jax.config.update('jax_enable_x64', True); print(jax.__version__); print(jax.devices())"
```

## 3. 重新运行Z4→8逐级训练（长任务）

以下在Linux/AutoDL上执行，从仓库根目录开始。先将仓库放到AutoDL，再把`PY`改为实际具有CUDA版JAX的Python解释器绝对路径。使用新的输出目录。

```bash
CODE="$(pwd)/github-upload-folders-20261206/flow_code"
PY="/root/autodl-tmp/envs/rotflow-a100/bin/python"
OUT="/root/autodl-tmp/n6_Z4to8_reproduce_$(date +%Y%m%d_%H%M%S)"

EPOCHS=500 FLOW_LR=0.001 STATE_LR=0.001 MICROBATCH=8 \
  nohup bash "$CODE/run_autodl.sh" "$OUT" "$PY" \
  > "${OUT}.launcher.log" 2>&1 < /dev/null &

PID=$!
printf '%s\n' "$PID" > "${OUT}.pid"
printf 'OUT=%s\nPID=%s\nLOG=%s\n' "$OUT" "$PID" "${OUT}.launcher.log"
tail -f "${OUT}.launcher.log"
```

从包内Z4、500步模型起步；Z5/6/7/8各新增500步。全程继承Flow参数与table态概率，每个新Z重置Adam等训练状态。主段RK4=8，有效batch=8192、microbatch=8；每阶段导出10万构型。`Ctrl+C`退出上述日志查看，nohup后台任务继续。

调整学习率、采样预算、JAX版本或RK4步数都属于新条件，不能直接视为原实验复现。固定随机种子也不承诺跨设备和软件版本逐位相同。首次编译耗时与稳态每步耗时要分开记录。

## 4. 仅独立评估已保存的最新Z8模型

无需重新训练。以下命令从仓库根目录开始，在准备好的Linux CUDA环境中运行：

```bash
REPO="$(pwd)"
PY="/root/autodl-tmp/envs/rotflow-a100/bin/python"
OUT="/root/autodl-tmp/n6_Z8_saved_eval_$(date +%Y%m%d_%H%M%S)"

env JAX_PLATFORMS=cuda JAX_ENABLE_X64=true \
  XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 \
  "$PY" -u "$REPO/github-upload-folders-20261206/flow_code/scripts/evaluate_final.py" \
  --checkpoints "$REPO/github-upload-folders-20261206/latest_Z8/checkpoint.pkl" \
  --names ladder_Z8 --output "$OUT" --steps 16 \
  --repeats 16 --batch 2048 --mcmc 4096 --microbatch 8 \
  --seed 931008 --require-gpu
```

这是独立重新估计，不是读取原表；存在蒙特卡洛波动。重新跑单模型评估也不会重新得到原先多模型的公共样本配对差。需要原配对差时查看[已存配对表](../results/Z8_paired_differences.tsv)。

## 5. 结果口径

- [最新原始评估表](../results/Z8_final_summary.tsv)保留更高精度数值；README只做显示舍入。
- [训练表](../latest_Z8/training.tsv)是训练过程估计，不能挑最低训练E/F替代独立评估。
- [旧运行包校验](../flow_code/VALIDATION.json)记载了打包时的7项测试和CPU小样本流程；其中“未开始GPU训练”属于当时状态。
- [最新阶段完成记录](../latest_Z8/COMPLETE.json)、[整轮完成记录](../results/ladder_complete.json)与[最终评估完成记录](../results/Z8_final_evaluation_COMPLETE.json)记录不同范围的执行完成，不证明优化/采样收敛。
- 图和数值的全部已知限制见[结果说明](RESULTS.md)。
