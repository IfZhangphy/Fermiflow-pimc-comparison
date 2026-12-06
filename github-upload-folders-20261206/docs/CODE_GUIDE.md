# 代码阅读索引

当前活动参数键为 `mu`、`eta`、`environment`、`shape_post`；概率分支为 `table`。本索引以最新Z8 checkpoint实际结构为准。

| 阅读目的 | 文件 | 关键入口 |
|---|---|---|
| 基础MLP、径向速度与完整映射 | [fermiflow_jax.py](../flow_code/scripts/fermiflow_jax.py) | `_init_mlp`、`_radial_velocity`、`flow_forward`、`flow_inverse` |
| 参考态枚举和Slater密度 | [fermiflow_jax.py](../flow_code/scripts/fermiflow_jax.py) | `_state_combinations`、`orbital_value`、`logprob_state` |
| 邻域6维／12维输入 | [environment_field.py](../flow_code/scripts/environment_field.py) | `features_and_tangents`、`head_value_and_tangent` |
| 显式三角形8维输入 | [correlation_field.py](../flow_code/scripts/correlation_field.py) | `features_and_tangents(kind='triangle')` |
| 保持尺寸的后段 | [post_field.py](../flow_code/scripts/post_field.py) | `value_and_divergence(kind='shape_post')`、`integrate` |
| 多体态概率及熵 | [occupation_model.py](../flow_code/scripts/occupation_model.py) | `log_probs(kind='table')`、`entropy`、`state_gradient` |
| 采样、能量、VMC梯度和Adam | [ode_kernels.py](../flow_code/scripts/ode_kernels.py) | `make_kernels`、`score_gradient`、`adam_update` |
| 实际联合训练 | [train_joint.py](../flow_code/scripts/train_joint.py) | 完整flow参数树和概率参数的两次Adam更新 |
| 大Z继承小Z | [ladder_io.py](../flow_code/scripts/ladder_io.py) | `make_stage`、`verify_training_source` |
| Z5到Z8串行调度 | [run_ladder.py](../flow_code/scripts/run_ladder.py) | `main` |
| 最终公共样本评估 | [evaluate_final.py](../flow_code/scripts/evaluate_final.py) | `evaluate`、独立控制变量及p/q权重 |
| 动能坐标导数 | [fwdlap.py](../flow_code/scripts/fwdlap.py) | 第三方forward-Laplacian实现，随附原许可证 |

## 两处容易误读的历史信息

1. `post_field.specification()` 中的 `source_frozen=True`、`occupations_frozen=True` 是早期后组合对照试验的说明字段。当前实际入口是 `train_joint.py`，对整个flow参数树和table概率联合更新。该历史字段不控制本轮训练；源码按真实运行版本原样保留，未为整理说明修改。
2. 源码保留了AR、adaptive solver、radial control、free post等兼容／对照分支。它们存在于文件中，不代表当前checkpoint同时启用；请结合 `latest_Z8/run.json` 与 `checks/PARAMETER_AUDIT.json` 阅读。

## 可复核证据

- [实际运行配置](../latest_Z8/run.json)：目标H、训练设置、原代码SHA、逐级父子关系。
- [实际参数核对](../checks/PARAMETER_AUDIT.json)：逐组形状、参数量、Z8阶段初末参数差。
- [最终模型](../latest_Z8/checkpoint.pkl) 与 [本阶段初值](../latest_Z8/initial_checkpoint.pkl)。
- [实际运行代码快照](../latest_Z8/code/) 与 `flow_code/scripts/` 中15个同名文件逐字节一致。
- `latest_Z8/COMPLETE.json` 只标记该训练阶段执行完成；整个试验及最终评估另见 [results/ladder_complete.json](../results/ladder_complete.json) 和 [results/Z8_final_evaluation_COMPLETE.json](../results/Z8_final_evaluation_COMPLETE.json)。执行完成不等于优化收敛。

## 原启动流程的归档

[flow_code/README.zh.md](../flow_code/README.zh.md) 保留原AutoDL指令；`flow_code/run_autodl.sh` 与原参考文件一起提供。它是完整逐级训练入口，阅读源码不需要执行它。

原实测环境记录为 JAX 0.9.0.1、CUDA、float64，动能后端为fwdlap。包内没有重建新的GPU环境；原程序还保留adaptive求解器等可选依赖分支。此审阅包没有对其他JAX/CUDA版本作新的兼容性保证。

`flow_code/SHA256SUMS` 是GitHub整理后重新生成的运行目录清单；最外层 `SHA256SUMS` 校验整个仓库快照。只有来源JSON中的本机路径经过相对化，科研Python代码未改动；原文件和公开文件的哈希见 `checks/SOURCE_MANIFEST.json`。原先的第三方许可证 `flow_code/LICENSE.fwdlap` 原样保留。
