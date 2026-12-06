# FermiFlow N=6：ODE Flow 与 PIMC 对照研究

本仓库的完整研究资料保存在 **[Fermiflow-pimc-comparison-FINAL/](Fermiflow-pimc-comparison-FINAL/)** 中。下面的入口均指向这套资料。

## Flow 设计与研究说明

- **[完整 Flow 设计说明](Fermiflow-pimc-comparison-FINAL/FLOW_DESIGN.md)**：Slater参考态、两段ODE、一体/二体/邻域/显式三体特征、网络宽深与参数量、物理约束及待检验限制。
- [完整研究首页与最新结果](Fermiflow-pimc-comparison-FINAL/README.md)
- [结果与不确定性说明](Fermiflow-pimc-comparison-FINAL/docs/RESULTS.md)
- [代码阅读索引](Fermiflow-pimc-comparison-FINAL/docs/CODE_GUIDE.md)
- [训练源码](Fermiflow-pimc-comparison-FINAL/flow_code/scripts/)
- [最终Z8模型及配置](Fermiflow-pimc-comparison-FINAL/latest_Z8/)
- [依赖和复现方法](Fermiflow-pimc-comparison-FINAL/docs/REPRODUCIBILITY.md)

## 最新 Z=8 对照图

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

内部复现文档的工作根目录指上述资料目录。完整包中的SHA256清单用于检查资料文件；本首页只提供导航与图片引用，没有修改训练源码、模型或结果。
