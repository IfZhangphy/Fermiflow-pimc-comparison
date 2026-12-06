# 将完整目录上传到空仓库

本次完整目录名为`Fermiflow-pimc-comparison-FINAL`，共99个文件。代码、图片、模型、结果和文档已经统一为仓库根目录布局。

## 上传前

本地完整目录和ZIP均已保存。本次整理没有删除、提交或推送GitHub上的任何内容。远端清空由仓库所有者自行处理。

从[首页](../README.md)可以进入[完整Flow设计](../FLOW_DESIGN.md)、[结果说明](RESULTS.md)、[代码索引](CODE_GUIDE.md)和[复现指南](REPRODUCIBILITY.md)。

## 从资源管理器选择内容

1. 在资源管理器中打开`Fermiflow-pimc-comparison-FINAL`，进入文件夹内部。
2. 此时应看到7个文件和7个子文件夹，共14个顶层项目。
3. 按`Ctrl+A`选中这14项，从资源管理器直接拖入GitHub的文件上传区域。

这7个文件夹应与README同级：

```text
checks/
docs/
figures/
flow_code/
latest_Z8/
results/
tools/
```

顶层文件为`README.md`、`FLOW_DESIGN.md`、`requirements.txt`、`THIRD_PARTY_NOTICES.md`、`SHA256SUMS`、`.gitignore`和`.gitattributes`。

## GitHub页面操作

1. 在空仓库页面点击`uploading an existing file`；已有仓库页面可使用`Add file → Upload files`。
2. 从资源管理器拖入上述文件和文件夹。文件夹需要拖入；只在普通文件选择框里选顶层文件，可能漏掉子目录。
3. 等待全部文件列出，提交前核对路径。

**正确的上传路径：**

```text
README.md
FLOW_DESIGN.md
docs/RESULTS.md
figures/Z8_radial_and_CDF.png
flow_code/scripts/fermiflow_jax.py
latest_Z8/checkpoint.pkl
```

如果路径变成`Fermiflow-pimc-comparison-FINAL/README.md`，说明把外部文件夹本身拖进来了。应重新选择内部的14项再上传，不要在错误层级下提交。

4. 提交说明填写`Publish complete N6 Flow study`，按页面提示点击`Commit changes`提交。
5. 回到仓库首页，确认顶层直接出现README、Flow设计及7个子目录。

## 提交后检查

- 首页显示Z8结果图和Z0—7对照图。
- 顶层`FLOW_DESIGN.md`能打开，其中的源码链接有效。
- `docs/RESULTS.md`、`docs/CODE_GUIDE.md`和`docs/REPRODUCIBILITY.md`均能打开。
- 文件完整性可在仓库根目录检查：

```bash
python tools/verify_package.py
```

ZIP中的文件直接位于归档根目录，没有另套包装层。若使用ZIP，先解压，进入包含README的目录，再上传其中内容；不要把ZIP本身当作仓库的唯一文件。

完整校验结果见[PACKAGE_VALIDATION.json](../checks/PACKAGE_VALIDATION.json)。本地校验通过不等于已验证远端；上传提交完成后，仍需核对GitHub上的文件路径与图片显示。

官方参考：[GitHub网页添加文件](https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository)。
