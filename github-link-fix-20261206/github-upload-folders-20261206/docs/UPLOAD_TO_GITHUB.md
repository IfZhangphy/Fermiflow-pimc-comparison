# 当前GitHub目录与更新方法

已核对仓库`IfZhangphy/Fermiflow-pimc-comparison`：99个文件均已上传。代码、图和结果位于`github-upload-folders-20261206/`子目录；本仓库的相对链接按这个实际结构书写。

## 目录入口

- [仓库首页](../../README.md)
- [完整Flow设计](../../FLOW_DESIGN.md)
- [结果说明](RESULTS.md)
- [复现指南](REPRODUCIBILITY.md)

## 本次路径修复如何上传

打开本地`github-link-fix-20261206`文件夹，进入后选择里面的顶层文件和`github-upload-folders-20261206`文件夹，一起拖入仓库根目录的`Add file → Upload files`区域。

在提交前核对上传清单：

```text
README.md
FLOW_DESIGN.md
SHA256SUMS
THIRD_PARTY_NOTICES.md
requirements.txt
github-upload-folders-20261206/docs/REPRODUCIBILITY.md
github-upload-folders-20261206/docs/MODEL_DESIGN.md
github-upload-folders-20261206/docs/UPLOAD_TO_GITHUB.md
github-upload-folders-20261206/tools/verify_package.py
github-upload-folders-20261206/checks/PACKAGE_VALIDATION.json
github-upload-folders-20261206/checks/SOURCE_MANIFEST.json
```

上传路径应与上面一致。如果清单出现`github-link-fix-20261206/README.md`，表示多带入了一层外部文件夹；应重新选择该文件夹内部的内容。

填写说明`Fix links for existing repository layout`，再点击`Commit changes`提交。本次准备过程没有代你提交或推送远端修改。

## 提交后核对

- 首页图片正常显示，结果说明与代码索引能打开。
- 顶层`FLOW_DESIGN.md`中的源码链接指向`github-upload-folders-20261206/flow_code/scripts/`。
- [兼容设计入口](MODEL_DESIGN.md)能返回顶层设计文档。
- 从仓库根目录执行文件校验：

```bash
python github-upload-folders-20261206/tools/verify_package.py
```

保留现有第三方许可证。后续修改文件后需同步更新SHA256清单，不能沿用旧校验记录。

官方操作说明：[GitHub网页上传文件](https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository)。
