# 上传到GitHub

本目录已整理为仓库根目录。尚未替你创建远端仓库、初始化Git、提交或推送。

推荐仓库名：`fermiflow-n6-study`。

推荐Description：`N=6二维费米子体系的ODE flow模型、逐级耦合训练与PIMC对照研究。`

## 方法一：网页上传

1. 登录GitHub，点击右上角`+` → `New repository`。
2. 填入仓库名和Description；未发表研究可先选`Private`，方便先给老师审阅。
3. 不预建README、`.gitignore`或LICENSE；本包已有README与忽略规则，整仓库许可证尚未指定。
4. 创建仓库后，点击`uploading an existing file`；已有仓库则使用`Add file` → `Upload files`。
5. 打开本地`fermiflow-n6-study`文件夹，把**里面的全部文件和子文件夹**拖入网页。确认顶层直接出现`README.md`、`docs/`、`flow_code/`等；不要只上传ZIP，也不要多套一层同名目录。确认`.gitignore`和`.gitattributes`也被选中。
6. 等待上传完毕，填写提交说明，例如`Add N6 ODE flow study and results`，点击`Commit changes`。
7. 回到仓库首页，确认README中的图能显示、模型设计链接能打开，`flow_code/scripts`和`latest_Z8`都存在。

GitHub网页单次最多100文件、单文件25MiB；本包的实际文件数及最大文件大小记录在[整理校验](../checks/PACKAGE_VALIDATION.json)。如果网页因目录拖入或浏览器限制失败，可分目录上传，或使用下述Git方式。

如果仓库设为Private，可到仓库`Settings`中的协作者访问设置，按老师的GitHub账号邀请。没有替本仓库指定新的整体开源许可证；发布前可另行确定研究代码的许可安排，已有第三方许可证需保留。

## 方法二：Git命令上传

这是你选择使用命令行时手动执行的步骤；本次整理没有执行这些操作。先创建上述**空的GitHub仓库**，复制它的HTTPS地址。

在Windows PowerShell中进入本地`fermiflow-n6-study`目录。以下地址中的`YOUR_GITHUB_USERNAME`必须替换成你的GitHub用户名；不要原样执行占位地址。

```powershell
# 在资源管理器中打开fermiflow-n6-study文件夹后，右键“在终端中打开”。
python "tools/verify_package.py"
git init -b main
git add .
git status
git commit -m "Add N6 ODE flow study and results"
git remote add origin "https://github.com/YOUR_GITHUB_USERNAME/fermiflow-n6-study.git"
git push -u origin main
```

登录按GitHub/Git Credential Manager的认证提示进行。不要把访问令牌写进README、源码或远端URL。

## 后续更新

先在新输出目录完成实验和独立评估，再补充结果、图和结论；保留已有记录以便追溯。修改文件后原SHA清单会失效，需要重新生成对应清单并重新校验，不能沿用旧的“校验通过”记录。

官方参考：[网页添加文件](https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository)、[上传本地代码](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github)。
