# GitHub 发布与更新

## 首次发布

1. 在 GitHub 创建空仓库（例如 `picture-ai`），选择 `Public`。不要勾选初始化 README、`.gitignore` 或 License，本项目已经自带这些文件。
2. 在项目目录确认提交的文件和署名。可在 [GitHub 邮箱设置](https://github.com/settings/emails) 获取个人 `noreply` 提交地址，这样公开提交不会暴露私人邮箱。

   ```powershell
   git config --local user.name "你的 GitHub 用户名或公开署名"
   git config --local user.email "从 GitHub 邮箱设置复制的 noreply 地址"
   git status --short
   git diff --cached --stat
   git diff --cached --name-only
   ```

3. 确认暂存区只有要公开的文件，然后创建首次提交并推送。将以下地址替换为你新建仓库的 HTTPS 地址；首次推送可能需要在浏览器登录 GitHub。

   ```powershell
   git commit -m "Initial release of Picture AI"
   git remote add origin https://github.com/YOUR-USERNAME/picture-ai.git
   git push -u origin main
   ```

当前仓库采用 `main` 分支。已忽略模型、Python 虚拟环境、日志、备份和私人样图，不要用 `git add -f` 把这些内容强制加入。新增示例图片前应确认再分发授权和隐私。

## 以后更新

1. 修改源码，并按 README 运行测试。
2. `git status --short` 查看变动，用 `git add <文件路径>` 逐项暂存计划发布的文件。
3. 审查 `git diff --cached`，然后执行 `git commit -m "描述本次修改"` 和 `git push`。功能变更时同步更新 README。

参考：[GitHub 官方首次推送指南](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github)、[设置提交邮箱](https://docs.github.com/en/account-and-profile/how-tos/email-preferences/setting-your-commit-email-address)。
