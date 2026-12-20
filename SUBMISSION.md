# 任务 2 提交步骤（按第一次作业要求）

第一次作业 Readme 的提交要求是：

- 使用 OpenCV 实现；
- 提交 **源码 + 测试图像 + 结果图像 + CMakeLists**；
- 上传到自己的 GitHub，项目设置为 **Public**；
- 把仓库链接发到 `2317529336@qq.com`。

本目录已经按这个要求整理好，可以直接作为 Git 仓库推送。

## 0. 先检查提交内容

本目录应包含：

```
CMakeLists.txt
README.md
SUBMISSION.md
src/armor_ekf/            # 核心算法源码
src/tools/                # 提取、渲染、演示脚本
test_images/              # 测试图像
results/                  # 结果图像、结果视频、指标
data/detections.pkl       # 可选：已提取检测结果
```

已经用 CMake 检查过：

```bash
python3 src/tools/check_env.py
cmake -S . -B build
cmake --build build
cmake --build build --target demo
```

## 1. 在 GitHub 创建公开仓库

1. 登录 <https://github.com>；
2. 右上角 `+` → `New repository`；
3. Repository name 填例如 `task2-armor-ekf`；
4. 选择 **Public**；
5. **不要**勾选 “Add a README file”（本地已经有 README，避免冲突）；
6. 点击 `Create repository`。

## 2. 在本地初始化 Git 并提交

在 Windows PowerShell 或 Git Bash 中执行（路径可按实际位置调整）：

```powershell
cd C:\Users\Administrator\Documents\deepseek-harness\default-workspace\task2_armor_ekf\submission

git init
git config user.name "你的名字或GitHub用户名"
git config user.email "你的邮箱"

git add .
git status
git commit -m "Task2: armor detection + EKF + 0.1s prediction"
git branch -M main
```

注意：`.gitignore` 已经排除了 `build/`、`__pycache__/` 和 `test_videos/*.avi`，所以不会被提交。

## 3. 关联远程仓库并推送

把下面地址中的 `<你的用户名>` 换成自己的 GitHub 用户名：

```powershell
git remote add origin https://github.com/<你的用户名>/task2-armor-ekf.git
git push -u origin main
```

第一次推送会弹出 GitHub 登录窗口，按提示用浏览器授权即可。如果使用 PAT（Personal Access Token），密码处粘贴 token，不要粘贴 GitHub 登录密码。

如果之前已经添加过 remote，用下面命令修改：

```powershell
git remote set-url origin https://github.com/<你的用户名>/task2-armor-ekf.git
```

## 4. 检查仓库是否为 Public

用浏览器无痕/隐身窗口打开：

```
https://github.com/<你的用户名>/task2-armor-ekf
```

确认：

- 页面顶部显示 `Public`；
- 能看到 `src/`、`test_images/`、`results/`、`CMakeLists.txt`、`README.md`；
- 打开 `results/preview_grid.jpg` 能看到绿色/红色框的可视化结果。

## 5. 发送提交邮件

收件人：`2317529336@qq.com`

主题示例：

```
视觉任务2提交 - 姓名 - 学号
```

正文模板：

```
老师您好：

这是任务2的提交链接：
https://github.com/<你的用户名>/task2-armor-ekf

仓库已设置为 Public，包含：
1. 源码（src/）
2. 测试图像（test_images/）
3. 结果图像与结果视频（results/）
4. CMakeLists.txt

任务2实现内容：装甲板识别、四装甲板整车 EKF 建模、0.1 s 位置预测与可视化。

姓名：
学号：
日期：
```

> 第一次作业 Readme 中的截止日期是 11.30；本次任务的实际截止时间请以群通知为准。

## 6. 如果大视频推送失败

`results/video1_armor_ekf.mp4` 约 84 MB，`results/video0_armor_ekf.mp4` 约 48 MB，单个文件都低于 GitHub 的 100 MB 限制，但推送会比较慢，GitHub 也可能给出 “文件大于 50 MB” 的提示。

如果推送失败或不想传大视频，可以只保留结果图片（第一次作业要求的是“结果图像”，预览图已经满足）：

```powershell
git rm --cached results/video0_armor_ekf.mp4 results/video1_armor_ekf.mp4
git commit -m "Keep preview images only for submission"
git push
```

也可以把两个视频放到 GitHub Releases，然后在 README 中补充下载链接。
