# 任务 2：装甲板识别与四装甲板整车 EKF 建模

本项目完成以下任务：

1. 检测机器人装甲板；
2. 使用四块装甲板的几何关系建立整车模型；
3. 使用 EKF 估计整车状态并预测 0.1 s 后的装甲板位置；
4. 输出可视化结果：**绿色框为当前帧识别到的装甲板，红色框为 0.1 s 后的预测位置**。

实现语言为 Python，图像处理使用 OpenCV，滤波/优化使用 NumPy 与 SciPy。仓库根目录的 `CMakeLists.txt` 提供构建入口与 `check` / `demo` / `render` 三个目标。

## 提交内容对照

| 第一次作业要求 | 本项目对应文件 |
|---|---|
| 源码 | `src/armor_ekf/`、`src/tools/` |
| 测试图像 | `test_images/`（从原始测试视频中抽取的原始帧） |
| 结果图像 | `results/preview_*.jpg`、`results/preview_grid.jpg`、`results/video*_armor_ekf.mp4` |
| CMakeLists | `CMakeLists.txt` |
| 使用 OpenCV 实现 | 检测、绘制、视频读写均使用 OpenCV |

## 目录结构

```
.
├── CMakeLists.txt
├── README.md
├── SUBMISSION.md
├── requirements.txt
├── data/
│   └── detections.pkl          # 已提取好的逐帧检测结果（可选，用于快速复现）
├── src/
│   ├── armor_ekf/
│   │   ├── detection.py        # 蓝色灯条提取、装甲板配对
│   │   ├── model.py            # 四装甲板几何与投影
│   │   ├── ekf.py              # 8 维 EKF、数据关联、NIS 门限
│   │   └── pipeline.py         # 跟踪流程与 0.1 s 预测验证
│   └── tools/
│       ├── extract_detections.py
│       ├── render_task2.py     # 生成标注视频、预览图、指标、轨迹 CSV
│       ├── check_env.py        # 环境自检
│       └── run_still_demo.py   # 单张测试图检测演示
├── test_images/                # 原始测试帧
├── results/                    # 结果图、结果视频、指标与轨迹
└── test_videos/                # 本地放置原始视频（不提交大文件）
```

> 原始测试视频较大（约 547 MB 和 979 MB），没有直接提交到 GitHub；仓库提供从视频抽取的原始测试帧，以及完整结果视频/结果图。需要重新运行完整视频流程时，把两个原始 `.avi` 文件放入 `test_videos/`，文件名见下方“复现”。

## 方法概要

### 1. 装甲板检测

- 提取蓝色 LED 灯条：`B > 135`、`B - R > 55`、`B - G > 15`，连通域筛选高度、宽度、长宽比、填充率；
- 对灯条进行配对，要求灯条间距/高度比、上下错位、高度差和倾斜角满足约束；
- 最多输出 2 块完整装甲板，得到 `(u, v, h, gap)` 观测；
- 角点视角下只有一根侧板灯条的不完整装甲板不输出。

### 2. 四装甲板整车模型

四块装甲板按 `k = 0,1,2,3` 排布，相邻板相差 90°，上下交替安装：

- 相机内参：`f = 1000`、`cx = 720`、`cy = 540`；
- 转台半径：`0.21065 m`；
- 高低板高度偏置：`±0.03024 m`；
- 板尺寸：`0.185 × 0.084 m`；
- LED 灯条高度：`0.060 m`，灯条间距：`0.135 m`。

对第 `k` 块板，令 `a = yaw + k*pi/2`：

```
C = [X + r*sin(a), Y + h_k, Z + r*cos(a)]
u = cx + f*Cx/Cz
v = cy + f*Cy/Cz
h = f*bar_h/Cz
gap = |project(C + 0.5*led_gap*t) - project(C - 0.5*led_gap*t)|
t = [cos(a), 0, -sin(a)]
```

### 3. EKF

状态：

```
x = [X, Y, Z, vX, vY, vZ, yaw, omega]^T
```

- 运动模型：位置恒速、`yaw` 恒角速度；
- 观测：检测到的装甲板 `[u, v, h, gap]`；
- 数据关联：匈牙利算法 + 背向惩罚 + 卡方门限；
- 更新：Joseph 形式协方差更新；
- 初始化：`gap` 方程的两个角度根分别试跟踪 90 帧，选择 NIS/漏检更优者；本文两段视频都选中 future 根；
- 主要参数：`sigma_u=3.5px`、`sigma_v=2.5px`、`sigma_h=0.9px`、`sigma_gap=6px`、`q_trans=0.25`、`q_alpha=0.1`、`gate_chi2=60`。

0.1 s 预测直接使用当前状态外推，再把同一块物理装甲板投影回图像，得到红色框。

## 结果

| 指标 | 视频 0 | 视频 1 |
|---|---:|---:|
| 帧数（150 fps） | 5015 | 8911 |
| 有检测帧 | 5011 | 8911 |
| 检测装甲板总数 | 6302 | 11309 |
| EKF 更新率 | 99.60% | 100.00% |
| 平均 NIS | 2.27 | 1.10 |
| 最终角速度 | -7.49 rad/s | -7.43 rad/s |
| 0.1 s 预测中心误差中位数 | 9.33 px | 9.00 px |
| 0.1 s 预测误差 ≤20 px 比例 | 90.3% | 99.1% |

结果文件：

- `results/preview_grid.jpg`：四个典型帧的 2×2 预览；
- `results/preview_video0_f*.jpg`、`results/preview_video1_f*.jpg`：单帧高清预览；
- `results/video0_armor_ekf.mp4`、`results/video1_armor_ekf.mp4`：完整标注视频；
- `results/metrics.json`、`results/tracks_video*.csv`：指标和逐帧状态。

## 复现

环境：Python 3.8+、`opencv-python`、`numpy`、`scipy`、`ffmpeg`。

```bash
# 1) 环境与文件自检
python3 src/tools/check_env.py

# 2) 单张测试图像检测演示（不需要原始视频）
python3 src/tools/run_still_demo.py \
  --image test_images/video0_frame00600.jpg \
  --out results/still_demo.jpg

# 3) 使用 CMake 检查
cmake -S . -B build
cmake --build build                # 运行 check
cmake --build build --target demo  # 运行单图检测
```

完整视频/渲染复现：把两个原始视频放到 `test_videos/`，文件名如下：

```
2026-12-09_23-27-42_1796830062206667_0000_g1.avi
2026-12-09_23-25-54_1796829954202061_0000_g1.avi
```

然后运行：

```bash
cmake --build build --target render
# 或：
python3 src/tools/render_task2.py --video-dir test_videos --out-dir results
```

如果要重新提取检测结果：

```bash
python3 src/tools/extract_detections.py --video-dir test_videos
```

> `data/detections.pkl` 已包含直接运行渲染所需的逐帧检测结果，因此不重新提取也可以直接执行 `render_task2.py`。

## 说明与限制

- 检测阈值针对本项目视频中的蓝色 LED 装甲板标定；
- 装甲板接近侧对视角时，预测框会变窄成细条，这是投影几何的真实结果；
- 车辆运动模型为相机坐标下恒速 + 恒角速度；本视频中车辆几乎原地旋转，角速度约 `-7.4 rad/s`；
- 假设相机固定，如果相机运动需要增加相机位姿状态；
- 由于本项目核心算法为 Python，`CMakeLists.txt` 使用 `add_custom_target` 调用 Python/OpenCV 脚本，并没有 C++ 编译目标；如需 C++ 版本需要另行移植。
