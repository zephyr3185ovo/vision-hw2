# 原始测试视频（不提交到 GitHub）

由于原始视频体积较大，仓库只提交从视频抽取的测试帧（`test_images/`）。

如果需要重新运行完整检测与渲染流程，请把以下两个原始视频放到本目录：

- `2026-12-09_23-27-42_1796830062206667_0000_g1.avi`
- `2026-12-09_23-25-54_1796829954202061_0000_g1.avi`

然后执行：

```bash
python3 src/tools/extract_detections.py --video-dir test_videos
python3 src/tools/render_task2.py --video-dir test_videos --out-dir results
```

如果只是复现现有的结果视频/结果图，直接使用仓库里的 `data/detections.pkl` 即可，不需要原始视频。
