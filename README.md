# Badminton Rally Scan

羽毛球比赛视频的**回合切分 + 击球检测**工具链，附带一个本地网页标注器（人工标注 ↔ 自动结果对照）。

> 本仓库只包含代码、信号特征与**人工标注数据**。视频、模型权重、中间计算结果不入库（见 `.gitignore`）。

## 思路

```
[视频] ffmpeg → 10fps 640×360 灰度 → 帧差(0.3s) → 近场/全场运动量
[音频] ffmpeg → 16k 单声道 → STFT(24ms/10ms) → 4 频段自适应抬升 → strength
                    ↓
       音频击球候选（strength 阈值 + 时间去重）
                    ↓
       运动门控（近场有动作才算击球，挡掉邻场击球声）
                    ↓
       链式分段（间隔先验切回合 + 边缘吸收 + 谷底切分）
                    ↓
       回合片段 / 击球时刻 → 前端时间轴 + 导出 CSV
```

- 球轨迹侧基于 [TrackNetV3](TrackNetV3-master)（ONNX 推理，`ov_infer*.py`）。
- 回合与击球侧基于音视频信号（`rally_stream.py`、`rally_detect.py`、`sig_*.py`）。
- 当前机标击球召回约 51%（±0.35s），改进方向见 [`改进机标算法.md`](改进机标算法.md)。

## 主要文件

| 文件 | 作用 |
| --- | --- |
| `app_server.py` | 本地服务：Range 流式播放、HEVC→H.264 代理、状态持久化、流式自动检测、标注导出 |
| `index.html` | 标注器主界面（时间轴、回合/击球编辑、自动检测进度） |
| `rally_stream.py` | 流式回合检测 v7（音频候选 + 运动门控 + 链式分段） |
| `rally_detect.py` | 批处理版回合检测 |
| `eval_hits.py` / `hit_gap.py` | 击球检测评测（召回/精确/间隔分布） |
| `make_timeline.py` / `timeline.html` | 信号时间轴可视化 |
| `ov_infer.py`, `ov_infer_roi.py` | TrackNetV3 ONNX 推理（全场 / ROI） |
| `launch_annotator.py`, `run_annotator.bat` | 一键启动本地标注器 |
| `TrackNetV3-master/` | 上游 TrackNetV3 源码（训练/预测/评测） |

## 数据

- `manual_labels/annot_*.csv` — **人工标注的回合区间**（start_s / end_s / duration_s / 视频来源），用于评测机标算法。
- `app_state.json` — 标注器状态：每个视频的播放位置、人工标记、自动检测结果。
- `sig/` — 音频/运动信号特征（`audio*.csv`、`segments.json`、`stream_signals`）与击球候选。
- `pred/`、`out*/`、`rallies.csv` — 球轨迹预测与检测结果。

## 运行

```bash
pip install -r requirements.txt      # numpy / opencv-python / openvino
python launch_annotator.py           # 或双击 run_annotator.bat
```

另需系统里有 `ffmpeg`（解码、音频抽取、HEVC 代理转码）。

标注器默认监听本机端口，浏览器打开后选择本地视频即可开始标注。

## 未入库的大文件

视频、`ckpts*.zip`、`tracknet.onnx` / `tracknet.bin`、`*.npy` / `*.pkl` 中间特征、调试截图均被 `.gitignore` 排除。需要时请自行放入对应目录，或用 Git LFS 另行管理。
