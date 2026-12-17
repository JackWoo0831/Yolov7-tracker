# BoostTrack++ 与 ARC-SORT 在线跟踪

在项目根目录运行。下面的示例使用 Ultralytics 检测器，请将视频和检测器权重换成本地文件。ARC-SORT 需要 Python 3.10 及以上版本，已在 `requirements.txt` 中按 Python 版本声明。已有环境可以单独安装。

```bash
python -m pip install arcsort==0.1.1
python tracker/track_demo.py --obj demo.mp4 --detector yolo_ultra --detector_model_path weights/best.pt --tracker boosttrackpp
python tracker/track_demo.py --obj demo.mp4 --detector yolo_ultra --detector_model_path weights/best.pt --tracker arcsort --arcsort_preset dancetrack --reid
```

`tracker/track.py` 使用相同的跟踪参数，数据集路径由 `tracker/config_files/<dataset>.yaml` 指定。`--arcsort_preset` 只选择算法参数，不会选择或下载数据集。

## 参数

| 参数 | BoostTrack++ | ARC-SORT |
|---|---|---|
| `--tracker` | `boosttrackpp` 或 `boosttrack++` | `arcsort` |
| `--kalman_format` | 省略时使用 `boosttrack` | 省略时使用 `imm` |
| `--conf_thresh_low` | 0.1，保留低分候选供分数提升 | 0.1，保留低分候选供二次关联 |
| `--conf_thresh` | 0.6，数据集名为 `mot20` 时为 0.4 | 0.6 |
| `--init_thresh` | 默认跟随高阈值，作用于提升后的分数 | 0.7 |
| `--cmc_method` | `ecc` | `sparse` |
| `--track_buffer` | 30 | 30 |
| `--reid` | 默认关闭 | 默认关闭，开启后可使用延迟身份纠错 |

两者共享[输入和轨迹管理](../tracker/trackers/classwise_tracker.py)。检测框采用原图坐标 `[left, top, width, height, score, class]`。不同类别分别关联，同一视频的 ID 跨类别唯一。每帧只计算一次相机运动，空帧也推进预测与失配计数。两者还支持 `--cmc_method none`、`orb`、`sift` 和 `ecc`。固定相机可用 `none`。

开启 `--reid` 时复用项目的裁剪、归一化和模型加载，默认使用 `weights/osnet_x0_25.pth`。可通过 `--reid_model`、`--reid_model_path` 和 `--reid_crop_size H W` 修改。该模型与作者评测使用的领域专用权重不同。两者均遵循项目的帧率和缓存配置，未硬编码上游按视频名设置的存活时间。

## BoostTrack++

依据 [论文](https://arxiv.org/abs/2408.13003) 与 [官方源码 fb5bfc3](https://github.com/vukasin-stanojevic/BoostTrack/tree/fb5bfc3a8f067476565e753b3a73df4d757c9d03/tracker) 实现。[许可证](licenses/BoostTrack.txt)随项目保留。

- [滤波器](../tracker/trackers/kalman_filters/boosttrack_kalman.py)基于项目的 FilterPy 封装。状态为中心坐标、高度、宽高比及其四个速度。初始方差为前四维 10、后四维 10000。过程噪声方差分别为 1 和 0.01，观测噪声方差为 `[1, 1, 10, 0.01]`。关联时用预测协方差 P 的对角项计算马氏距离平方，按每条轨迹在检测维度做 softmax，超过 13.2767 的相似度置零。
- [关联流程](../tracker/trackers/boosttrack_tracker.py)先做 ECC 和预测。DLO 融合 Soft BIoU、形状和运动相似度，执行软分数提升与随失配时间变化的阈值提升。DUO 对远离现存轨迹的低分候选保留邻域最高分。随后一次分配，按 IoU 与可选的外观相似度做最终筛选。
- 默认沿用[作者发布结果的形状相似度](https://github.com/vukasin-stanojevic/BoostTrack#readme)，宽、高差均除以最大宽度。加 `--s_sim_corr` 可切换到论文公式，高度差除以最大高度。
- 内部使用作者的轨迹置信度衰减。为保持项目输出语义，轨迹的 `score` 保存提升后的检测分数。官方返回值最后一列使用轨迹置信度。

## ARC-SORT

依据 [论文](https://arxiv.org/abs/2610.22306) 和 [官方源码 0fe370d](https://github.com/Athlitix/arcsort/tree/0fe370dbcc0db06e49d4a02757257ad9e0ebfb31/arcsort)，[适配器](../tracker/trackers/arcsort_tracker.py)按需加载 [arcsort 0.1.1](https://pypi.org/project/arcsort/0.1.1/)。其余跟踪器无需导入该包。

- 由官方在线核心执行恒速、恒加速度和协调转弯三个模型的交互多模型滤波（IMM）、不确定性自适应扩展 IoU、低分框二次关联、相机运动补偿下的遮挡重更新和身份纠错。适配层按纠错后的 ID 生成项目轨迹，不重复滤波。
- `--arcsort_preset sportsmot` 为默认值。`--arcsort_preset dancetrack` 使用另一套官方预设，扩展尺度从 2 调整到 1。
- [0.1.1 的默认输出](https://github.com/Athlitix/arcsort#readme)为当前匹配的检测框。加 `--arcsort_output_box kalman` 使用论文 v1 的滤波框。两种模式都使用 IMM 预测和关联。

## 验证范围

```bash
python -m unittest discover -s tests -v
```

[回归测试](../tests/test_boost_arc.py)覆盖滤波计算、低分恢复、关联门控、分类别计时、ReID 裁剪和两个 ARC-SORT 预设的逐帧输出。未安装 `arcsort` 时会跳过 ARC-SORT 测试。

开发时另用两组各 120 帧的单类别合成序列与上述官方版本逐帧比对，包含交叉、漏检、空帧和位置突变。每组运行 9 种配置，比较每帧 ID 到四角坐标的映射。开启外观的对照使用相同的合成特征。各帧 ID 一致，BoostTrack++ 最大坐标差小于 1e-9 像素，ARC-SORT 坐标一致。两个脚本另以模拟检测和真实 OSNet 权重验证了多类别结果写入。

本次仅接入在线跟踪，未运行离线插值、轨迹合并或公开数据集评测。上述验证没有测量 HOTA、IDF1 或实际检测器吞吐量。
