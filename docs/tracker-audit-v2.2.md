# v2.2 跟踪算法核查与选型

核查基线为 `v2.1` 的 `69f9f3e`，覆盖 `track.py` 和 `track_demo.py` 注册的 13 个 tracker 及可选 ReID 分支。下文区分了可复现的缺陷、项目保留的算法变体和待实测的候选方案。

## 对结果影响最大的改动

1. **恢复低分框。** 原先两个入口都把 `conf_thresh` 传给检测器，默认分数 0.15 的框在跟踪前就会被 0.2 的阈值删除。现在使用低分框的 9 个 tracker 先按较低阈值检测，再在跟踪器内分流。低分区间为 `(conf_thresh_low, conf_thresh)`，等于高阈值时归入高分组。YOLOX 空帧也会以 `(0, 6)` 传给跟踪器，并使用命令行指定的 NMS 阈值。
2. **修正门控。** [共享滤波器](../tracker/trackers/kalman_filters/base_kalman.py) 原先用 `HPHᵀ` 计算马氏距离，缺少观测噪声。现在用 `S = HPHᵀ + R`，用 Cholesky 分解求平方距离。动态 R 按预测框计算，不能直接读 FilterPy 中默认的单位矩阵。DeepSORT 和 StrongSORT 的位置门控也按二维计算。ByteTrack、BoT-SORT 的常规 IoU 匹配不调用这个门控。
3. **恢复预测与观测的分工。** 之前 OC-SORT 和 HybridSORT 在预测后仍用上次观测做首轮匹配，丢失后又无法进入最后观测匹配。现在首轮用预测框，恢复阶段用真实历史观测。两种滤波器在首次漏检的先验处保存状态和协方差，重现时按中心和宽高插值，HybridSORT 还插值置信度。只重放漏检帧，真实端点更新一次。这一点有意区别于[上游 OC-SORT 的 unfreeze 和外层 update](https://github.com/noahcao/OC_SORT/blob/master/trackers/ocsort_tracker/kalmanfilter.py) 中可能重复使用端点的流程。
4. **修正匹配方向和索引。** [matching.py](../tracker/trackers/matching.py) 中候选运动向量原来反向，同向运动得分约为 −0.5，修复后约为 +0.5。Deep OC-SORT 按余弦相似度奖励外观一致的候选。TrackTrack 使用按置信度加权的角度代价。TrackTrack 第二轮使用剩余检测的局部索引，ImproAssoc 使用高低分拼接后的索引。
5. **统一恢复和删除。** 重激活走对应轨迹的正常更新，刷新时间、观测、外观及框尺寸。原来本帧删除的轨迹还会留在下一帧候选池，现在当帧移除。ReID 更新读取新检测特征，ByteTrack 和 BoT-SORT 低分框没有特征时只更新运动状态。

## 逐项比对

省略 `--kalman_format` 即使用下表默认值。显式选项仍有优先权。不同滤波器的观测维度和参数不通用，尤其不要给使用 8 维 xywh 相机补偿的跟踪器传入 7 维 SORT 状态。

| 跟踪器与原始依据 | 默认模型 | 核查结果及保留差异 |
|---|---|---|
| [SORT](https://github.com/abewley/sort/blob/master/sort.py) | sort | 7 维面积、宽高比模型的 F/H、初始 P、Q、R 及面积保护与作者实现一致。保留本项目的确认、丢失和去重流程，首轮代价上限 0.9 对应 IoU 约 0.1，与原版默认 0.3 不同。 |
| [DeepSORT](https://github.com/nwojke/deep_sort/blob/master/deep_sort/kalman_filter.py) | byte | xyah 模型对齐。丢失时保留高度速度，级联深度随缓存长度变化。仍使用项目的两步确认机制。 |
| [ByteTrack](https://github.com/FoundationVision/ByteTrack/blob/main/yolox/tracker/byte_tracker.py) | byte | [KF](https://github.com/FoundationVision/ByteTrack/blob/main/yolox/tracker/kalman_filter.py) 预测与更新通过数值比对。保留自定义初始化阈值、可选分数融合及额外 ReID 分支。 |
| [BoT-SORT](https://github.com/NirAharon/BoT-SORT/blob/main/tracker/bot_sort.py) | bot | [xywh KF](https://github.com/NirAharon/BoT-SORT/blob/main/tracker/kalman_filter.py) 通过比对。共享 GMC 的特征掩膜原先把 tlwh 当作两角坐标，ECC 固定使用首帧且没有还原平移尺度。现改为相邻帧、恢复原图尺度，ECC 使用 3×3 平滑，估计失败回退单位变换。 |
| [C-BIoU](https://arxiv.org/abs/2211.14317) | 无 KF | 原来两次观测间的位移除以样本数，更新后还可能返回旧预测。现在用实际帧差估速，匹配后返回新框。 |
| [OC-SORT](https://github.com/noahcao/OC_SORT/blob/master/trackers/ocsort_tracker/ocsort.py) / [Deep OC-SORT](https://github.com/GerardMaggiolino/Deep-OC-SORT/tree/main/trackers/integrated_ocsort_embedding) | ocsort | 恢复 [ORU、OCM、OCR](https://openaccess.thecvf.com/content/CVPR2023/papers/Cao_Observation-Centric_SORT_Rethinking_SORT_for_Robust_Multi-Object_Tracking_CVPR_2023_paper.pdf) 路径，按预测后的帧龄取历史。ReID 模式修复相似度和 EMA，按行列前两名分差加权。仍是共享 7 维模型的变体，未移植 Deep OC-SORT 的独立运动模型和相机补偿。 |
| [StrongSORT](https://github.com/dyhBUPT/StrongSORT/blob/master/deep_sort/kalman_filter.py) | strongsort | [论文式 9](https://arxiv.org/pdf/2202.13514) 对 R 乘 `1-c`，作者实现对标准差乘 `1-c`。本项目沿用作者实现，即更新时用 `(1-c)²R`，门控用未缩放 R。没有完整复现 ECC、AFLink、GSI 流程。 |
| [SparseTrack](https://github.com/hustvl/SparseTrack/blob/main/tracker/sparse_tracker.py) | bot | 保留伪深度分层。修复 DCM 高分阶段和待确认轨迹忽略 `--fuse_detection_score` 的问题，低分阶段仍只看 IoU。 |
| [UCMCTrack](https://github.com/corfyi/UCMCTrack/blob/HEAD/detector/mapper.py) | ucmc | [地面 KF](https://github.com/corfyi/UCMCTrack/blob/HEAD/tracker/kalman.py) 的 Q 为 `G diag(wx,wy) Gᵀ`。修复一维向量逐元素乘法造成的雅可比错误，改用外积。像素横纵误差均按框高缩放并分别限幅。标定按实例保存，dt 取构造参数帧率的倒数，命令行仍默认 30 FPS。仍需外部标定，未接入逐帧地面 CMC。 |
| [HybridSORT](https://github.com/ymzis69/HybridSORT/blob/master/trackers/hybrid_sort_tracker/hybrid_sort.py) | hybridsort | 9 维 xysca + 四个速度项与上游相符。恢复[含分数的重更新](https://github.com/ymzis69/HybridSORT/blob/master/trackers/hybrid_sort_tracker/kalmanfilter_score_new.py)，分开存储实际分数和线性预测分数。当前实现未提供 HybridSORT-ReID。 |
| [ImproAssoc](https://openaccess.thecvf.com/content/CVPR2023W/E2EAD/papers/Stadler_An_Improved_Association_Pipeline_for_Multi-Person_Tracking_CVPRW_2023_paper.pdf) | bot | 拼接矩阵采用高分代价上限 0.65，低分按 0.65/0.19 缩放。遮挡初始化只和本帧更新的轨迹比较。未启用 ReID 时只使用几何信息。 |
| [TrackTrack](https://github.com/kamkyu94/TrackTrack/tree/HEAD/3.%20Tracker/trackers) | tracktrack | 新增[专用 KF](../tracker/trackers/kalman_filters/tracktrack_kalman.py)，初始标准差按尺寸乘 2 和 10，按预测尺寸形成 Q，更新用 `(1-c)R`。修正 CMC 顺序、速度权重、分数与特征更新。显式 `bot` 仍使用 BoT 滤波器。建议 `--nms_thresh 0.95 --reid`，内部二次 NMS 近似上游双路检测，未复现离线后处理。 |
| [FastTracker](https://github.com/Hamidreza-Hashempoor/FastTracker/blob/HEAD/yolox/tracker/fasttracker.py) | byte | 补齐初始化和恢复时的状态历史。保留源码首个遮挡帧计数两次的行为，避免改变既有超时参数含义。默认没有道路 ROI，未验证自定义 ROI 修复。 |

## 验证与范围

在项目根目录安装常规跟踪依赖和匹配的 PyTorch、torchvision 后运行 `python -m unittest discover -s tests -v`。[测试](../tests/test_tracking.py) 使用合成检测和固定外观特征，不需要下载模型。覆盖轨迹生命周期、低分恢复、空帧、余弦相似度、运动方向、残余索引、两次遮挡重放、门控、噪声缩放、ECC 和地面投影有限差分。

另在 Python 3.11、FilterPy 2.0.0、NumPy 2.4.6 的 CPU 环境执行了以下核查。

- 直接与作者的滤波器做 30 步预测和更新。初始中心为 (120,80)，高 80，宽 40 或比例 0.5。第 i 步对四维量测加 `[2i, 3sin(i), 0.05cos(i), sin(i)]`，StrongSORT 置信度为 0.7。下表是各元素最大绝对误差，门控在每次更新前计算。TrackTrack 独立序列初值为 (110,80,30,60)，增量为 `[2i,sin(i),cos(i),sin(i)]`，置信度为 0.7。

| 作者模型 | 状态 | 协方差 | 修复前门控距离 | 修复后门控距离 |
|---|---:|---:|---:|---:|
| ByteTrack / DeepSORT | 6.7e-16 | 1.8e-14 | 6.115 | 6.9e-16 |
| BoT-SORT | 6.7e-16 | 1.8e-14 | 0.180 | 7.0e-16 |
| StrongSORT | 1.1e-15 | 3.7e-14 | 9.413 | 1.2e-15 |
| TrackTrack | 1.1e-12 | 8.9e-11 | 未用 | 未用 |

- 13 个 tracker 各运行 120 帧合成交叉运动，最多 7 个目标，随机漏检。检查同一帧内活动与丢失集合无重复 ID，输出坐标有限、宽高为正。该检查不能判定跨帧身份是否正确。
- 用仓库的 OSNet x0.25 权重和合成图像跑通 DeepSORT、StrongSORT、ByteTrack、BoT-SORT、OC-SORT、TrackTrack、ImproAssoc。分类头尺寸不匹配被跳过，使用特征输出。已知每帧水平右移 2 像素的测试中，ORB、SIFT、ECC 两次估计的水平误差均低于 0.01 像素。
- 本机没有配置路径下的 MOT17、VisDrone、UAVDT 数据和对应检测权重。没有验证真实检测器端到端推理、TensorRT 或数据集指标。当前按类别联合匹配，初始化后类别固定，多类别场景有跨类错配风险。比较 VisDrone 结果前建议单独评估按类门控。

## 候选方案与接入进度

后续更新中，v2.2 已接入 BoostTrack++ 和 ARC-SORT 的[在线跟踪流程](boosttrack-arcsort.md)。下表保留最初的选型依据。

以下均为作者报告值，检测器、训练数据和后处理不同，不能直接相减作为本项目的预期提升。

| 建议顺序 | 方法与证据 | 适用场景和接入成本 |
|---|---|---|
| 1 | [BoostTrack++ 论文](https://arxiv.org/abs/2408.13003) · [代码](https://github.com/vukasin-stanojevic/BoostTrack) | MOT17 / MOT20 测试 HOTA 66.6 / 66.4。适合补齐通用行人基线。复用低分检测、ReID 与 GMC，增加置信度提升和单阶段匹配。分别报告在线、插值结果。 |
| 2 | [OA-SORT，2026](https://arxiv.org/abs/2603.06034) | DanceTrack 测试 HOTA 63.1、IDF1 64.2。无需训练，适合把遮挡建模、位置偏移和速度修正分步接入 OC-SORT。尚未核实作者公开实现，复现成本高于直接移植。 |
| 3 | [ARC-SORT 预印本，2026](https://arxiv.org/abs/2610.22306) · [代码](https://github.com/Athlitix/arcsort) | 适合运动相机和快速变向。交互多模型滤波可单独实验。作者 0.1.1 的 SportsMOT / DanceTrack 测试 HOTA 83.04 / 63.06 含插值和离线合并。先测在线核心，单列后处理。 |
| 4 | [CAMELTrack](https://github.com/TrackingLaboratory/CAMELTrack) | 学习式在线关联。DanceTrack 的框与外观模型 HOTA 66.1，加入关键点后 69.3。需要专用权重、特征及历史输入适配，建议作为可选依赖。 |

如果以 UAVDT、VisDrone 为主，优先测试 ARC-SORT 的相机补偿和运动模型。[AMOT 论文](https://arxiv.org/abs/2508.01730)及[代码](https://github.com/ydhcg-BoBo/AMOT)也值得对照，作者报告 VisDrone2019 / UAVDT 测试 IDF1 为 61.4 / 74.7。它采用联合检测和嵌入架构，依赖特征图，无法只用当前六列检测输入复现。

建议先缓存同一检测器的低阈值输出，固定序列、帧率和类别处理，用 TrackEval 对比 HOTA、AssA、DetA、IDF1、IDSW。计时分开列出关联、ReID 和端到端 FPS。TrackTrack 额外保留宽松 NMS 输入。将 v2.1、仅调整检测入口、完整 v2.2 和新算法分别评测，以分离恢复低分框与关联策略带来的变化。
