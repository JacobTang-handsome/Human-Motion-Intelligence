# 依赖、许可及技术选择

## 本地实际验证环境

| 依赖 | 已验证版本 | 软件许可和用途 |
|---|---|---|
| CPython | 3.12 | PSF，Mac arm64 |
| NumPy | 2.5.2 | BSD-3-Clause，矩阵和几何 |
| SciPy | 1.18.1 | BSD-3-Clause，非线性细化、姿态插值、稀疏拟合 |
| OpenCV contrib Python wheel | 5.0.0.93，cv2 5.0.0 | OpenCV Apache-2.0，棋盘格、ArUco 及针孔模型。wheel 含第三方编解码组件，随产品分发时按实际 wheel 清单核查 |
| PyAV | 18.1.0 | BSD-3-Clause，解码及原始时间戳。FFmpeg 许可取决于构建和编解码组件 |
| Pose2Sim | 0.10.49 | BSD-3-Clause，官方人体检测、关联、同步、三角化及 TRC/C3D |
| RTMLib | 0.0.16 | Apache-2.0，ONNX 人体检测与 RTMPose 推理 |
| ONNX Runtime | 1.29.0 | MIT，CPU 推理 |
| OpenSim | 4.6 | Apache-2.0，本次实读 TRC。OpenSim 模型、自带样例和实际引用资产分别检查 |
| 回放 | HTML Canvas、原生 JS 和 Video | 无第三方 Web 依赖 |

已在本地缓存环境验证版本。OpenCV 和 PyAV 同时加载时，本机 FFmpeg 动态库报告同名 Objective-C 类警告，本次解码和检测成功。对外发布前需要在目标系统验证二进制分发、速度档位与编解码器。Pose2Sim/RTMLib 的可选依赖可能同时解析到多个 OpenCV wheel，建议单独环境复现上游。

## 候选与选择

| 路线 | 高速运动和遮挡 | 计算与 v0.1 决策 | 代码和资产 |
|---|---|---|---|
| Pose2Sim 与 RTMPose HALPE-26 | 有脚趾、脚跟观测及多机位关联。高速腕部和脚部仍受拖影、遮挡和同步影响 | CPU 已跑通官方四视角复现。用现有流程生成人体参考轨迹 | Pose2Sim 代码 BSD-3-Clause。试验使用本机缓存的 YOLOX HumanArt 和 RTMPose body7 HALPE26 ONNX，权重商用及训练集权利待确认 |
| MMPose、RTMPose、RTMW | RTMW whole-body 的附加点可支持手部对比。每个运动点的高速召回需在同一批原片上测量 | 已运行 RTMLib 的 RTMPose HALPE-26。MMPose 原生栈和 RTMW 留做对照 | MMPose 代码 Apache-2.0。每个 checkpoint 与训练数据单独审核 |
| OpenCV 棋盘格与 ArUco | 短曝光下可提供可复查的器材点。标签倾角、拖影和遮挡限制召回 | CPU，棋盘格和 ArUco 已在生成的图像或视频上执行。若现场棋盘格不可见，考虑 ChArUco | OpenCV 代码 Apache-2.0 |
| OpenCap | 可对照双机位人体运动学。高速器材和挥棒峰值需要自己的验证 | 有部署和上游资产依赖，保留作对照 | OpenCap Core 代码 Apache-2.0。独立核查云服务、人体模型和数据 |
| MediaPipe Pose Landmarker | 单机位轻量基线。输出的世界点需要独立尺度与相机标定验证，适合先对照二维覆盖率 | 当前版本未执行 MediaPipe 推理 | MediaPipe 代码 Apache-2.0，实际任务模型与分发单独核查 |
| SMPL、SMPL-X、SKEL | 可提高体表/骨架拟合完整度。运动模糊时拟合容易受形态先验影响 | 本版本使用 3D 骨段观测和比例。模型拟合可作为隔离可选模块 | 核查具体发行版、模型参数和商业授权。SKEL 公共代码与模型限非商业科学研究 |
| 三角化与 Bundle Adjustment | 多机位共视和视差对高速遮挡更有帮助。联合调整可降低系统性外参偏差 | 交付固定标定下按关键点的非线性细化。全局 BA 需固定度量尺度并防止错误配对拖偏整段 | 当前用 NumPy/SciPy。可对照 Ceres BSD 系列许可及第三方依赖 |
| ESKF 与因子图 | ESKF 适合在线预测，离线因子图能联合平滑多相机、设备偏置、测量时间和姿态 | 先用视觉锚定和稀疏加速度拟合证明接口。两者留待真实数据后测试 | 参考 Solà ESKF。GTSAM 代码 BSD 并有第三方库许可证 |
| 冷启动器材追踪 | 确认相机能看到头尾，第三个离轴点确定滚转。高倾角、拖影或同时遮挡时需要人工抽检 | 运行了 OpenCV 标记检测与合成的器材重建。真实棒球无标记检测后续训练 | 示例资产由程序生成 |

代码、测试与模拟输出可复现。交付包未打包上游数据、人员原片和第三方权重。官方试验在本机复现。商业化前向权利方核实本次使用的两个精确 ONNX 文件、训练集及模型再分发条款。

## 上游参考

- [Pose2Sim 官方示例与代码](https://github.com/perfanalytics/pose2sim)
- [OpenCV 许可证](https://opencv.org/license/) · [OpenCV 相机标定文档](https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html)
- [MMPose](https://github.com/open-mmlab/mmpose) · [RTMLib](https://github.com/Tau-J/rtmlib) · [HALPE26 checkpoint 权重许可讨论](https://github.com/open-mmlab/mmpose/issues/3275)
- [OpenCap Core](https://github.com/opencap-org/opencap-core) · [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/python)
- [SMPL 资产入口](https://smpl.is.tue.mpg.de/) · [SMPL-X 许可证](https://github.com/vchoutas/smplx/blob/main/LICENSE) · [SKEL](https://github.com/MarilynKeller/SKEL)
- [Ceres Bundle Adjustment](https://ceres-solver.org/nnls_tutorial.html#bundle-adjustment) · [Solà ESKF](https://arxiv.org/abs/1711.02508) · [GTSAM IMU 预积分](https://gtsam.org/notes/imu-factor/) · [GTSAM 许可证](https://github.com/borglab/gtsam/blob/develop/LICENSE)
- [OpenSim TRC 格式](https://opensimconfluence.atlassian.net/wiki/spaces/OpenSim/pages/53089972)
