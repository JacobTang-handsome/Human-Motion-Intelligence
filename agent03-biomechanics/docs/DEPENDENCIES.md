# 依赖、数据和许可

| 组件 | 状态 | 许可与使用范围 |
|---|---|---|
| Python / NumPy | 实测 Python 3.12.13、NumPy 2.5.1 | Python PSF，NumPy BSD-3-Clause。纯数组模块依赖 NumPy。 |
| OpenSim / Simbody | OpenSim 4.6 本机 SDK 和 CLI | OpenSim Apache-2.0，Simbody Apache-2.0，按 [OpenSim 源码许可](https://github.com/opensim-org/opensim-core/blob/main/LICENSE.txt) 和 [Simbody 仓库](https://github.com/simbody/simbody) 保留通知。 |
| Arm26 | D 以 4.6 官方示例本地执行 | [模型](https://github.com/opensim-org/opensim-models/blob/master/Models/Arm26/arm26.osim)注明 CC BY 3.0，归功 Kate Holzbaur 和 OpenSim 开发团队。原始示例运动、网格、参考表的独立再分发条件本次未确认。 |
| Rajagopal 2016 | A 本地载入官方发行版 | 模型归功 Rajagopal 等人。模型、网格、实验数据分开核对，当前版本的独立商业再发行授权未确认。参见 [SimTK 项目](https://simtk.org/projects/full_body) 和 [论文](https://doi.org/10.1109/TBME.2016.2586891)。 |
| PyTorch | 2.13.0，仅运行可微性测试 | [BSD-3-Clause](https://github.com/pytorch/pytorch/blob/main/LICENSE)，运行时可选，无权重。 |

本源码交付包不附带第三方模型文件、几何网格、模型权重或原始试验数据。官方示例路径见 README。

## 候选工具评估

| 工具 | 相关能力与选择 | 许可或验收状态 |
|---|---|---|
| OpenSim Scale / IK / ID / Static Optimization | 本版用于缩放、标记 IK、广义力和肌肉估计；可复用模型和导入格式 | 已跑原生示例或封装，版本见上表 |
| OpenSim Moco | 直接配点，适用于后续联合轨迹、外力与肌肉估计。问题定义、初值及算力仍需验证 | 同 OpenSim 核心许可，本次未跑 Moco |
| [OpenCap](https://github.com/opencap-org/opencap-core) | 相机采集与运动学流程参考。模型覆盖、标记定义、遮挡和高速动作需要重新评估 | 核心 Apache-2.0，第三方模型权重、数据和服务条款分别核查 |
| [CEINMS](https://github.com/CEINMS) | 可用 EMG-informed 神经肌肉力估计。后续对比分辨相位、激活拟合和残差 | 仓库列 Apache-2.0。本机无 CEINMS 可执行文件，未运行官方示例 |
| [SKEL](https://github.com/MarilynKeller/SKEL) | 可比较视觉骨架与形态先验，并核查关节中心和转轴定义 | 官方发布限非商业科研。未集成 |
| [AddBiomechanics / Nimble](https://github.com/keenon/nimblephysics) | 可对照多标记人体建模、惯性调整与支撑期动态拟合 | Nimble MIT。数据集、平台和模型条款分开核查；未集成 |
| [MuJoCo](https://github.com/google-deepmind/mujoco) | 快速接触和正动力学，适合日后做器材或仿真数据对照 | Apache-2.0，模型另计。未集成 |
| [Pinocchio](https://github.com/stack-of-tasks/pinocchio) | 与 Agent 05 复用刚体运动学及导数的候选工具 | BSD-2-Clause。未集成 |

Rajagopal 模型包含躯干和完整上下肢的刚体运动学，原始用途为步态。其 80 个肌肉驱动主要覆盖下肢，上肢仅能作为坐标和惯性模板，不能提供可信的挥棒上肢肌肉分力。Arm26 有 2 个自由度和 6 条肌肉，适用于本次受控数值检查。完整上肢与肩胛胸廓动作需要独立评估专用上肢模型，再检查与全身模型的接口、参数、许可和外力采集能力。
