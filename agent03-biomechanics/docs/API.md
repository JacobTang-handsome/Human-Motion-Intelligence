# Agent 03 接口

| 输入或职责 | 入口 | 行为 |
|---|---|---|
| 个体数据 | `AthleteAnatomy`、`Parameter` | SI 单位，逐项来源、方法和可选不确定性，含模型版本 |
| OpenSim 模型 | `personalize` | 以模板身高作全局比例，每个 OpenSim body 可独立用同定义骨长覆盖。以目标体重重缩放并保留分布假设。支持旋转 ROM 和三种明确提供的肌肉参数覆盖 |
| 三维骨骼 | `world_track`、`read_trc` | 接受具名关节点数组或 TRC。缺失保留为 NaN，时间严格递增 |
| 运动学 | `joint_flexion`、`segment_motion`、`marker_ik`、`forward_kinematics` | 几何弯曲角、骨段方向与平移速度、模板坐标、质心、体段姿态及指定局部接触点 |
| 约束 | `bone_length`、`joint_limit`、`temporal_acceleration`、`grip`、`rigid_body`、`foot_contact`、`penetration`、`dynamics_consistency` | 返回逐帧残差，可按置信度归约为训练损失。距离用 m，角度用 rad，动力学必须传同单位的广义量 |
| 外力 | `Wrench`、`write_external_loads`、`pressure_normal_force` | 接受已校准、已同步和已对时的力、作用点与自由力矩。压力积分另返回关于世界原点的法向力矩 |
| 动力学 | `DynamicsSettings`、`run_dynamics` | 读取 OpenSim MOT 和外力 XML，按列输出净广义力、坐标功率、可选根自由度 RMS 和峰值。选择 `static_optimization=True` 可输出模型激活度和肌肉力 |
| 肌肉 | `inspect_muscles` | 调用 OpenSim Hill 型肌肉的平衡、激活、长度、速度、等长力、被动力、肌腱力、松弛长度和力臂 |
| 肌电 | `activation_proxy`、`motionmuscle_samples` | 输入电压 V，离线带通、整流、低通包络、MVC 归一化、电机械延迟及边界标志。输出为激活代理 |
| 校准与回退 | `calibrate_anatomy`、`PrivateArtifacts` | 记录重复测量的中位数、MAD 尺度和误差，按版本保存与回滚，删除授权目录中的派生文件 |

### Agent 02 和 Agent 01

Agent 02 当前 `write_trc` 输出 OpenSim Y-up 米制数据，时间从文件首帧归零。读取时使用 `source_frame=OPENSIM` 并传入首帧的会话 `session_offset_ns`。先用显式标记映射把关键点对应到模型标记再调用 `marker_ik`。映射应由相机流程和人体模型共同定义。相同名字还需有相同解剖定义。原生 IK 文件采用 OpenSim 约定，输出角度按 MOT 的头声明解释。HME 世界系为右手 Z-up，和 OpenSim 的关系是 `(x, y, z) → (x, z, -y)`。FK 的 `rotation_wxyz` 把同样基变换下的 body-local 向量映射到 HME 世界坐标。接触站点输入是 OpenSim 原生 body-local 坐标。

使用 `common.motion_estimate` 将标量结果包装为 Agent 01 的实际 `MotionEstimate`、`Provenance` 和 `Uncertainty` 类型。运行该适配器时，将 GitHub 仓库根目录（含 `data_engine/`）加入 Python 路径。本地各模块为独立目录时，使用同工作区的 `agent01-data-engine` 路径。Agent 03 的模型清单、骨架数组和中间文件属于模块内表示。外部导入数据的设备、安装部位、时钟域、同步校准和质量标记应保留在原始 Agent 01 Sample/SensorStream 记录。会话、事件和输入来源由调用端传给发布层。误差缺少量化时，发布层记录 `not_quantified`。

### 约束与动力学边界

`xp=torch` 的长度、限位和穿透约束为张量运算。时间、足触地、握持、刚体和动力学残差也支持张量输入。足接触使用显式触地点与接触掩码。握持接受器材局部握点和阶段掩码。穿透需要上游提供有符号距离。动力学一致性需要上游计算惯性广义量。Demo C 使用平面铰链限位投影与两遍时域平滑，修复峰值加速度仍可过大。

`DynamicsSettings.loads_condition` 必须声明为 `provided` 或 `assumed_zero`。提供载荷时检查时间覆盖，调用方负责检查测量是否完整。压力鞋垫只能给已标定法向分量。力矩单位 N·m，平移广义力单位 N。坐标功率基于广义输出与同预处理轨迹的坐标导数，验收适用到 Arm26 单转轴坐标和平移滑块。大转角耦合关节的功率需要进一步验证是否使用共轭速度。根残差只有在显式提供模型自由根的坐标、并输入可信载荷时才有物理解释。

OpenSim 示例模型可能有相对路径的显示网格。将原模型的 Geometry 加入 OpenSim 搜索路径以显示网格。示例的 HTML 使用计算骨架和独立的查看器。
