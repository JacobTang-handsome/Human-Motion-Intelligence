# Vision Engine v0.1 接口

## 会话与授权

`python -m vision run SESSION.json [ANOTHER.json ...] --output RESULTS`。清单路径是输入相对路径的基准。参与者、会话和事件使用匿名标识。输出根目录必须归运行用户所有，权限为 `0700`。同一会话 ID 的既有结果须另行命名或经明确确认后删除。单会话先在同一输出根目录暂存，所有事件成功后再发布。

```json
{
  "schema_version": "0.1",
  "athlete_id": "anon-01",
  "session_id": "trial-01",
  "access": {
    "origin": "authorized",
    "status": "approved",
    "authorization_id": "local-record-013",
    "scopes": ["video", "derived_motion", "imu", "audio"]
  },
  "pose2sim_trc": {
    "file": "pose-3d/trial.trc",
    "track_id": "p1",
    "world_from_source": [[0,0,1],[1,0,0],[0,1,0]],
    "clock": {"raw_anchor_ns": 0, "session_anchor_ns": 0}
  },
  "events": [{"event_id":"swing-001","track_id":"p1","start_ns":16666667,"end_ns":1500000000}]
}
```

上例的矩阵仅适用于 Pose2Sim 0.10.49 采用的 Y-up 轴重排。其他 TRC 要填写明确的右手变换。TRC 的 m、cm、mm 输入统一为米。可附 `replay_views`，键为相机 ID，值含 `video` 和 `clock`。程序保存时轴元数据。播放器用浏览器本地文件选择器读取原视频。

## 相机与视频

`Camera(camera_id, calibration_id, image_size, K, distortion, R, t)`。OpenCV 针孔外参使用 `X_optical=R·X_world+t`。相机光学 +X 向右、+Y 向下、+Z 向前。标定尺寸与解码像素必须一致。镜头畸变用 OpenCV 针孔系数。使用校准版本号后可跨会话复用同一固定相机位置和模式。

`calibrate` 输入含 `camera_id`、`calibration_id`、`inner_corners`（列、行）、`square_m`、`images`、`world_points_m` 和对应的 `world_pixels`。棋盘格用于内参，控制点用于世界外参。输出有可复用的 `camera` 对象和 `quality`（每张内参图误差、控制点误差、失败图像）。使用独立控制点做额外复核。ChArUco 内参目前是备选，当前 CLI 实现棋盘格。

`video MANIFEST CAM OUT` 提取原始 PTS 整数 tick、时间基、原始 ns 和会话 ns。VFR 和不同机位解析度在各自时钟与标定约束下支持。原视频不得事先转码到改变 PTS、尺寸或显示旋转的版本。软件使用解码像素方向。

- `clock` 可用 `raw_anchor_ns`、`session_anchor_ns`、`drift_ppm`。两个匹配脉冲可用 `Clock.fit((raw_start,session_start),(raw_end,session_end))` 建立映射。这样避免在 Unix 大整数上做浮点运算。
- 时间戳关联是在 `timeline_ns` 上按 `tolerance_ns` 取各相机最近的可用帧。该容差应小于当前分析能承受的同步误差。高帧率有利于控制时差。原生 VFR 可直接输出 JSON，TRC 仅在近乎均匀的分析网格输出。

## 二维姿态与器材采集

`detect MANIFEST CAM OUT` 用 YOLOX 和 RTMPose HALPE-26，保留置信度并跟踪短遮挡。清单含 `model_assets.detector`、`model_assets.pose`、`model_assets.approval_id`。两条模型路径指向本地批准的 ONNX。可先用 `--max-frames 120` 验证模型。每个相机的 `track_map` 映射本机跟踪号（字符串形式，例如 `"0"`）到会话匿名 track_id。跨机位人物必须先关联。优先使用 Pose2Sim 上游关联，或人工核对轨迹。长遮挡、交叉或重新入镜可能更换本机身份。

`pose2d MANIFEST CAM OUT` 导入 OpenPose JSON。视图的 `openpose` 包含 `{"index":0,"file":"pose/frame_000000.json","people":{"0":"p1"}}`，索引是原始解码帧号，`people` 是检测数组索引和全局 track_id 的映射。可指定 `keypoints` 顺序。默认 HALPE-26。真正的无观测应省略，或写入置信度 0。

`aruco MANIFEST CAM OUT` 读取 `marker_track_id` 与 `marker_ids`（例如 `{"7":"tip","8":"tail","9":"roll"}`）。输出 ArUco 四边形对角线交点。标签中心需满足器材几何要求。手工二维标注同样支持，可与人体检测文件合并。高速模糊导致的漏检保持缺失。已验证 ArUco 在生成的视频上可正确跟踪。

## 原生重建 manifest

以这些字段替代 `pose2sim_trc`。

| 字段 | 结构 |
|---|---|
| `cameras` | 至多四个 `Camera.serialize()` 对象。三维至少需要两台有足够视差的相机 |
| `views` | 按相机 ID 索引。每项含 `clock`，可含 `video`、`openpose`、`points` |
| `views.*.points` | 一个 JSON 数组文件。每行 `track_id, keypoint, xy, confidence`，以及视频帧 `index` 或设备 `raw_ns`。把人体检测和器材标注数组拼接，保留唯一的相机、时刻、track_id 和 keypoint |
| `timeline_ns` / `tolerance_ns` | 严格递增的会话整数纳秒网格及最近帧最大时差 |
| `keypoints` | 人体输出名称顺序，例如 `["Hip","Neck","LWrist","RWrist"]` |
| `thresholds` | 可调整 `min_confidence`、`max_error_px`、`min_angle_deg`。默认分别为 0.3、5、2 |
| `filter` | 可选 `window` 与 `max_peak_loss`。仅在等采样且连续可见的轨迹片段中计算。保留原始 NDJSON，TRC 与回放可使用通过峰速检查的滤波轨迹 |
| `equipment` | `equipment_id,track_id,tail,tip,length_m` 和可选 `roll_marker,max_length_error_fraction` |
| `imu` | 见下。与当前器材关联，暂支持一个器材 |
| `audio` | 可选 `file` 指向已同步的 `[{timestamp_ns,amplitude},...]` 包络。绝对峰值需通过背景和次峰筛选，并落在器材速度峰附近 |
| `events[].impact_cue` | 可选 `timestamp_ns,method,confidence`，来自人工逐帧或单独传感器算法 |

HME 以置信度加权 DLT 生成候选，按重投影一致性择优，拒绝错误深度和弱视差，并在入选相机中做畸变模型下非线性拟合。人体与器材的 QC 使用像素 RMS、P95、覆盖率和排除次数。单机位支持视频、检测和 ArUco 草稿接口。

## SportTag 与输出

- `imu.file` 读取 Agent 01 `samples.jsonl`，`imu.device_id`、`imu.frame_id` 与器材 ID 必须匹配。使用 `values.ax/ay/az`（比力，m/s²）与 `values.gx/gy/gz`（rad/s）、`timestamp_ns`。可分 gyro/acc 传感器流。时钟必须提前与视觉对齐。拒绝明显的饱和、缺失、异常量程或不可用同步。
- `imu.mount` 含 `calibration_id`、`equipment_from_sensor`、`sensor_in_equipment_m`，是从传感器到器材坐标的刚体变换。器材原点为两端中点，+X 从尾端指向头端，+Y 朝离轴点在垂直于 +X 平面内的投影。
- `mount` 可从三组以上非共线对测点求变换，输入键为 `calibration_id, equipment_points_m, sensor_points_m`。输出的 `survey_rms_m` 是独立报告字段，从中只将前三个挂载参数写入 `imu.mount`。
- 姿态使用陀螺积分、视觉姿态锚点与 SLERP 漂移校正。位置用视觉位置锚点和重力补偿的加速度约束做稀疏最小二乘。默认以 6 ms 关联视觉和最近的 IMU 时刻。可通过 `imu.options` 调整 `max_gap_s`、`tolerance_ns`、`vision_sigma_m`、`acceleration_sigma`。两端点确定轴线。完整姿态与离轴 IMU 安装使用独立第三个可见标记。
- `skeleton.ndjson`、`fusion.ndjson` 每行是 Agent 01 的 `MotionEstimate`。世界 Z-up，四元数 wxyz，长度米，速度 m/s，单位向量和四元数为 `1`。视觉为 `reconstructed`，融合为 `estimated`，自动事件为 `pseudo_label`，合成输入的所有输出标记 `simulated`。
- `animation.json` 是 Agent 06 的事件动画接口，包含精确 `timestamp_ns`、`joint_names`、`bones`、`positions_m`、`equipment_vision`、`equipment_fused`、视频 PTS 和相机时轴映射。回放页单独嵌入相对纳秒以避免浏览器精度损失。
- `body_shape.json` 是给 Agent 03 的长度中位数、MAD、P05/P95、有效帧数、上下肢比例及首个完整观测姿态。Torso 尺度是对齐代理观测。输出 TRC 在 OpenSim 侧使用 `(X,Y,Z)=(world_x,world_z,-world_y)`。模型 IK 需要对应的虚拟 marker 定义与标定。
- 三角化不确定性是近似投影 Jacobian 折算的量级。融合不确定性字段是相对于视觉锚点的位置残差 RMS。两者均有方法标签。尚未做误差区间覆盖率标定。

## 撤销和删除

`python -m vision delete SESSION_ID --output RESULTS --confirm` 删除该受管会话的所有衍生文件及回放。采集原件、manifest、标注文件与人工导出的副本保存在原位置，可按授权记录与保留计划单独删除。工作站依赖操作系统账号权限。上传、团队权限、撤销审批、备份清理与加密由上层数据治理负责。真实材料及其导出不要放到共享源码目录或版本控制中。
