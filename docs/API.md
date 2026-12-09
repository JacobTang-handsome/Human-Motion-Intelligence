# Data Engine v0.1 接口

## 会话输入

入口为 `data_engine.pipeline.run(session, inputs, store)` 或 `python3 -m data_engine ingest config.json DATASETS`。配置由 `session`、`streams`、可选 `trigger`、`event_kind`、`thresholds`、`expected_streams`、`raw_assets` 组成。相对路径以配置所在目录为基准。以下配置导入单个实测文件，输出无统一时钟的标准化流。填入实际授权编号和实测同步点后，才可跨设备关联。

```json
{
  "schema_version": "0.1",
  "session": {
    "athlete_id": "a014",
    "session_id": "s012",
    "sport": "baseball",
    "authorization_id": "consent-012"
  },
  "streams": [{
    "stream_id": "tag",
    "device_id": "st-01",
    "adapter": "sporttag_csv",
    "file": "capture.csv",
    "nominal_hz": 100,
    "clock_domain": "st-01-boot-1",
    "frame_id": "sensor:st-01",
    "body_location": "bat_knob",
    "accel_unit": "g",
    "gyro_unit": "deg/s",
    "equipment_id": "bat-01"
  }]
}
```

| 配置 adapter | 导入字段与原始单位 |
|---|---|
| `sporttag_csv` | CSV `timestamp_us,ax,ay,az,gx,gy,gz`。必须明确指定 `accel_unit`、`gyro_unit`，原型之间的单位必须查实 |
| `sporttag_bench` | Stage K 串口日志。每个流指定 `channel` 为 A/G/H。使用固件 ODR 与量程，用相同 `clock_domain`、同一时间映射关联，保留异步采样 |
| `mock_ble` | HME 模拟 GATT 通知二进制记录，紧密排列的小端 `<IQ6f`。u32 包序号、u64 µs、六个 float32 SI 信号。36 字节为模拟记录尺寸，实际 ATT MTU 和特征定义待固件交接 |
| `apple_watch` | 自有导出映射 CSV/JSONL `t_s,ax,ay,az,gx,gy,gz`。Core Motion 设备运行秒，g 和 rad/s。确认供应端记录的是 raw accelerometer 或另行记录了 fused userAcceleration 的含义 |
| `phone_vision` | CSV/JSONL `frame_time_ns,x,y,z`，米，每个流一条 3D 点轨迹 |
| `trc` | OpenSim/Pose2Sim TRC，`marker` 为一个列名。读取原始 `Time` 和 `Units`。多点用多个流 |
| `imu` | CSV/JSONL `timestamp_ns,ax,ay,az,gx,gy,gz`，m/s²、rad/s |
| `emg` | CSV/JSONL `timestamp_us,emg`，µV 转 V。使用整流、滤波参数或计算包络时应记录处理方法 |
| `pressure` | CSV/JSONL `t_ms,heel,forefoot`，kPa 转 Pa |
| Python `MockDeviceAdapter` | 内存 `RawSample`，始终标记 simulated |

非 TRC 文本流可含 `sequence`。空值及非法通道数值保留 null。非法时间戳、无法识别的文件头和截断的 Stage K 帧会使本次导入失败，原始采集文件由采集方保留。未授权时无法通过 CLI 导入实际人体数据。

`SensorAdapter` 采用 discover → connect → get_capabilities → start_recording → read_samples → stop_recording → disconnect。扩展设备可实现此 Protocol 并调用 `run`。重放适配器要求每次 `start_recording` 后只读取一遍，异常时调用方通过 finally 断开。新设备应提供真实的时戳域、序号、标度与采集参数。Python 与配置端的扩展方式见 [适配器实现](../data_engine/adapters/__init__.py)。

## 时间轴与坐标

- `device_timestamp` 使用原单位，`device_timestamp_unit` 区分 ns/us/ms/s。映射输入为换算后的整数设备 ns，`timestamp_ns` 为统一轴上的整数 ns。默认以会话为相对时间轴，从坐标为 0 的统一时刻登记。Unix 轴用 `time_origin: "unix"`，接收方应使用 64 位整数处理纳秒。JS 使用可保留整数的 JSON 解析方式，或读 Parquet 整数列。
- `anchors_ns` 由 `[device_ns, global_ns]` 组成。一个锚点只能估计偏移，两个可拟合漂移，至少三个才统计拟合残差。用保留的独立同步事件评估实验误差。存储采用中心化计算 `g0 + round(alpha*(d-d0))`。输出的 `beta_ns` 是相同映射的近似截距，`drift_ppm = (alpha-1)*1e6`。
- 偏移可通过 `correlation` 配置估计。字段为 `reference_stream`、`channel`、可选 `reference_channel`、`center_offset_ns`、`max_lag_ns`、`step_ns`、`max_gap_ns`。参考流必须已有时钟映射。请选择同物理现象与同符号的特征。弱峰、歧义峰及搜索边界峰报错。该方法只估计偏移，输出状态为 unverified。
- `resample` 在调用方指定的网格和最大桥接距离上重采样。长缺口、空值和边界保留为空。低采样率输出默认经可选 SciPy FIR 滤波，要求连续且近似规则的窗口，滤波边缘输出为空。调用方完成带宽限制后可显式允许直接抽样。
- `Transform(source, target, wxyz, translation_m)` 用右手列向量 `p_target = R p_source + t`，向量使用 `R v`。`then(after)` 先应用当前变换再应用 after。世界 `world:z_up` 的 +Z 向上，米。相机光学、OpenSim、SMPL 及设备的轴定义应按具体来源登记，显式提供外参，不能根据文件扩展名推断。FrameGraph 支持世界、相机、传感器、身体节段、器材、运动员坐标，检测矛盾的闭合路径。
- IMU 标定用 `fit_imu` 计算六面零偏、逐轴标度和静态陀螺仪零偏。用两组非共线安装方向求旋转。以 `CalibrationRecord` 保存输入证据、变换和版本，配置里用 `calibration_file` 引用；`transform` 配置处理 3D 点，示例中传入四元数和平移。IMU 旋转结果仍是传感器测点处的加速度/角速度。

## 数据及溯源

| 路径 | 接口 |
|---|---|
| `session.json` | RecordingSession、匿名运动员 ID、时间基准及授权引用 |
| `streams/<id>/stream.json` | 流目录、源/目标坐标、原始单位、时钟映射、原始记录引用 |
| `streams/<id>/samples.jsonl` | 一行一个 Sample，可关联 raw 文件及源行。时间映射不可用时统一时戳为空 |
| `streams/<id>/device.json` 和 `quality.json` | DeviceProfile 与 QualityReport |
| `calibrations/<id>.json` | 版本化校准，ID 由校准记录内容生成 |
| `events.json` 与 `events/<index>/` | MotionEvent 和复用 Sample 类型的事件窗口。重叠窗口可包含相同的源行 |
| `raw/` | 原始记录和 `raw_assets` 拷贝，用别名保存视频、板卡文件及其他证据 |
| `manifest.json` | 会话内文件名、字节数、SHA-256，支持 `verify` |
| `samples.parquet` | 同目录的可选列式镜像。统一时间为 int64，原始时间为字符串以保留不同设备的精度，嵌套字段以 `*_json` 保存 |

事件检测器支持自定义标量 `feature(sample)` 与阈值。在休止阈值以下保持一段时间结束触发，前后窗口通过统一时间轴关联异步流。未对齐、缺失、饱和和多个时序异常影响有效覆盖率。输出保留带标记的原始窗口行和事件质量信息。

公共模型包括 AthleteProfile、DeviceProfile、EquipmentProfile、RecordingSession、SensorStream、CalibrationRecord、MotionEvent、MotionEstimate、QualityReport、CalibrationRequest，以及 Sample、Provenance、Uncertainty。当前 CLI 只生成本模块负责的记录。Agent 02 及以后可实例化其他协议模型，使用 `data_engine/schemas/*.schema.json` 做跨语言校验。通过 issue 或草稿文档提出变更，写明字段用途、旧消费者影响、迁移方式与测试向量。

`reference` 需要人工审查编号。实测、重建、估计、模拟和弱监督标签分别使用规定枚举。同步残差是拟合误差；无实际误差证据时数值为空。事件来源使用 estimated，即使底层输入来自实测。标定、坐标变换和 SI 换算是可追溯的确定性处理。

## 本地数据授权与删除

真实输入录入前，由采集者取得授权、记录目的与期限，并传入可在单独受限台账查询的 `authorization_id`。配置值是台账引用，CLI 不具备核查身份或同意状态的服务。使用随机运动员标识，台账与运动文件分别保管。会话存储要求所有者专属目录权限。共享目录、备份或导出副本由操作者按项目授权控制，建议使用加密卷存放真实视频和人体数据。设备原始路径不会写入会话，采集者应将可能含身份信息的原始文件和授权台账一并隔离。

撤回授权后，按台账定位会话，执行 `hme delete-session DATASETS SESSION_ID --yes`。该命令删除会话内原始数据、序列、校准、事件和清单。外部原件、导出副本及备份需由相应所有者另行完成删除。会话发布使用同目录原子重命名，导入和删除按会话加锁，重复会话 ID 拒绝覆盖。
