# 可穿戴设备与依赖核查

## 设备接入能力

| 生态 | 原始高频 IMU 的证据及约束 | Data Engine v0.1 |
|---|---|---|
| SportTag 自研 | 仓库 Stage K 的 USB 日志定义 A/G/H 交错记录及量程转换。240/480/960 Hz 是台架配置档位，实际捕获频率须实测。最新 BLE 应用层包格式在所读资料里尚待定义 | 旧 CSV、Stage K 串口记录导入、模拟通知。来源 [SportTag 仓库](https://github.com/JacobTang-handsome/SportsTag) |
| Apple Watch / watchOS | Apple 公布 CMMotionManager 最高 100 Hz。支持机型在 workout 期间的 CMBatchedSensorManager 最高 800 Hz 原始加速度及 200 Hz device motion。后者含融合数据，不能假设等于原始陀螺仪输出。设备需探测 availability 和实际间隔 | 自有 Core Motion 导出 CSV/JSONL。来源 [Apple WWDC Core Motion](https://developer.apple.com/videos/play/wwdc2023/10179/) |
| iOS | CMMotionManager 提供 raw accelerometer 与 raw gyroscope。采样参数由应用侧配置且受设备能力约束，watchOS 批处理能力不能外推至所有 iPhone | 通用 CSV/JSONL，视觉轨迹文件。来源 [Core Motion](https://developer.apple.com/documentation/coremotion/cmmotionmanager) |
| Android / Wear OS | SensorManager 提供加速度与陀螺仪。针对 Android 12+ 时，常规监听存在 200 Hz 限制，更高频需相关权限，设备依然决定实际上限。Wear OS Health Services 主要提供训练指标 | 通用 IMU 导入保留设备时钟。来源 [Android Sensors](https://developer.android.com/develop/sensors-and-location/sensors/sensors_overview) · [Wear OS Health Services](https://developer.android.com/health-and-fitness/health-services) |
| Garmin Connect IQ | Toybox.Sensor 支持高频回调，加速度 API 2.3.0 起，陀螺仪 API 3.3.0 起。根据机型探测支持和 max sample rate，读取可用样本时戳，区分样本批次与回调到达时间 | 预留自有 Connect IQ 导出映射。来源 [Connect IQ Sensors](https://developer.garmin.com/connect-iq/articles/core-topics/Sensors.html) |
| 华为 | Wear Engine 文档提供可穿戴 ACC、GYRO、MAG 和运动权限。Health Kit 则是授权健康和健身记录平台。当前资料未给本项目目标机型持续高频记录的实测依据 | 预留接口。先用机型、传感器报告周期和实测时戳确认能力。来源 [Wear Engine](https://developer.huawei.com/consumer/en/doc/harmonyos-guides/device_sensor/) · [Health Kit](https://developer.huawei.com/consumer/en/hms/huaweihealth/) |
| 小米 | Vela 文档列出部分机型的加速度订阅支持。需要确认目标机型是否暴露原始 gyro、设备时戳以及稳定采样频率 | 预留接口。来源 [Xiaomi Vela Sensor](https://iot.mi.com/vela/quickapp/en/features/system/sensor.html) |
| 手机 / Pose2Sim | 复用 3D 轨迹。采集需保存外参、重建坐标和视频 PTS。消费级视觉默认以重建结果入库 | JSONL/CSV 点轨迹及 TRC。来源 [Pose2Sim](https://github.com/perfanalytics/pose2sim) · [OpenSim TRC](https://opensimconfluence.atlassian.net/wiki/spaces/OpenSim/pages/53089972) |
| MotionMuscle / MotionFoot | 当前没有已核实实测文件或设备协议 | 模拟 CSV，以电压和压力作为 SI 输出 |

BLE GATT 的 Notify 提供特征值通知，应用层仍需记录序号并定义传输完整性。HME 模拟格式不能视为固件协议。在实机接入前确认服务 UUID、特征 UUID、MTU 和分片、丢包计数、启动或复位时钟及原始文件上载校验。 [Bluetooth SIG GATT](https://www.bluetooth.com/wp-content/uploads/Files/Specification/HTML/Core_v7.0/out/en/host/genericattribute-profile-gatt--specification.html)

## 依赖与许可

| 组件 | 版本/许可 | 采用或现状 |
|---|---|---|
| Python / stdlib | >=3.11，PSF；验证 macOS arm64 3.14.6 与 3.12.16 | 核心契约、CSV/JSONL、时钟、SE(3)、存储、测试 |
| NumPy | 作为 SciPy 的间接依赖，已验证 2.5.2，BSD-3-Clause | SciPy 官方例程与 DSP。 [NumPy license](https://github.com/numpy/numpy/blob/main/doc/source/license.rst) |
| SciPy | >=1.14,<2，已验证 1.18.1，BSD-3-Clause | 可选抗混叠 FIR。复跑官方 resample_poly 示例核对环境。 [SciPy license](https://github.com/scipy/scipy/blob/main/LICENSE.txt) · [文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.resample_poly.html) |
| Pydantic | 2.x，环境中发现 2.13.4，MIT | 已评估，v0.1 使用 dataclass + JSON Schema，并在适配器入口做格式和单位验证。 [Pydantic license](https://github.com/pydantic/pydantic/blob/main/LICENSE) |
| Apache Arrow / PyArrow | >=19,<27，Apache-2.0，当前环境未安装 | 可选 Parquet 写入。 [Arrow license](https://github.com/apache/arrow/blob/main/LICENSE.txt) · [Parquet 文档](https://arrow.apache.org/docs/python/parquet/) |
| DuckDB | >=1.2,<2，MIT，当前环境未安装 | 可选本地查询，附 SQL 和集成测试。 [DuckDB license](https://github.com/duckdb/duckdb/blob/main/LICENSE) |
| Zarr | MIT，未引入 | 数组规模增长、确定分块和访问模式后再引入。 [Zarr license](https://github.com/zarr-developers/zarr-python/blob/main/LICENSE.txt) |
| Pose2Sim | 上游 BSD-3-Clause，未安装 | 只复用导出格式，当前无本地工程和模型权重。 [Pose2Sim pyproject](https://github.com/perfanalytics/pose2sim/blob/main/pyproject.toml) |

这些第三方项目的主许可证通常允许商业使用。分发 wheel 或嵌入二进制时应核查实际版本自带的 LICENSE、NOTICE 和捆绑项。厂商 SDK、审批条款、训练数据和模型权重需要单独审核。本模块没有引用模型权重或重新分发真实样本。官方 OpenSim 样本只用于本地格式验证。项目自身的对外代码许可由仓库所有者决定。

C3D 同一文件的模拟量通道共享一个采样率，且为点数据采样率的整数倍。原始异步流优先独立保存。已有 C3D 可用 OpenSim 导出 TRC/MOT，再显式声明参考框架。v0.1 提供 TRC 解析，保留 C3D、MOT、STO 原始文件的独立存档能力。MOT/STO 的列、帧和物理单位由上游文件约定，后续按数据语义增加专门解析。 [C3D 采样限制](https://www.c3d.org/HTML/Documents/sampleratelimitations.htm) · [OpenSim 数据准备](https://opensimconfluence.atlassian.net/wiki/spaces/OpenSim/pages/53089993/Preparing%2BYour%2BData)
