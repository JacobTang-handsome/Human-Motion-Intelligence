# HME Vision Engine v0.1

Vision Engine 将手机视频及 SportTag 样本转换为逐事件的三维人体、器材轨迹、质量报告和浏览器回放。Pose2Sim 是首选离线人体重建入口。需要原始 PTS、标记物或质量控制时，也可使用 HME 的多视角重建入口。

## 运行

建议使用 Python 3.12。在源码根目录运行。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
python -m vision demo runs/synthetic
open runs/synthetic/results/sim-swing/swing-001/replay.html
```

模拟示例生成四机位二维观测、200 Hz 模拟 IMU、人体和球棒轨迹。每个事件目录含 `skeleton.trc`、`skeleton.ndjson`、`body_shape.json`、`fusion.ndjson`、`label.json`、`quality.json`、`animation.json` 和可独立打开的 `replay.html`。浏览器内可以拖动旋转、逐帧定位、切换视觉与融合轨迹。有视频的事件还可手动加载各机位原视频进行同步回放。

## 复现 Pose2Sim 官方四机位样例

```sh
python -m pip install -e '.[pose]'
mkdir -p -m 700 runs
python -m vision official-demo runs/official-trial
python -m vision prepare-official runs/official-trial runs/official.json
python -m vision run runs/official.json --output runs/results
open runs/results/pose2sim-four-view/demo-motion/replay.html
```

`official-demo` 复制已安装的官方试验，运行标定转换、二维检测、同步、人物关联和三角化。首次运行通常需要上游模型资产。用其他现有 Pose2Sim TRC 时，在 manifest 中手工填写坐标变换和事件区间。要对官方试验的同一批关联二维点重复运行 HME 三角化，可使用 `prepare-official --native`。该样例的 cam01/cam02 实际视频为 1080×1920，上游标定声明为 1088×1920。复现实验显式启用 `--allow-left-aligned-crop` 假定少了右侧 8 像素，质量文件会保留此假定。自建场地应按真实分辨率和裁切重新标定。

## 接真实试采数据

```sh
python -m vision calibrate rig/cam01-checkerboard.json rig/cam01-calibration.json
python -m vision mount rig/imu-survey.json rig/mount.json
python -m vision video session.json cam01 private/cam01-pts.json
python -m vision detect session.json cam01 private/cam01-body.json
python -m vision aruco session.json cam01 private/cam01-equipment.json
python -m vision run session.json --output results
```

先给试采配置填入授权范围、测量标定和时钟锚点。将各机位的人体、器材 `points` 文件以及 Agent 01 导出的 `samples.jsonl` 加到 manifest。可同时传多个 manifest 批量运行。任一会话失败后会继续处理其他会话并最终返回非零退出码。

- [接口与 manifest](docs/API.md)
- [高速挥棒采集与物理验收](docs/CAPTURE.md)
- [依赖、许可证及技术选择](docs/ECOSYSTEM.md)
- [复现结果与已知限制](docs/VALIDATION.md)
