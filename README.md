# HumanMotionEngine

**Make Sports Intelligent.**

HumanMotionEngine 为个性化运动数字孪生提供数据接入、三维重建和生物力学分析。v0.1 以棒球挥棒验证模块，接口可用于其他运动。

## 模块

| 模块 | 职责 | 上手与参考 |
|---|---|---|
| Agent 01 · [Data Engine](data_engine/) | 设备文件导入、同步与标定、质量检查、事件分割和会话输出 | [运行指南](docs/DATA_ENGINE.md) · [接口](docs/API.md) · [验收](docs/VALIDATION.md) |
| Agent 02 · [Vision Engine](agent02-vision/) | 多机位人体和器材轨迹重建、IMU 融合、三维回放 | [运行指南](agent02-vision/README.md) · [接口](agent02-vision/docs/API.md) · [验收](agent02-vision/docs/VALIDATION.md) |
| Agent 03 · [Biomechanics Engine](agent03-biomechanics/) | 个体肌肉骨骼模型、运动学、约束、逆动力学和肌肉估计 | [运行指南](agent03-biomechanics/README.md) · [接口](agent03-biomechanics/docs/API.md) · [验收](agent03-biomechanics/docs/VALIDATION.md) |

## 快速上手

从仓库根目录运行 Data Engine 的五路模拟示例。核心命令只需要 Python 3.11+。

```sh
demo_dir="$(mktemp -d)/hme-demo"
python3 -m data_engine demo "$demo_dir"
python3 -m data_engine verify "$demo_dir/datasets/demo-swing"
```

三模块一起开发时，建议使用 Python 3.12。在仓库根目录创建虚拟环境：

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e . -e ./agent02-vision -e ./agent03-biomechanics
make test
```

也可单独运行 `make test-data`、`make test-vision` 或 `make test-biomechanics`。安装可选依赖并按对应模块指南配置后，测试会覆盖 SciPy、Parquet/DuckDB 和 OpenSim 等扩展路径。真实设备采集与物理验收进度以各模块的验收文档为准。

## 模块如何交接

- **Data → Vision**。视觉运行配置可引用 Data Engine 的 `samples.jsonl`。传入已对齐的 `timestamp_ns`，并核对设备、器材和坐标系标识。事件区间可以用 Data Engine 的 `event.json` 作为输入依据，按 Vision manifest 的格式填入。 [Vision 接口](agent02-vision/docs/API.md)
- **Vision → Biomechanics**。将 Vision 导出的 `skeleton.trc` 以 OpenSim Y-up 读入。TRC 每段从首帧归零，调用时传入首帧的会话 `session_offset_ns`，并显式对应视觉关键点与 OpenSim 模型标记。 [Biomechanics 接口](agent03-biomechanics/docs/API.md)
- **统一输出格式**。Agent 01 维护 [公共类型](data_engine/contracts/) 和 [JSON Schema](data_engine/schemas/)。会话和事件 ID、SI 单位、世界 Z-up 以及来源标记贯穿模块。使用实测人体数据前，按各模块的授权与本地存储流程处理。 [Data Engine 接口](docs/API.md)
