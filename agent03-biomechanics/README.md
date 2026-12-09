# HumanMotionEngine Biomechanics Engine v0.1

Agent 03 的个体肌肉骨骼、运动学、约束与逆动力学模块。

| Demo | 输入 | 产出 |
|---|---|---|
| A | 模拟身高、体重、右股骨长度、肘关节范围和官方 Rajagopal 模型 | 个体 `.osim`、参数与模板哈希、全身骨架查看器 |
| B | Arm26 正运动学生成的三维点 | TRC、OpenSim IK 角度、骨段轨迹与手臂查看器 |
| C | 注入长度与关节范围异常的单铰链序列 | 投影后的轨迹、修复前后误差 |
| D | OpenSim 4.6 随附 Arm26 参考运动 | 净力矩、坐标功率、肌肉激活和力量估计、原生求解日志 |

## 安装与运行

最低 Python 3.11。OpenSim 4.6 Python 绑定使用 Python 3.11–3.13。Demo C 和纯 NumPy 测试只需要 NumPy。A、B、D 需要 OpenSim 4.6 及官方模型目录。D 和集成测试另需同版本 `opensim-cmd`。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[opensim]'
```

macOS 已安装同版本 OpenSim App 时，可以使用 App 自带的绑定和 CLI。本次使用 Python 3.12 的既有本机环境。

```bash
export PYTHONPATH="/Applications/OpenSim 4.6/sdk/Python${PYTHONPATH:+:$PYTHONPATH}"
export HME_OPENSIM_MODELS="$HOME/Documents/OpenSim/4.6/Models"
export HME_OPENSIM_CLI="/Applications/OpenSim 4.6/bin/opensim-cmd"

python -m biomechanics.examples --models "$HME_OPENSIM_MODELS" \
  --cli "$HME_OPENSIM_CLI" --output out/run-001
python -m unittest discover -s tests -v
```

从 GitHub 仓库运行时，进入 `agent03-biomechanics` 目录执行命令。共享数据契约测试还需把仓库根目录加入 Python 路径，例如 `export PYTHONPATH="$PWD/..:${PYTHONPATH:-}"`。

使用 `--demos C --output out/constraints-001` 可单独运行无 OpenSim 示例。每次使用新的输出路径。OpenSim CLI 的路径可传给 `--cli` 或通过 PATH 解析。双击 A 输出的 `full-body.html` 或 B 输出的 `skeleton.html` 查看计算骨架。播放器支持拖动旋转和逐帧浏览。

- [接口和集成约定](docs/API.md)
- [软件测试、差异及真实实验状态](docs/VALIDATION.md)
- [采集手册与验证实验](docs/FIELD_PROTOCOL.md)
- [依赖、许可与候选工具](docs/DEPENDENCIES.md)
