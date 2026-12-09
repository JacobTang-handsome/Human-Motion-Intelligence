# HumanMotionEngine Data Engine v0.1

Human-Motion-Intelligence / Agent 01。统一记录独立设备时钟上的运动数据，将原始文件、SI 数据、同步残差、校准和运动事件保存为可追溯的会话。

## 运行

在这个目录执行下列命令。核心使用 Python 3.11+ 标准库，支持 macOS 和 Linux。

```bash
python3 -m data_engine demo /tmp/hme-demo-v01
python3 -m data_engine verify /tmp/hme-demo-v01/datasets/demo-swing
python3 -m unittest discover -s tests -v
```

`demo` 需要一个新目录。生成的 `inputs/config.json` 可直接作为配置模板。可安装为 CLI，经 PyPI 安装扩展时需要网络。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[analytics,dsp]'
hme demo /tmp/hme-demo-parquet --parquet
hme ingest /path/to/config.json /path/to/owner-only-datasets
hme schemas /tmp/hme-contracts-v01
```

| 使用任务 | 入口 |
|---|---|
| 接入自有设备、对齐、输出、授权和删除 | [API 与接口契约](docs/API.md) |
| 查设备原始 IMU 能力、版本和许可 | [生态与依赖](docs/ECOSYSTEM.md) |
| 按台架步骤获取真实同步和校准数据 | [实物实验操作手册](docs/HARDWARE.md) |
| 核对验收结果、失败案例和下一阶段 | [验收记录](docs/VALIDATION.md) |
| 读取或生成公共 JSON Schema | [schemas](data_engine/schemas) |
| 用 DuckDB 读事件文件 | [query.sql](examples/query.sql) |
