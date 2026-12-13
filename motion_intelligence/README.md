# Motion Intelligence v0.1

本地研究原型，用固定肩、单侧两段手臂和刚性器材检验稀疏传感、多解、个体适配及补采请求。世界坐标右手 Z-up，三维坐标的 z 固定为 0。没有躯干、腿、平移、击球检测或全身恢复能力。模拟结果仅用于检验软件行为。

## 快速运行

从解压目录或已合并的 HME 根目录运行。独立包附带本次验证所需的 HME 依赖快照，合并时仅采用 motion_intelligence 目录。在 HME 主仓中，先执行以下环境设置加载 Agent 03。后两项也兼容 Agent 03 和 04 各自位于同级目录的本地开发布局。

```bash
export PYTHONPATH="$PWD:$PWD/agent03-biomechanics:$PWD/../agent03-biomechanics:$PWD/../agent04-memory"
```

新环境使用 Python 3.12 和以下命令。本机已有 ai 环境时可跳过创建及安装，直接使用该环境的 python。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r motion_intelligence/requirements.txt
python -m unittest discover -s motion_intelligence/tests -v
python -m motion_intelligence.examples.public
python -m motion_intelligence.examples.demo --seed 7 --budget 10 --out runs/demo7
```

输出目录必须不存在。Mac 默认 CPU。可尝试 --device mps，NVIDIA 需匹配驱动的 PyTorch CUDA 构建及 --device cuda。先检查 torch.backends.mps.is_available() 或 torch.cuda.is_available()。仅 CPU 经验证。默认 45 epoch、单线程全批训练。--budget 控制主实验个人历史条数，0 跳过 B 和更新，独立的样本量曲线总是使用另外生成的嵌套前缀 0/10/20/50/100/200/500。模拟随机种子同时改变数据和初始化。

## 如何读结果

- report.md 提供表格与传感器消融。report.json 含训练损失、配置、全部指标、适配曲线、更新日志、异常请求和公开数据检查。validation 保存实际运行记录。
- example.json 包含首例所有候选、选中轨迹、区间、证据和补采计划。wire_preview.json 是末帧及事件级公共输出示例。calibration.json 是 Agent 01 请求或 null。
- D.pt 保存 D 的权重、配置、匿名索引、训练日期和适配器。Model.restore(path) 使用 weights_only。C.pt2 为 torch.export 导出的固定批次 1、48 帧 CPU 图，输入依次为 float32 [1,48,5,2]、float32 [1,3]、int64 [1]。导出阶段会出现 GRU 内部 _flat_weights 警告，回读后对比 12 个输入通过。只加载可信本地产物。其他模型可通过 Model.save 保存神经权重，A 只需配置，B 按授权重取历史。完整集成快照和回滚栈未持久化。
- [验收与采集计划](VALIDATION.md) · [协议和接口](INTERFACE.md) · [依赖与研究清单](SOURCES.md)

## 最小推断

```python
from motion_intelligence.datasets import simulate
from motion_intelligence.baselines import Model, Config
from motion_intelligence.evaluation import evaluate

train = list(simulate(1, 0, 12))
test = list(simulate(7, 2, 3))
m = Model("C", Config(epochs=5)).fit(train)
yaw = m.predict(test[0].only(0).blind())
print(yaw.shape, evaluate(m, test))
```

对外优先使用 uncertainty.Estimate.predict。基础 Model.predict 只返回角度，不替代风险判断。完整调用见 training.run。
