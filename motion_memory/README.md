# Personal Motion Memory v0.1

从项目根目录运行。Python 3.11+，自带 sqlite3 且支持 JSON 函数。无需 pip、网络、模型权重或 GPU。独立包内已附 Agent 01 的代码，合入 HME 时只复制 motion_memory/，沿用仓库的 data_engine/。

```sh
python3 -m unittest discover -s motion_memory/tests -t . -v
demo_dir="$(mktemp -d)"
python3 -m motion_memory.examples.demo "$demo_dir/sim.sqlite"
python3 -m motion_memory --help
```

演示拒绝覆盖现有数据库。随包 example/ 下有预生成的模拟数据库、演示令牌及运行报告。下面的代码可供 Agent 05 直接试用。

```python
from pathlib import Path
import json
from motion_memory.api import Memory
from motion_memory.examples.demo import capture
from motion_memory.versioning import encode

db = Memory("example/sim.sqlite")
tokens = json.loads(Path("example/sim.sqlite.simulated.json").read_text())["tokens"]
u = db.bind("sim00", tokens["sim00"])
scope = dict(sport="baseball", kind="swing")
q = capture(i=9, scale=1.007, paired=False).samples
hits = u.search(q, k=3, method="hybrid", quality="clean", **scope)
print(hits[0]["historical"]["assets"])
print(encode(u.calibration(q, expected=["bunt"], **scope)))
print(encode(u.trends("week","speed","m/s", **scope)))
print(encode(u.effect("drill","speed","m/s")))
db.close()
```

## 接入与数据字典

公共类型直接引用 data_engine.contracts v0.1。schemas 中的 Profile、TrainingSession、Capture 等均为本模块封装，未修改协议。参数名和必填项见 schemas/__init__.py。examples/demo.py 的 populate 展示了完整写入过程，tests/test_integration.py 示范先验证 Agent 01 manifest 再导入事件。所有业务接口面向可信本地调用进程。

1. 由上层生成不可识别的随机 athlete_id 并实际取得授权。Memory(path).register(Profile(...), consent_id) 返回一次性展示的随机访问令牌。妥善保存在系统钥匙串。bind(owner,token) 获得受限接口 u。模拟和真实档案必须使用不同 ID。档案提供运动项目、惯用侧和器材。
2. u.record 顺序录入 BodyModelVersion、TrainingSession，按需录入 CalibrationHistory。身体参数为带 SI 单位后缀的稳定参数，effective_ns、start_unix_ns、unix_ns 均为 UTC Unix 纳秒。动态能力从 profile()["capabilities"] 的日期、动作及 MotionOutcome 序列读取。校准参数字典可放 Agent 01 CalibrationRecord。已有校准 ID 可引用尚未导入的外部记录，缺失时只返回已有记录。
3. 从已验证的目录调用 from_engine(dataset/"events"/"0001","tag",0.7)。强度由调用方提供，范围 0 到 1。使用 dataclasses.replace 补充 assets 和 outcome。u.ingest([capture,...]) 原子批量写入，失败整批回滚。单个档案下 event_id 唯一，重复 ID 抛 sqlite3.IntegrityError。原始记录指传入的完整 Capture，设备原始文件仍由上游管理。
4. primary_stream 指定唯一检索流。所有 Sample 按事件时间窗、身份和 stream_ids 校验。主流需有至少两个严格递增样本，ax/ay/az 为 m/s²，gx/gy/gz 为 rad/s。原设备时间、时钟域、质量、来源、不确定性均保留。拒绝空通道和未同步时间，缺测不插零。多流中任一质量标志都会使事件标为 flagged。相对时间加会话起点，Unix 时间直接使用。
5. 三维 Asset 要求右手 world_z_up，时间轴与事件相同。skeleton.payload 含 timestamp_ns 数组及 joints_m 字典，每个关节对应 N×3。trajectory.payload 含 timestamp_ns、xyz_m，可带 N×4 单位四元数 wxyz，表示器材到世界的主动旋转。每类建议一个轨迹。相机、OpenSim、SMPL 与设备原生坐标必须在上游转换。video、biomechanics、emg、pressure 等可携带不透明受控 URI、摘要、单位及元数据，接口不自动打开外部文件。EMG 等也可作为 Sample 保存。参考来源必须含 review_id。
6. u.record(MotionAnnotation(...)) 追加标签版本。u.record(TrainingIntervention(...)) 使用同一 intervention_id 追加执行情况、随访和混杂因素。证据须早于干预，随访不早于干预。effect 只计算指定事件中相同指标、相同单位的后均值减前均值，缺测返回 None。关联不能证明因果。
7. 输入错误通常为 ValueError，缺少关联 ID 为 KeyError，权限失败为 PermissionError。接口默认返回 Python 对象，encode 可转规范化 JSON。

### 查询

| 调用 | 规则 |
|---|---|
| u.history(**filters) | 按 UTC 时间升序。可过滤 library、sport、kind、equipment_id、body_location、device_id、session_id、condition、quality、intensity=(lo,hi)、simulated |
| u.records(category) | 本人所有版本，按写入顺序。类别 profile、consent、model、session、calibration、raw、event、annotation、baseline、intervention |
| u.search(samples,k,method,**filters) | 单个主 IMU 流，默认同安装位置和同模拟状态，排除相同 event_id。建议显式指定项目、动作及 quality。结果为距离升序的历史候选，不能作为当前骨骼或真实标签 |
| u.clusters(sport,kind,**filters) | 建议按安装位置和质量分组。输出簇成员、常见簇、稀疏簇、异常事件和分数 |
| u.baseline(sport,kind,mode,selected,**filters) | 写入版本。historical 默认所有清洁个人事件，含真实习惯中的离群点。target 仅接收显式选中的个人动作，要求最新教练确认或有实测或审核参考表现。教练身份和成绩优劣由调用方核验。模拟目标仍标 simulated |
| u.trends(group,metric,unit,higher=True,**filters) | day、week（ISO 周）、month、equipment_id、condition。返回分组及总体最佳值与事件 ID、均值、个数及技术分布。耗时类用 higher=False。跨项目比较前先限定项目和动作 |
| u.calibration(samples,sport,kind,expected=[]) | Agent 05 使用，默认同项目、同动作、同安装位置、clean。本设备最新校准及历史、最新登记模型、配对数、距离、异常分数、未覆盖动作、优先复核 ID。配对只表明同事件有至少两帧骨骼，未验证同步精度。当前事件未入库时由调用方保存原始信号 |

population 和 expert 是按拥有者隔离的授权副本，expert 还需审核 ID。默认查询 personal。系统不跨用户共享原始数据，不自动把参考动作变为目标。干预记录形成第四类库。

### 特征与算法

- duration_s 为首末 IMU 时间差。峰值为三轴模长最大值，保留输入中的重力分量。峰时取第一次达到峰值距首帧秒数。RMS 为模长的均方根。phases_s 是角速度达到峰值 20% 的首时刻、峰时和末时刻，仅作粗分段。全零时不具备阶段意义。
- orientation_change_rad 为器材首末旋转最短夹角，不能还原整圈旋转。wrist_path_m 是 wrist 关节逐帧欧氏路径长度。没有相应观测返回 None。历史分布保存数量、均值、总体标准差及范围。一致性为 1/(1+各嵌入分量总体方差之和的平方根)，单条记录为 1，不能证明可重复性。
- norm32-v1 将加速度、角速度模长按时间线性插值到 32 个点，分别除以 10 m/s² 和 10 rad/s。向量为展平波形除以 √32，再附加以 1 s 为尺度的时长。vector 做精确欧氏 KNN。dtw 使用双通道平方欧氏代价，允许水平、垂直、对角步，最小累计代价除以较长序列长度后开根。hybrid 为两距离等权平均。方向不同但模长相同可能混淆。无训练权重或置信度承诺。
- 以历史留一最近邻距离的中位数加 4×1.4826×MAD 为连通半径，最小值 0.08。至少三条的连通分量标记常见。历史异常分为最近邻距离除半径，超过 1 提示复核。新信号优先与常见簇比较，无常见簇时使用全部记录。少于四条只提示覆盖不足，分数为空。高价值列表优先新输入和缺骨骼的稀疏簇。重复异常可形成新簇，链式相邻可能合并不同模式。阈值未经人体实验校准。
- 查询为精确扫描，DTW 每对 32²，聚类时间和内存均为 O(n²)。适用于个人小样本。无自动训练、在线诊断、视觉重建或受伤风险判定。

## 导出、导入与删除

```sh
python3 -m motion_memory export example/sim.sqlite sim00 snapshot.json
python3 -m motion_memory import example/sim.sqlite sim00 batch.json
```

交互输入对应令牌。导出文件不可覆盖，可加 --revision N。导出为含身份、dataset_version、sha256、records 的本人审计快照，不含令牌。批量导入格式为 Capture JSON 数组，可用 encode([capture1,capture2]) 生成。迁移时先在空库注册并重建对应模型、会话，再提取快照中 category 为 raw 的 body 列表导入。快照不能原封不动作为 batch.json 使用。标签、干预等需按原顺序另行 record。

SQLite 启用外键和 secure_delete，原始事件及派生版本仅追加。逐用户 SHA-256 链覆盖上一哈希、身份、修订号、类别、键、版本、写入时间和正文。db.export(owner,token,revision) 重新校验链。需要外部保管摘要才能检测恶意重写或尾部截断。db.revoke(owner,token) 立即阻断后续业务读写。db.delete(owner,token) 即使撤销后仍可级联删除，不能撤回。最后 db.close()。

本机可信单进程原型，未加密，令牌只控制公开 API。拥有文件访问权或能执行任意 Python 的人可绕过此边界。演示令牌明文仅用于虚拟数据。真实数据需独立受限目录、加密磁盘、上层身份与教练权限核验、授权范围及到期管理。删除不覆盖导出副本、外部媒体、上游原件、系统快照或备份，需由管理方同步清理。禁止将真实数据库和密钥提交 Git。
