# 接口及 Agent 01 变更提案

## 数据边界

datasets.load(samples, owner, grant, check, start_ns, frames, day, group, lengths, y, label, sport) 接收 Agent 01 的 Sample 列表。除 samples 外均为关键字参数。check(owner, session_id, grant) 必须由可信宿主校验授权范围、用途、有效期和撤回状态。示例使用模拟数据。仅接受同一运动员、会话、事件，已同步、有 calibration_id 的 world_z_up 样本。设备原始时间和时钟域仍由 Agent 01 保存。原生 IMU 必须先转换到世界系，视觉需先从三维点得到水平段方向。禁止仅重命名 frame_id。窗口起点为统一轴 ns，100 Hz 最近邻，支持半径 20 ms，离线可使用未来样本。标记异常、空值和超距点置零并屏蔽。重复时刻、未知安装槽、混合器材直接拒绝。

|槽|modality / body_location|values 字段|SI 单位|归一化除数|
|---|---|---|---|---:|
|0|imu / equipment|gz|rad/s|10|
|1|imu / wrist|gz|rad/s|10|
|2|vision / arm|yaw|rad|1|
|3|emg / upper_arm|rms|V|0.001|
|4|pressure / foot|pressure|Pa|100000|

每槽一个设备。Event.x 为 [T,5,2]，末轴是值及 [0,1] 质量。Event.lengths 为上臂、前臂、握点至器材末端长度 m。Event.y 为 [T,3] 展开后的上臂、前臂、器材世界偏航 rad，推断时 y 和 label 为 None。日序 day 必须可跨会话排序，连续重复动作共享 group。授权参考必须带 review_id，普通重建、估计、伪标签不得监督训练。设备缺失通过 only(*slots) 表达。Demo 使用 48 帧，训练批次等长。外部真实数据未验证，原始视频与 EMG 不落盘。

## 模型与检索

所有基线调用 Model(name, cfg).fit(events)、predict(event.blind())、evaluation.evaluate(model, events)。输出均为 [T,3] 弧度。A 在假设初始角 -0.9 rad 下梯形积分，按固定比例推断手臂。B 使用 Agent 04 DTW 选三条历史，线性统一时长，按当前角位移差修正再平均，不复用 DTW 路径。C 为 GRU。D 训练 4 维运动员嵌入并随机屏蔽身份，新用户从零向量开始，以六个岭回归参数拟合三通道残差。E 独立模态 Linear 编码和位置嵌入，按质量加权拼接，训练随机丢弃非必需设备。F 用视觉教师输出 60% 和配对角度 40% 监督仅用器材的学生。运动和器材 ID 用于检索、筛查和校准，网络输入使用长度，未学习项目嵌入。

retrieval_augmented.from_memory(personal, samples, query, paired, k) 对已绑定的 Agent 04 Personal.search 执行 DTW。samples 为该事件原始六轴 IMU Sample，paired 为获授权的 event_id 到 Event 对照。仅返回同人、同项目、同器材和安装、更早日期且不同组的配对轨迹。Agent 04 骨架不会自动升级为参考角。筛选在检索后，候选不足时可增加 k。传给 Estimate 的 history 需在验证前冻结。模拟主实验直接使用内存历史，数据库路径单独集成测试。

Config.weights 控制位置、旋转、器材角速度、骨长、肘角范围、时间差分及握持误差。调用 Agent 03 bone_length 和 joint_limit。固定骨长和刚性握点由正运动学构造，两项通常恒为零。时间项惩罚与配对目标的速度差，不直接压低运动速度。可选动力学尚无独立外力观测。肘角 [0,2.6] rad 仅为模拟约束。

## 候选、置信度与补采

Estimate(models, train, cal, history, alpha=.1) 冻结独立模型和个人历史。predict(e, costs=..., days=..., error_m=..., target=[m/s,s], baseline=..., novelty=...) 返回局部字典。观察一致性按可用的器材、手表角速率、视觉上臂方向及关节越界代价排序。非有限解剔除，保留候选成本和角度，不把排序分数解释为概率。候选集不保证覆盖所有可行解。

positions_m 顺序为肩、肘、腕、器材末端。rotations_wxyz 为三段绝对姿态。metrics 为末端峰速和相对窗口起点的峰值时刻。interval 两行依次为下界和上界，各自拼接按时间展开的 12T 个坐标、3T 个偏航、两个指标。旋转不确定性用偏航区间表示。ensemble_variance 仅含网络，candidate_variance 含检索。用独立日期配对事件的最大标准化残差做 split conformal，尺度是候选标准差和物理量下限的较大者。仅同分布可交换事件才适用覆盖率解释。跨人、跨日期漂移、同日重复会破坏假设。OOD 用训练角速度的均值、标准差、绝对峰值、最大相邻差的最大标准化偏差，阈值取 4 与训练最大值的较大者。来源、用户或槽组合未校准时标记 OOD。质量不足或 OOD 时区间仅作调试。完全无器材观测时只返回拒判和请求。

Controller.request(State) 按相对容差、可用设备成本、历史误差、分布新颖度、间隔天数及器材安装变化生成 CalibrationPlan。costs 只列可用设备，缺少设备在 unavailable 返回。默认建议 5 次，多原因 10 次，覆盖率至少 95%、同步误差至多 5 ms、无饱和且需复核。均为待验证工程阈值。可注入 InformationGain 回调，当前按每条规则局部选取，可能同时请求手表和视觉。肌肉和足底触发依赖外部输入，当前网络不推断这两项。技术提示只允许相对给定目标的峰时比较。目标冲突时拒判。

uncertainty.wire(result) 逐量产出 Agent 01 MotionEstimate，标记 estimated，附区间半宽。CalibrationPlan.wire(...) 产生公共 CalibrationRequest。建议 Agent 01 后续评审统一安装槽、目标量定义、候选 ID、区间覆盖水平、校准动作数、缺失设备和质量门限。在此之前仅在局部结构保存，未改公共协议。

## 生命周期

Updates(model, owner).update(new, valid) 按覆盖率和峰值过滤，保留至多 32 次回放，用后续独立日期 MPJPE 严格改善作为接纳条件。失败保留原参数，成功后 rollback() 恢复上版。日期只消费一次，回滚栈在进程内。低层 adapt() 用于离线对照，线上应经 Updates。每次换模型后应重建区间快照。

仅支持可信单机研究进程。撤回授权先阻断读取、撤销 Agent 04 权限和删除其数据，再对 Updates、Model、Estimate 各存活实例调用 forget（Updates 不传参数，其余传 owner），删除受影响的本地输出、检查点和备份。共享训练参与者必须停用并重训模型，不能靠删除适配器消除贡献。权限由宿主执行，内存对象可被可信调用方直接构造，未提供多租户隔离、自动跨库删除或加密服务。示例只写匿名模拟数据。
