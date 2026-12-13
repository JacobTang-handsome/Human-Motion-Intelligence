# v0.1 验收与选型

## 软件验收

在 macOS arm64 的 Python 3.12.16 和 3.14.6、SQLite 3.54.1 下测试。先运行 SQLite 官方教程中的内存表与参数查询示例的简化版，再运行 Agent 01 demo 和 verify。共享 contracts 的 Git blob 4df671e7a761be2afdc17ddcd347be8f80a69e12 与 GitHub 主仓读取结果一致。未改公共协议。测试命令见 README，随包 example/ 包含实际报告。

| 最小验收 | 测试内容 |
|---|---|
| 批量写入 | 11 个模拟档案，4 个日期，两个项目，批事务错误回滚 |
| 个人历史 | 删除测试用户后重开，10 人各 14 条个人、1 条通用、1 条专家动作 |
| 新信号和 Top-K | 独立 IMU 查询，三种距离，过滤、排除自身、稳定排序 |
| 关联资产 | 取回合成三关节骨架、器材轨迹、表现，检查时间、坐标和四元数。视频等为链接测试 |
| 异常 | 每人注入一次 4 倍幅度，逐人检查唯一异常 ID。另测与异常相同的新输入、正常输入、冷启动 |
| 双基准 | 模拟教练确认、撤回、历史分布、拒绝无证据的目标 |
| 校准 | 检查校准时间、12 条配对、未覆盖动作与待复核候选 |
| 隔离和删除 | 错误令牌、跨用户样本、撤销后旧句柄、两表清零及同库其他用户完整 |
| 附加 | 时序指标、月周日、器材和条件、干预差值、审计版本、禁止覆盖、Agent 01 五路联调 |

Agent 04 共 12 项通过。Agent 01 单独回归 14 项中 12 项通过，缺少 SciPy 及 PyArrow/DuckDB 跳过两项。Agent 01 示例中的五路 430 条样本含质量标记，默认清洁队列会排除该事件。全部结果基于程序生成的模拟数据，不构成对真实动作识别能力的估计。

## 工程取舍与依赖

- 运行依赖仅 [CPython](https://docs.python.org/3/license.html)（PSF License Agreement）、[SQLite](https://sqlite.org/about.html)（公有领域，要求带 JSON 函数）、HME 内部 data_engine.contracts 0.1。集成测试还用本项目 Data Engine 示例。未见内部项目独立商业授权声明，外部分发前由权利人确认。没有新增第三方包、外部人体数据集或权重。
- [SQLite 教程](https://docs.python.org/3/library/sqlite3.html) 支持本地事务。单人批次写入、审计和外键删除是首版重点。[DuckDB 与 Parquet](https://duckdb.org/docs/stable/guides/performance/file_formats) 留给只读跨会话分析，避免首版同时维护两套可识别数据副本。
- [PostgreSQL](https://www.postgresql.org/) 和 [pgvector](https://github.com/pgvector/pgvector) 适合未来服务端多用户与向量索引。个人库优先精确 KNN，不维护常驻服务或 [FAISS](https://github.com/facebookresearch/faiss) 外部索引，删除和授权只需走同一事务。
- 参考 [tslearn 多变量 DTW](https://tslearn.readthedocs.io/en/stable/user_guide/dtw.html) 与 [Sakoe 与 Chiba 1978](https://doi.org/10.1109/TASSP.1978.1163055)。使用标准库自行实现短序列动态规划并额外归一化，结果不可直接等同 tslearn 默认数值。动作模式数未知，先用距离连通分量，避免预设 K。时序特征用确定性 SI 统计量。
- [DVC](https://doc.dvc.org/user-guide/glossary) 适合后续受控训练数据发布。个人库采用事务内追加版本和摘要链，以免删除遗漏缓存。上述候选未安装、未捆绑，也未对其进行性能基准或商业部署验收。

## 尚未验收的物理实验及下一步

1. 先使用本人授权数据。对 SportTag 做静止、轴向、量程和时间同步核验，核对饱和、缺帧、时钟漂移。分别登记模型和安装版本。
2. 在挥棒笼分日期、强度和器材采集配对视频、IMU、三维轨迹与独立表现测量。审核坐标变换、时序误差及视觉遮挡。未经复核的重建保留 reconstructed。
3. 由教练盲评相似动作和目标适用性，按日期留出测试，统计 Top-K 命中、异常误报和漏报。按安装位置标定距离权重与阈值，验证单独使用模长造成的方向混淆。
4. 下一版本优先加入按任务限定的授权、外部资产删除回执、校准与模型生效区间、按来源分层的配对质量、带方向的多通道特征和规模压测，再决定是否引入索引或分析副本。
