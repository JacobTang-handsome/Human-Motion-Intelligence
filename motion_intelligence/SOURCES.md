# 依赖、公开数据与研究隔离

本次运行仅使用自写模型、本地 HME 接口、Python 标准库、NumPy 和 PyTorch。没有导入以下论文的训练代码、人体模型或预训练权重。许可按代码、数据、权重、人体模型分别判断。未核实的资产不进入训练和分发包。

## 实际依赖

- Python 3.12.13，PSF。NumPy 2.5.1，本机元数据 BSD-3-Clause、0BSD、MIT、Zlib、CC0-1.0。PyTorch 2.13.0，元数据 Apache-2.0、LLVM exception、BSD-2-Clause、BSD-3-Clause、BSL-1.0、MIT。独立包不再分发这些二进制，部署须保留所用构建及底层库通知。参考 [GRU 示例](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html) 和本机同版本 docstring。
- 本地 HME 快照来自 Agent 01 5da0412 的公共 contracts，Agent 03 99b2b2b 的 constraints，Agent 04 dcd338d 的 motion_memory。内部联调使用，未为 HME 设立新的第三方授权。SQLite 使用 Python 自带 JSON 支持。
- Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013). [Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K). UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。examples/uci_gyro.json 摘取 [测试文件](https://github.com/njcaminiti/UCI-Human-Activity-Recognition/blob/master/UCI%20HAR%20Dataset/test/Inertial%20Signals/body_gyro_z_test.txt) 前三行，将科学记数文本转换为 JSON，源 blob 8e0c93642c7fbe17f2b1c509909c89ea677c8e99。只做独立 DTW 检查。

## 研究路线与许可核查

|项目|借鉴点与当前处理|
|---|---|
|[Deep Inertial Poser](https://github.com/eth-ait/dip18)|时序依赖与稀疏 IMU。代码 GPL-3.0。[DIP 下载许可](https://dip.is.tue.mpg.de/license.html) 限非商业用途，模型和数据隔离。|
|[TransPose](https://github.com/Xinyu-Yi/TransPose)|分阶段估计关节和根平移。代码 GPL-3.0，外链权重未获独立使用确认。|
|[Physical Inertial Poser](https://github.com/Xinyu-Yi/PIP)|运动学与物理优化结合。GPL-3.0，外链权重、人体模型、数据分别隔离。|
|[Fast Inertial Poser](https://github.com/bachongyou/FIP_inference)|形状条件和推断路径。GPL-3.0，外部 ckpt 与 data 单独审核。|
|[IMUPoser](https://github.com/FIGLAB/IMUPoser)|可变消费设备组合。代码限非商业研究。[数据集项目页](https://www.figlab.com/research/2023/imuposer) 未据此确认数据和权重商业许可。|
|[MobilePoser](https://github.com/SPICExLAB/MobilePoser)|可穿戴定位及姿态。CC BY-NC-SA 4.0，商业另行授权。|
|[DiffusionPoser](https://diffusionposer.github.io/)|多传感器条件、自回归扩散、压力鞋垫。项目网站授权不涵盖模型。没有确认可执行的官方发行包及权重授权，本机命令行外网 DNS 也不可用，未运行其官方示例。|
|[DiffCap](https://xufeng.site/publications/2025/%E6%BD%98%E5%B0%91%E5%8D%8E/DiffCap.pdf)|单目和 IMU 联合条件。未确认可授权的官方代码与权重，未复现。|
|[AMASS](https://amass.is.tue.mpg.de/license.html) 与 [SMPL](https://smpl.is.tue.mpg.de/modellicense.html)|数据集与模型各自受限，商业授权需单独处理。未下载或用于生成训练数据。|
|[MultiSenseBadminton](https://github.com/dailyminiii/MultiSenseBadminton)|仓库 LICENSE 标明 MIT。[Figshare 集合](https://doi.org/10.6084/m9.figshare.c.6725706.v1) 按子文件核查许可、影像使用和再分发范围，未将代码许可外推至数据。|

GPL 并非禁止商业使用。为避免将未评估的分发义务引入本模块，使用独立实现。后续只在独立研究环境登记来源、版本、哈希、许可和用途，禁止直接将受限数据产生的权重复制到产品模型目录。这里没有完成论文级基准复现。
