# Flash ALOHA 详解与复现条件

论文题名为 *ALOHA Lightning: Learning Fast and Precise Manipulation*，项目与代码使用 Flash ALOHA。本文按 arXiv v1 和 2026-11-23 查到的官方源码提交 `aec35bb7d29bf16fe360fd5abe71f976356b5a24` 核对。 [论文全文](https://arxiv.org/html/2611.21919v1) · [作者项目页](https://johnyao93.github.io/flash-aloha/) · [官方代码快照](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/README.md)

**对 LiteArm + LiteGrip 拖拽采集，最直接可复现的是关节投影遮罩。** 用曝光时刻附近的关节位置预测示教手臂可能出现的区域，在训练和无人推理时抹去同一位置。只需要 RGB、对应关节和相机几何。原论文的双臂高速采集、ACT 训练和动作块平滑另有硬件、数据和实时性条件。

| 想做什么 | 从哪里开始 |
| --- | --- |
| 理解论文机制 | [系统流程](#1-系统怎么工作) · [图像遮罩](#2-如何从关节算出遮罩) · [动作平滑](#3-动作块为什么要重叠平滑) |
| 看论文效果和已有复现 | [论文结果](#4-论文报告了什么) · [本地复现条件](#6-没有真机数据时复现遮罩) |
| 跑官方工程或重做实机实验 | [官方工程与原论文复现条件](#5-官方工程与原论文复现条件) |
| 用在后续采集的单臂数据 | [LiteArm 和 LeRobot 的接入条件](#7-litearm-和-lerobot-的接入条件) · [验收指标](#8-怎样证明遮罩值得保留) |

## 1. 系统怎么工作

Flash ALOHA 把三个问题放在不同环节解决。采集端让操作者直接在真实任务空间拖动执行臂，减少在远处操纵一套主臂带来的手眼协调负担。视觉端压低“操作者入镜”这一采集特有线索。执行端减少策略换动作块时的目标跳变。 [论文 §I、§III、§IV](https://arxiv.org/html/2611.21919v1)

```mermaid
flowchart LR
    Demo["拖拽示教"] --> TrainObs["采集 RGB 与当前关节"]
    TrainObs --> TrainMask["用当前关节生成遮罩"]
    TrainMask --> Train["ACT 学习未来关节目标"]
    Train --> Checkpoint["策略与预处理配置"]
    Live["无人 RGB 与当前关节"] --> LiveMask["同一遮罩算法与标定"]
    LiveMask --> Policy["策略输出动作块"]
    Checkpoint --> Policy
    Policy --> Smooth["相邻动作块重叠混合"]
    Smooth --> PD["底层关节控制"]
```

### 1.1 机械臂、手柄和频率

论文使用成对的轻量 6 自由度机械臂，每臂配平行夹爪。ARX 和 HESSIAN 是两套硬件选择，高动态抛接试验用 HESSIAN。关节易反驱，操作者通过夹爪上的拇指柄和四指柄直接带动机械臂并开合夹爪。论文给出的重力补偿以关节位置和连杆质量模型计算补偿力矩，运行在 **100 Hz**，减少手推时要承担的重力负载。手柄和站位同时决定了手与末端之间的空间关系是否稳定。 [论文 §III、图 2](https://arxiv.org/html/2611.21919v1#S3) · [作者硬件指南和 BOM](https://docs.google.com/document/d/1GAxYQq6ppRNMVVDRZRWVP7z5HXIXlONxjdPNFYmqPC0/edit?usp=sharing)

三路相机是一路固定顶视、左右各一路腕视。腕视朝向夹爪指间，顶视记录工作区。论文描述以 **50 Hz** 保存三路 **640 宽 × 360 高**的 RGB、关节位置和速度。公开工程的 `bimanual.yaml` 则把任务的 `control_freq` 设为 **100 Hz**。整条链路里，补偿循环频率、相机曝光频率、训练动作采样率和执行循环频率都要各读其定义。代码里的相邻控制采样还可能引用同一幅相机图像。复现时以实际记录的动作率、相机时间侧车和帧 ID 为准。 [论文 §III](https://arxiv.org/html/2611.21919v1#S3) · [双臂任务示例](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/src/config/tasks/bimanual.yaml) · [官方原始数据读取](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/docs/raw_training.md)

### 1.2 学习的输入和标签

拖拽时，操作者移动的是执行臂，原论文用记录的真实关节轨迹提供监督。设当前图像为 $I_t$，测得关节状态为 $q_t$。论文使用 ACT（Action Chunking with Transformers），从遮罩后的多视角和当前状态估计后续一段关节目标。底层 PD 跟踪这些位置目标。力矩补偿供采集阶段使用，论文策略的观测模态为视觉和本体状态。 [论文 §IV、§VI](https://arxiv.org/html/2611.21919v1#S4)

做数据适配时，以**当前观测的关节位置**做 FK，以数据集的**动作列和其时间定义**训练。官方当前原始数据读入保持同一行的 `commanded_action`，训练采样器可另行定义对未来动作的取样。把公式里的未来预测理解为监督窗口，现有数据列无需手工平移一帧。官方双臂示例的状态和动作各 14 维，每臂 6 个关节加 1 个夹爪值。LiteArm 单臂接入沿用自身的 7+1 维契约，核对夹爪单位、开合方向和动作生效时刻。 [官方原始数据读取](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/docs/raw_training.md) · [官方双臂任务](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/src/config/tasks/bimanual.yaml) · [本仓库 LeRobot 接入](../../../../occlusion-masking/LEROBOT_WORKFLOW.md)

## 2. 如何从关节算出遮罩

### 2.1 先用末端位置找到候选区域

拖拽者握住固定把手时，手的位置与机器人末端具有稳定关系。用 FK 求出腕部或末端参考点，在其周围定义米制多边形，然后在相机上投影、填充，把覆盖的 RGB 置零。顶视遮每条臂腕部附近的手和前臂。某条机械臂自己的腕部相机保留面对任务的区域，同时可以遮另一条机械臂手柄周围的操作者手部。几何规则的输入来自机器人和标定，运行时无需额外的人体分割模型。 [论文图 3、§IV](https://arxiv.org/html/2611.21919v1#S4) · [官方遮罩实现](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/src/utils/masking.py)

官方当前配置有四类操作。

| 操作 | 输入与作用 |
| --- | --- |
| `project` | 用米制三维角点，绑定 `base`、`wrist` 或 `end_effector`，经标定投影到顶视或腕视。双臂可引用 `self` 或 `other` |
| `region` | 用图像宽高的比例区间定义固定矩形，适合稳定边缘或固定人体站位 |
| `blank` | 整路相机置黑，用于比较某一路图像贡献 |
| `zero: proprioception` | 将本体输入置零，用于消融。上游有名为 `prioproceptive` 的策略，引用时沿用配置拼写 |

`end_effector` 组合顶视腕部矩形与腕视的另一臂多边形。上游还提供 `moving_block`、`overhead_left_90px` 等配置。单臂没有唯一的另一条臂时，`other` 规则会跳过。只装了一路自己的腕部相机时，需要根据该机位的实拍另选可用的规则。 [官方配置](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/calibration/masking/masking.yaml) · [官方图像预处理](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/docs/image_preprocessing.md)

### 2.2 投影需要哪些坐标变换

记 $T^A_B$ 为把 $B$ 系中的坐标变到 $A$ 系的齐次变换。$B_i$ 是机械臂 $i$ 的基座系，$E_i$ 是它的末端系，$C_i$ 是它的腕部相机系，$O$ 是公共顶视相机系。

1. 给定与图像对应的 $q_t$，FK 计算 $T^{B_i}_{E_i}(q_t)$ 和 wrist 参考点。官方公开实现的多边形跟随 link 原点，**角点方向沿臂基座轴**。腕部相机自身的外参链会使用末端的完整旋转和平移。
2. 对顶视，基座中的角点使用 $T^O_{B_i}$ 转到相机坐标。对自己的腕视，先算 $T^{B_i}_{C_i} = T^{B_i}_{E_i}(q_t)T^{E_i}_{C_i}$，再取逆将角点变到腕部相机坐标。
3. 若投影另一条臂 $j$ 的角点到腕视 $C_i$，用公共顶视系桥接两个基座。该变换是 $(T^O_{B_i}T^{B_i}_{C_i})^{-1}T^O_{B_j}$。
4. 对相机中的三维点 $(X,Y,Z)$，在已校正的针孔图像中使用 $u=f_xX/Z+c_x$、$v=f_yY/Z+c_y$，最后将投影多边形栅格化。角点落在相机后方、矩阵方向写反或模型关节轴错误，都可能让遮罩飞出画面或突然变得很大。上游为数值稳定会截住小深度，还应从叠图验真实投影。 [官方投影与坐标变换实现](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/src/utils/masking.py)

独立缩放至 $(W',H')$ 时，按 $W'/W$ 和 $H'/H$ 分别缩放内参的两行。裁剪、翻转和 letterbox 会同时改变像素原点或坐标方向，应显式更新内参及操作顺序。相机畸变明显时，要确认投影使用的坐标系与实际给模型的去畸变图一致。 [官方预处理与遮罩](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/docs/image_preprocessing.md)

| 必要信息 | 推荐怎么确认 |
| --- | --- |
| 每路使用的相机内参 $K$、标定分辨率和畸变 | 用已知尺寸的标定板采集视角覆盖充分的图像，检查留出图的像素重投影偏差 |
| 固定顶视到各臂的关系 $T^O_{B_i}$ | 用公共标定板或基座已知点复核，变换方向是基座坐标到顶视相机坐标 |
| 末端到腕相机的固定关系 $T^{E_i}_{C_i}$ | 手眼标定使用多组末端姿态与标定板观测，文件内保存相机坐标到末端坐标 |
| URDF 或 MJCF、关节零位、方向、顺序、单位与 link 名 | 用几组留出姿态比较图像中的腕部或标志点与 FK 投影，实拍与部署沿用同一台设备的标定 |
| 画面、关节、动作的时间关系 | 保存曝光或采集帧 ID、时间基准和关联关节采样。在快速段检查像素错位与丢帧 |

上游用棋盘格求相机内参与外参，提供 `scripts/cameras/camera_int.py` 和 `scripts/setup/calibrate_masking.py`。后者用同一个标定板在腕部、顶视间建立参考，并区分采集和求解阶段。仓库内的标定文件对应作者的一套装置。 [官方内参入口](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/scripts/cameras/camera_int.py) · [官方外参脚本](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/scripts/setup/calibrate_masking.py) · [官方标定目录说明](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/calibration/masking/README.md)

### 2.3 训练和部署为何要用同一个遮罩

有人的原图与无人原图共享 $q_t$ 时，它们得到相同的二值遮罩 $M_t$。假定 $M_t=1$ 表示要遮，模型输入的处理是 $I'_t=(1-M_t)\odot I_t$。这样模型在两端都看不见同一片区域，手是否存在对该片区域的像素不再可用。遮罩外的影子、反光、背景或相机位置变化仍可能造成分布差异。人、手和目标重叠时，遮罩还会丢掉关键信息，因此目标、夹爪、接触点和放置边界的可见性和人体覆盖率同等重要。 [论文 §IV、§V-C、§VI](https://arxiv.org/html/2611.21919v1)

原版公开工程保持原始录像，以 **共享 resize → 遮罩 → 通道和数值转换** 的顺序运行。训练配置用 `data.masking_strategy` 指定策略并把几何契约随 checkpoint 保存，直接推理读取并校验它。当前官方远程 client/server 路线拒绝带官方遮罩的 checkpoint。LiteArm 离线导出路线在保存分辨率的 RGB 上先遮罩，再进入策略自带的 resize/normalize。部署使用同一输入分辨率、相机键、通道次序和步骤。已遮罩的派生训练集直接进入模型处理流程。 [官方预处理合同](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/docs/image_preprocessing.md) · [LiteArm 部署接法](../../../../occlusion-masking/LEROBOT_WORKFLOW.md#部署接同一变换)

## 3. 动作块为什么要重叠平滑

### 3.1 论文的方法

一次 ACT 推理得到长度为 $T$ 的未来关节位置序列。当前块的末几步与下一次预测的前几步来自不同的图像和状态，即使它们描述的是同一执行时刻，也可能差一截。直接换块会使位置目标突变，经 PD 和机械系统传递成速度、载荷冲击或抓取误差。 [论文 §IV、图 4](https://arxiv.org/html/2611.21919v1#S4)

论文让新旧两个块在相同执行时刻重叠 $H$ 步，$0<H<T$。按重叠区的序号 $k$，新块权重可以写作 $w_k=\operatorname{sigmoid}((k-H/2)/\sigma)$。在重叠区从旧计划过渡到新计划。

$$
a_k=(1-w_k)\,q^{\mathrm{old}}_k+w_k\,q^{\mathrm{new}}_k
$$

这里的两个 $q$ 必须对齐到**同一实际执行时刻**。在无延迟的索引示例里，若 $T=24$、$H=4$，新块在旧块走完 20 步后更新。旧块的第 20–23 个样本与新块第 0–3 个样本相混。以 50 Hz 动作率计算，窗口是 80 ms。$H$ 决定过渡持续时长，$\sigma$ 决定从旧计划转向新计划的快慢。参数越重视旧计划，反应也越可能滞后。 [论文 §IV](https://arxiv.org/html/2611.21919v1#S4)

| 部署方法 | 预测与执行 |
| --- | --- |
| 直接换块 | 每次预测一块，执行规定步数后交给新块 |
| 论文重叠平滑 | 每次仍预测一块，只在边界混合两块对齐的目标 |
| Temporal Ensembling | 每个控制步都可重新预测块，把过去各块对同一时刻的预测加权。推理开销和旧预测的影响需实际测量 |
| 当前官方工程的 RTC（Real-Time Chunking） | 可训练模型接续已提交的动作前缀。需要对应训练支持，属于当前实现另外提供的选项 |

当前官方双臂 ACT 样例使用预测 100 步、每轮执行 50 步、边界 Sigmoid 混合 5 步，RTC 默认关闭。代码依据执行步数、块的起始偏移和剩余长度取混合区，并支持 `action_lookahead` 和独立的 `gripper_lookahead`。这些是样例配置值。具体任务应测量推理时延、执行跟随和夹爪开合时刻后再定。 [ACT 样例训练配置](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/src/config/training/bimanual_act.yaml) · [直接推理配置](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/src/config/inference/bimanual_act.yaml) · [混合实现](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/src/inference/inference_direct.py#L983-L1017) · [RTC 与 lookahead 说明](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/README.md#tuning-the-action-and-gripper-lookahead)

复现平滑先用离线动作序列检查样本对齐、窗口边缘、夹爪误触发、最大关节目标变化和速度/加速度约束。到真机再记录推理耗时、指令发出时间、实际关节反馈和夹爪状态。Sigmoid 权重只能缓和切换，不能保证指令速度、离散夹爪动作或动态安全满足设备限制。当前 LiteArm 复现的交付范围是遮罩和数据接入，未验证动作块平滑。 [本地复现范围](FLASH_ALOHA_REPRO_REPORT.md#1-复现范围)

## 4. 论文报告了什么

论文用每任务 50 条示教报告作者平台的表现。下面取整项任务成功率，保留失败率和同分结果。作者还用同一初始场景对比过视觉输入，指出扩散修补可能留下反光台面的手臂阴影或生成噪声。其 Inpainting 对照使用论文中的分割与扩散方案，本仓库另外测试过 ProPainter。 [论文摘要、§V-B、§V-C、Table I](https://arxiv.org/html/2611.21919v1)

| 任务 | 原图 | 论文 Inpainting | Flash ALOHA 遮罩 |
| --- | ---: | ---: | ---: |
| 拆叠杯 | 80% | 85% | 90% |
| 装电池 | 75% | 65% | 85% |
| 收餐具 | 100% | 100% | 100% |
| 叠短裤 | 90% | 80% | 100% |

Table II 中，拆叠杯的整项成功率从无平滑的 **65%** 到重叠平滑的 **90%**，Temporal Ensembling 为 **35%**。装电池三组分别是 **75%**、**85%**、**55%**。Table III 报告 HESSIAN 抛接任务完整成功率 **50%**、表中时间 **1.85 s**。因此阅读项目页的整体描述时，应具体到任务、硬件和对应表格。论文里的速度来自快速示教、跟踪能力与部署策略整条链路。对低速采集直接倍增控制频率或跳过若干动作，作者在装电池等精细任务上观察到明显成功率下降。 [论文 §V-D、§V-E、Table II–III](https://arxiv.org/html/2611.21919v1)

## 5. 官方工程与原论文复现条件

| 复现目标 | 需要准备 | 交付证据 |
| --- | --- | --- |
| 官方软件离线测试 | Linux 主机、Python 3.10、`uv`、固定提交和其依赖锁。用项目目录里的独立虚拟环境 | pytest 输出和软件版本，无需机械臂或摄像头 |
| 官方遮罩在新设备上的投影 | 录制图像和配对关节、URDF 与 PyKDL、顶视和腕视内参、各固定/手眼外参、匹配的相机和 link 名、姿态范围内的样片 | 原图和遮罩叠图、同输入的像素一致性、任务区域保留率 |
| 官方原生 ACT 训练和直接推理 | 原生录制、对应的 task 和 training YAML、匹配的 PyTorch/CUDA GPU 环境、能持续解码录像的 CPU/存储、完整 checkpoint。部署还需要 SDK、正确的起始姿态、相机与执行接口 | 可回读的训练/验证集、训练日志、checkpoint 元数据、真实无人闭环记录 |
| 原论文双臂任务及速度结果 | 与论文对应的双臂、低摩擦和可反驱机构、双指手柄/绑带、两腕一顶的 RGB 布置、标定、任务物件与初始状态协议、与速度相符的示教。抛接需 HESSIAN 那类实验所用平台及其高动态能力 | 按任务保留各对照的训练/评测配置、试次与成功判定、轨迹和视频。复核每阶段成功、完整成功、用时 |

### 5.1 可拿到的材料

- **公开代码**包括 ARX 的采集、原生数据读取、ACT/Flow 训练、直接和远程推理、标定及测试。软件仓库根许可证为 MIT，随附组件按各自许可证查看。`.python-version` 指定 3.10，当前快照的 Python 环境固定了 `torch==2.7.1`、`torchvision==0.22.1` 和 `lerobot==0.4.4`。 [根许可证](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/LICENSE) · [依赖表](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/pyproject.toml)
- **硬件搭建资料**由作者项目页的 Hardware 入口提供，含 BOM、支架和示教手柄相关资料。论文覆盖 ARX、HESSIAN，官方仓库的任务和连接说明主要面向 ARX L5 / Trossen_L5。形似的机器人也要确认 SDK、力矩模式、URDF 和关节协议。 [作者硬件指南](https://docs.google.com/document/d/1GAxYQq6ppRNMVVDRZRWVP7z5HXIXlONxjdPNFYmqPC0/edit?usp=sharing) · [ARX 连接说明](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/docs/arm_bringup.md)
- **数据与权重**方面，核对的项目页、官方仓库和 GitHub Releases 没有找到可直接下载的完整论文训练轨迹及匹配的 checkpoint 发布入口。网页视频可参考机位与效果。复跑训练应准备自己的原生录制，或者取得作者发布的完整实验数据与 checkpoint，并记录来源和许可。 [作者项目页](https://johnyao93.github.io/flash-aloha/) · [官方仓库数据路径说明](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/README.md#setup) · [GitHub Releases](https://github.com/JohnYao93/flash-aloha/releases)

原生训练的关键文件有 `control.zarr`、每路相机的 `<camera>.zarr/main.mp4` 与 `*.timing.jsonl`、`manifest.json`、`alignment_report.json`。训练依据控制行引用的真实帧 ID 解码。迁移数据时复制完整的录制目录树，使原始流和 episode 索引仍可相互引用。迁移权重需保留 `all_configs.json`、`dataset_stats.pkl` 和匹配的权重文件。官方工程依赖 LeRobot 库的部分组件，原生数据读取入口采用自己的记录布局。 [官方录制布局](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/docs/episode_storage.md) · [官方训练配置](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/README.md#configuration-and-training)

### 5.2 设备与资源预检

- **安装。** 固定两台机械臂、工作台、两路腕部和一路顶视相机。预留线缆、供电、USB 带宽和夹爪完整行程。按实际夹爪选择示教柄和绑带，设备兼容性和安装约束按作者硬件指南与实际规格确认。 [作者硬件指南与 BOM](https://docs.google.com/document/d/1GAxYQq6ppRNMVVDRZRWVP7z5HXIXlONxjdPNFYmqPC0/edit?usp=sharing)
- **采集。** 准备匹配的机器人 SDK、总线设备权限和相机权限。测满载的帧率、时间戳和连续录制的漏帧。按 3 路、640×360、3 字节/像素和 50 Hz 估算，解码后的 RGB 流量约 **104 MB/s**。实际 MP4 占用由所用编码器和样片测得，给录像、派生数据与日志分别预留空间。 [论文 §III](https://arxiv.org/html/2611.21919v1#S3) · [官方录制布局](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/docs/episode_storage.md)
- **训练。** 官方双臂 ACT 示例的批量大小为 128、步数为 100,000。用自己的相机数量、分辨率和目标批量做短训，记录显存峰值与每步耗时后再排资源。示例 `train_ratio: 1.0` 会用全部 episode 训练，做消融时先固定留出划分。要使用遮罩，在训练 YAML 已有的 `data` 映射下填写 `masking_strategy: end_effector`，并用实机标定后的策略 YAML 做预览。 [双臂 ACT 示例](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/src/config/training/bimanual_act.yaml) · [官方数据与遮罩配置](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/docs/image_preprocessing.md#masking)

### 5.3 先验证官方软件

以下命令在一个新的工作目录中准备官方软件并执行离线检查。需要可访问源码和 Python 依赖源、已经可用的 `uv`，以及输出目录的写权限。锁定的是这里核对的公开快照。当前文档复核静态检查了官方入口，实际运行测试的是 LiteArm 仓库。 [官方 Setup](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/README.md#setup) · [官方配置检查用法](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/README.md#configuration-and-training)

```bash
UPSTREAM=/absolute/path/to/flash-aloha-upstream
git clone https://github.com/JohnYao93/flash-aloha.git "$UPSTREAM"
cd "$UPSTREAM"
git switch --detach aec35bb7d29bf16fe360fd5abe71f976356b5a24
uv sync --locked --extra dev
source .venv/bin/activate
source scripts/setup/paths.sh
python -m pytest
python scripts/config/check_training_config.py --training-config bimanual_act
python scripts/config/check_inference_config.py bimanual_act --schema-only
```

有录制后可用官方的 `scripts/visualize.py episode --data-dir ... --training-config ...` 先看投影。带真实配置进入采集、重力/摩擦补偿整定、回放或推理前，按官方设备步骤核对 SDK、总线、重力模型、供电、限位和急停。初次闭环在低速、受限工作区与任务负载下单独验收跟踪、超时和断连行为。ARM 或 x86 主机的原生 SDK 依赖不同，`paths.sh` 中的 `ARX_CONDA_PREFIX` 和 `OROCOS_KDL_PYTHON` 可指向各自环境。 [官方设备接入](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/docs/arm_bringup.md) · [官方遮罩预览](https://github.com/JohnYao93/flash-aloha/blob/aec35bb7d29bf16fe360fd5abe71f976356b5a24/docs/image_preprocessing.md#masking)

## 6. 没有真机数据时复现遮罩

### 6.1 用现成的配对证据验证

本地路径采用 MuJoCo 和 LiteArm 的七关节 MJCF，把上游固定方向的投影矩形移植到 LiteArm 基座坐标。Isaac Sim 用相同状态渲染有人和无人画面，便于看人体遮罩与任务区域的交叠。这个步骤可以从存档的仿真图直接重算，使用已有 Ubuntu 22.04、Python 3.10、MuJoCo 运行环境，一份匹配的 `litearm7_gripper.xml`、本仓库的仿真内外参，以及存档 RGB、语义图和姿态清单。数据源为仿真配对渲染。 [单臂复现报告](FLASH_ALOHA_REPRO_REPORT.md) · [标定校验](../../../../occlusion-masking/configs/flash_aloha_litearm/calibration_report.json)

```bash
cd /home/yd/wl/VLA/occlusion-masking
SIM_PY=/home/yd/miniconda3/envs/vla_test/bin/python
RUN=$(mktemp -d /tmp/flash_aloha_repro.XXXXXXXX)
RENDER=isaac/outputs/flash_aloha_repro_20261119/raw
MASK_CONFIG=configs/flash_aloha_litearm/masking.tuned.yaml
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$RUN/matplotlib"

"$SIM_PY" isaac/verify_flash_aloha_parity.py \
  --render "$RENDER" --config "$MASK_CONFIG" --frames 3 --out "$RUN/parity.json"
"$SIM_PY" isaac/analyze_flash_aloha.py \
  --render "$RENDER" --config "$MASK_CONFIG" --out "$RUN/analysis"
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$SIM_PY" -m pytest -q -p no:cacheprovider \
  tests/test_flash_aloha.py tests/test_flash_aloha_eval.py
printf '%s\n' "$RUN"
```

2026-11-23 复核通过 **17 项**遮罩测试。三帧一致性检查 `all_passed=true`，半分辨率遮罩上采样后的最小 IoU 为 **0.99435**，篡改契约摘要被拒绝。分析从存档重算 **14 个场景、224 个状态**。留出的后站位在仿真标定版下平均覆盖 **96%** 的顶视人体像素，侧站和俯身场景的覆盖是 **0%**。复现时先验证固定站位，跨站位时保留覆盖数据与失败画面。 [历史一致性 JSON](../../../../occlusion-masking/isaac/outputs/flash_aloha_repro_20261119/evidence/parity.json) · [分站位统计](FLASH_ALOHA_REPRO_REPORT.md#31-站位外推) · [逐帧指标](../../../../occlusion-masking/isaac/outputs/flash_aloha_repro_20261119/analysis/frame_metrics.csv)

![现有 LiteArm 有人／无人配对状态使用同一投影规则](../../../../occlusion-masking/outputs/lerobot_workflow_20261120/flash_projection_pair.png)

### 6.2 哪些条件需要 Isaac Sim

如果要重新生成图像、改变相机、站位或灯光，另外准备可用 RTX 渲染器、项目使用的 Isaac Sim 6.1 启动器、`litearm-vla-sim` 的 USD/MJCF 和对应的 `rollout.npz`。渲染脚本把 `configs/flash_aloha_repro.json` 中的轨迹键解析到模拟项目的 `data/policy_eval`。用 `--cases cal_rear --smoke` 先核对模型、相机和落盘，再改用新输出目录生成全量批次。 [渲染脚本](../../../../occlusion-masking/isaac/render_occlusion_matrix.py) · [场景配置](../../../../occlusion-masking/configs/flash_aloha_repro.json) · [全量渲染条件与证据](FLASH_ALOHA_REPRO_REPORT.md#7-复现)

重算标定时，`isaac/calibrate_flash_aloha.py` 从渲染元数据写矩阵与 `calibration_report.json`，策略 YAML 单独准备。把模板复制到新标定目录并更新 MJCF 路径和相机字段，再用 `scripts/tune_flash_aloha.py` 对带仿真人体及任务标签的标定集搜索多边形。可用场景留出做复核。脚本所需的语义真值来自仿真，真机先在代表姿态和实拍画面上审核投影。 [标定脚本](../../../../occlusion-masking/isaac/calibrate_flash_aloha.py) · [仿真调参](../../../../occlusion-masking/scripts/tune_flash_aloha.py) · [配置模板](../../../../occlusion-masking/configs/flash_aloha_litearm/masking.yaml)

## 7. LiteArm 和 LeRobot 的接入条件

**先从真实有遮挡的片段做固定区域基线，人体随腕运动且固定区域不够时再上 FK。** 拖拽者可先站在机械臂后方，固定机位朝工作区。未来试采覆盖接近、夹爪闭合、接触、搬运、放开，以及侧站或俯身等可能遇到的姿态。若手挡住所有视角的接触信息，优先处理机位、使用有同步依据的副视角或补采。 [实拍质检流程](../../../../occlusion-masking/REAL_RECORDING_WORKFLOW.md) · [多场景机位对照](../../../../occlusion-masking/MULTISCENE_OCCLUSION_REPORT.md)

| 条件 | 在本仓库中怎么做 |
| --- | --- |
| 只有单腕 RGB | 可以用以该相机完整 feature key 写入的 `region`，经预览找到远离任务的固定遮挡区。单臂 `end_effector` 的默认腕视规则会跳过 |
| 固定外部相机可见手臂 | 先相机标定、配对关节，再用顶视或斜视角色的 `project`。优先保留夹爪、物体和放置边界 |
| 使用 LiteArm 的 FK | 对齐 `joint1.pos`–`joint7.pos` 和实际正方向，显式传 `--joint-unit rad\|deg`。投影只取七个臂关节，保留源状态和动作内的 `gripper.pos`。当前 `project` 配置加载器读取顶视与腕视的两套标定字段 |
| 可导出的 LeRobot 数据 | 本地 Dataset v3.0、RGB MP4、整数 FPS、标称帧时间网格、完整 episode 与相机字段。环境用 `lerobot==0.4.4`，默认通过 TorchCodec 解码。实际曝光与关节时差从记录端核实 |
| 训练和推理一致 | 用 `flash --preview-episode` 多段复查，然后写入新的派生集。归档 `meta/occlusion_workflow.json`、YAML、实拍标定和模型。实时客户端用同一个 `FlashTransform` 校验后遮一次 |

完整的配置示例、数据导出命令和部署接口见 [LeRobot 使用文档的 Flash ALOHA 部分](../../../../occlusion-masking/LEROBOT_WORKFLOW.md#4-flash-aloha-路径)。以下入口用于确认未来录制文件的结构，路径用实际试采集替换。

```bash
cd /home/yd/wl/VLA/occlusion-masking
V3_PY=/home/yd/miniconda3/envs/litearm-lerobot/bin/python
"$V3_PY" scripts/prepare_lerobot.py flash --help
"$V3_PY" scripts/prepare_lerobot.py inspect --root /absolute/path/to/your_occluded_v3
```

LeRobot 原生回读已在独立生成数据上核验状态、动作、帧号、时间戳与共享 MP4 的 episode 偏移。现有记录还用八张仿真图核验预览和部署函数在编码前的 RGB 完全一致。原始相机视频与导出 H.264 之间存在编码误差，坚持用同一份解码输入比较算法一致性。 [LeRobot v3 接口证据](../../../../occlusion-masking/EXPERIMENTS.md#lerobot-v3-接口验证)

## 8. 怎样证明遮罩值得保留

验收可按图像几何、数据、策略三个层面推进。同一 episode 的原图和不同派生版始终归入同一个 train/test 切分，按站位、采集日或操作者留出样本。原图和对称遮罩作为主要对照，固定 ROI 与 FK 各做一组。比较遮罩时固定模型、训练数据选择、相机输入、动作率与推理执行策略。若另要评价平滑，在同一 checkpoint 上切换平滑，并保持视觉处理、动作率及其他执行参数一致。

| 检查 | 保存什么 |
| --- | --- |
| 关键区可见与人体覆盖 | 有人画面、无人参考、二值遮罩、阶段标注。记每相机的人体覆盖率、遮罩面积、夹爪、目标和落位区剩余像素。区域原本出画或像素太少时单记，结合图像人工复核 |
| 相机和关节对时 | 逐帧记录曝光／采集时间、关节时间与所用帧 ID。若边缘移动约 200 px/s，10 ms 偏差约对应 2 px 错位，这是时差预算的估算示例 |
| 训练/部署一致 | 保存相机形状、键和顺序、标定模型摘要、joint 顺序/单位、向量和 RGB 像素比对。使用相同解码输入并关闭随机增强做对照 |
| 数据和执行 | 逐行回读 episode、时间戳、当前关节、动作和夹爪语义。部署记录各阶段成功、完整成功、任务耗时和失败样片，平滑对照再记录边界跳变量、速度/加速度、推理时延和夹爪事件 |
| 场景外推 | 用留出的侧站、俯身、背光或反光条件单独汇总。出现高人体覆盖、低任务可见率时，以关键阶段是否保有观察通道为验收依据 |

本仓库复核覆盖了单臂几何、对称遮罩和 LeRobot 导出。后续在真实有遮挡的 LiteArm 数据上补做相机与关节对时、真实设备标定、同条件训练和无人闭环，才能确认对目标任务的收益。 [已有测试和原始证据](../../../../occlusion-masking/EXPERIMENTS.md)
