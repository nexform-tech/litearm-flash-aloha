# LiteArm 小红积木机位优化与仿真采集

2026-11-23 至 2026-11-24 · Ubuntu 22.04.5 · RTX 4060 · Isaac Sim 6.1 · MuJoCo 3.15 · LeRobot 0.4.4

> 归档说明：2026-11-23 批次的 LeRobot 数据集文件已清理，仅保留 `evidence/`、`dataset_validation.json`、`attempts.jsonl` 和 `traces/`。文中指向数据根目录的链接为历史记录。同一批起点的平滑重采见 `data/datasets/bulk_smoothed_20261125/`。

## 结果摘要

- 两套数据共 **264 个通过验收的回合、78,552 条观测与动作记录**。Isaac Sim 负责其中 24 回合的 PhysX 仿真和 RTX 双相机录制，MuJoCo 模型在录制前求解 IK。另有独立的 240 回合 MuJoCo 数据，覆盖更多积木起始位置。
- 近顶视相机降低 **410 mm**，垂直视场从 45° 改为 37°。Isaac 配对试验中，工作区占画面从 **23.88% 到 80.67%**，人体代理从 **4.70% 到 0.95%**，红积木可见从 **0/18 到 18/18**。近顶视保留了夹爪和接触区。
- 新机位上用同一标定复跑 Flash ALOHA 投影。MuJoCo 54 个状态中，移植的 `end_effector` 矩形只保留了原图 **5.94%** 的红积木像素，后站位调过的 `end_effector_tuned` 保留 **100%**。原始视频保留在正式数据集，遮罩结果有单独的预览。

## 数据和证据

本报告的相对链接都指向这次的运行目录。移动数据时保留每个 `lerobot_v3` 下的 `data/`、`meta/`、`videos/`。

| 数据 | 回合 | 训练 / 位置留出 | 样本行 | 每路视频帧 | 入口 |
| --- | ---: | ---: | ---: | ---: | --- |
| Isaac Sim 6.1 / PhysX + RTX | 24 | 18 / 6 | 5,112 | 5,112 | LeRobot v3 根目录（数据集已清理） · [全量校验](../../../data/archive/bulk_original_20261123/isaac_v3/dataset_validation.json) |
| MuJoCo 3.15 / EGL | 240 | 192 / 48 | 73,440 | 73,440 | LeRobot v3 根目录（数据集已清理） · [全量校验](../../../data/archive/bulk_original_20261123/mujoco_bulk/dataset_validation.json) |

![Isaac Sim 中同一位姿的宽顶视、近顶视和腕部图像](../../../data/archive/bulk_original_20261123/evidence/isaac_camera_comparison.png)

双相机片段从写入后的 LeRobot 视频读出。并排画面的左侧为近顶视，右侧为腕部。 [Isaac 首个位置留出回合](../../../data/archive/bulk_original_20261123/evidence/isaac_heldout_episode_018.mp4) · [MuJoCo 首个位置留出回合](../../../data/archive/bulk_original_20261123/evidence/mujoco_heldout_episode_192.mp4)

## 1. 相机和场景

方块边长从 40 mm 改为 **24 mm**，体积约为原来的 **21.6%**。工作台平面世界坐标为 `z=0.140 m`，方块中心重置在 `z=0.152 m`，绿色放置盘中心为 `(0.300, 0.150) m`。数据的外部相机字段名保留 `front`，画面是近顶视。腕部相机固定在夹爪基座。

| 顶视 | 世界坐标位置 m | 注视点 m | 垂直视场 |
| --- | --- | --- | ---: |
| 原宽顶视 | `(0.310, 0.000, 1.100)` | `(0.310, -0.040, 0.160)` | 45° |
| `table_steep` | `(0.515, 0.035, 0.690)` | `(0.360, 0.038, 0.145)` | 37° |

近顶视距离台面约 550 mm，光轴与竖直方向夹角约 16°。将观察轴向工作区倾斜可以把底座和后方人体压到边缘，同时保留夹爪下方的红色目标。参考项目的相机做法是将进入策略的固定视角与演示机位分开。这里固定两路数据相机，额外的宽顶视用于试采对照。参考项目的 LiteArm 展示采用 MuJoCo，本次 Isaac 路径调用本机 USD 和 PhysX。 [DreamLabs 参考报告](../../../../../dreamlabs-sim-test/litearm-multiscene-showcase-2026-11-19/REPORT.md:101) · [Isaac 相机文档](https://docs.isaacsim.omniverse.nvidia.com/latest/sensors/isaacsim_sensors_camera.html)

对照渲染为 640×480，固定机器人和方块姿态后切换人体代理显隐。工作区统计包括桌面、放置盘和红积木。可见统计采用每帧 **≥20 个可见积木像素**。连杆和夹爪分别标注，因此可以看出近机位减少了哪些机械臂区域。

| 引擎 / 视角 | 工作区 | 人体代理 | 连杆，不含夹爪 | 夹爪 | 红积木可见 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Isaac 宽顶视 | 23.88% | 4.70% | 5.69% | 0.44% | 0 / 18 |
| Isaac 近顶视 | **80.67%** | **0.95%** | **4.24%** | 3.95% | **18 / 18** |
| Isaac 腕部 | 58.29% | 17.60% | 0.40% | 18.17% | 18 / 18 |
| MuJoCo 宽顶视 | 22.24% | 8.27% | 5.13% | 0.47% | 15 / 54 |
| MuJoCo 近顶视 | **81.76%** | **0.00%** | **3.96%** | 4.10% | **54 / 54** |
| MuJoCo 腕部 | 63.05% | 0.77% | 2.95% | 20.70% | 50 / 54 |

Isaac 取了 3 个起点、每个 6 个阶段。近顶视人体占比最差帧为 1.17%，红积木最少仍有 756 像素。MuJoCo 取了 9 个起点、每个 6 个阶段，同时对照四个候选近顶视机位。其中 `table_tight` 的工作区占比最高，为 85.04%，积木可见为 53/54。选定的 `table_steep` 为 54/54。两套人体代理的几何和腕相机外参存在差别，比例仅用于各自的同引擎对照。 [Isaac 逐帧统计](../../../data/archive/bulk_original_20261123/evidence/isaac_camera_frames.csv) · [Isaac 相机参数](../../../../occlusion-masking/data/flash_aloha_small_red_cube_20261123.4Jf2jbAb/isaac_camera_pilot/cameras.json) · [MuJoCo 机位矩阵](../../../../occlusion-masking/data/flash_aloha_small_red_cube_20261123.4Jf2jbAb/mujoco_camera_projection/camera_summary.json)

夹爪更近后，包含夹爪的机器人总像素会上升。Isaac 顶视两类之和从 6.12% 到 8.19%。当前相机保留了操作任务所需的夹爪，压低长连杆和人体在画面中的占比。遮挡压力最大的仍是 Isaac 的腕部相机，配对试采最差阶段约 21.5% 是人体代理。

## 2. 采样与控制

两套数据的方块采样都使用世界坐标范围 `x∈[0.235,0.365] m`、`y∈[-0.090,0.047] m`，划分为 10×8 格。`(ix + 2*iy) % 5 == 0` 的整格用于位置留出，格内位置抖动，方块偏航角均匀采样于 `[-15°,15°]`。MuJoCo 每格取得 3 个通过验收的起点。Isaac 从训练格与留出格中选取 24 个不同网格，每格取得 1 个通过验收的起点。起点重试留在原格内。 [MuJoCo 起点清单](../../../data/archive/bulk_original_20261123/evidence/mujoco_start_positions.csv) · [Isaac 起点清单](../../../data/archive/bulk_original_20261123/evidence/isaac_start_positions.csv) · [Isaac 位置分布图](../../../data/archive/bulk_original_20261123/evidence/isaac_start_positions.png)

![240 个通过物理验收的起点，浅橙色网格标出测试留出范围](../../../data/archive/bulk_original_20261123/evidence/mujoco_start_positions.png)

1. 复位到同一臂姿和张开夹爪，根据积木起点求解悬停、下降、抓取、抬升、搬运和放置的 IK 路点。
2. 在路点间用最小冲击插值生成关节和夹爪目标，由模拟器的位置驱动器执行。MuJoCo 以 1,200 Hz 推进，Isaac 以 120 Hz 推进，两套数据输出为 30 Hz。
3. 在施加本帧 `action[t]` 前读取物理关节状态并取得对应的双路 RGB。MuJoCo 从保存的物理状态渲染，Isaac 使用零时间步的 RTX 采样，并测量渲染前后关节位移。人体代理随末端采用独立几何姿态，属于视觉生成。
4. 合格回合才纳入数据集。记录不合格状态、目标和结果，便于核验选样过程。采集使用脚本式专家，流程内没有遥操作接口和力数据特征。

| 物理验收 | MuJoCo | Isaac Sim |
| --- | --- | --- |
| 抓前移动 | <2 mm | <3 mm |
| 最大离桌抬升 | ≥25 mm | ≥25 mm |
| 末尾约 0.5 s 最大漂移 | <3 mm | <4 mm |
| 最终位置 | 方块接触盘面，中心与盘面高度差在容差内 | 稳定在盘内，中心距盘心 <45 mm、高度误差 <3.5 mm |
| 正式记录 | 原物理轨迹、采集事件与本地 LeRobot 数据 | 物体位姿、状态、动作，实际录制的尝试保存 FFV1 双视频，成功回合转为 LeRobot 数据 |

Isaac 不同起点需要调整下降高度。早期物理试跑在三处位置中有两处通过，一处仅抬高 4.59 mm。正式采集对同一格准备多个起点及 `0 / −3 / −1.5 / −4.5 mm` 的下探偏移候选，以实际抬升和稳定落盘判定。MuJoCo 正式采集通过 240/240 次尝试，最低抬升 65.51 mm，盘心偏差 P95 为 1.81 mm。 [Isaac 物理试跑原始日志](../../../data/archive/bulk_original_20261123/evidence/isaac_physics_smoke.log) · [MuJoCo 尝试记录](../../../data/archive/bulk_original_20261123/mujoco_bulk/attempts.jsonl)

Isaac 录制曾因并行启动诊断引发主存与交换分区压力而中断。已提交到尝试日志的 8 个成功回合得以恢复。续采用单个 Isaac 进程，先做无录制的 PhysX 预检，仅对通过的候选复位并录制双路 RGB，录制结束后按相同条件重新验收。未通过的预检仍保留物体轨迹与质量记录。 [首次录制日志](../../../../occlusion-masking/data/flash_aloha_small_red_cube_20261123.4Jf2jbAb/isaac_physx.log) · [续采日志](../../../../occlusion-masking/data/flash_aloha_small_red_cube_20261123.4Jf2jbAb/isaac_resume.log)

| Isaac 阶段 | 写完日志的候选尝试 | 正式通过 |
| --- | ---: | ---: |
| 中断前 | 21 | 8 |
| 单进程续采 | 89 | 10 |
| 抓取位姿抬高 4–12 mm，补齐剩余网格 | 13 | 6 |
| 合计 | 123 | 24 |

99 个未通过的候选排除在训练数据之外。24 个成功回合最低抬升 **42.63 mm**，最终盘心偏差 P95 为 **5.49 mm**，RTX 采帧前后的记录关节位置差为零。验收采用可观测的模拟运动与放置指标。 [抬高位姿尝试日志](../../../../occlusion-masking/data/flash_aloha_small_red_cube_20261123.4Jf2jbAb/isaac_elevated/attempts.jsonl) · [合并清单](../../../../occlusion-masking/data/flash_aloha_small_red_cube_20261123.4Jf2jbAb/isaac_accepted/recording.json)

下图使用同一 Isaac 网格的两次实际物理轨迹。失败尝试只提起约 4.6 mm，验收成功的尝试提起约 45.4 mm 并放在盘内。夹爪反馈显示，发出关闭目标到夹爪实际闭合之间存在滞后。该图同时反映了物理接触所得状态与脚本动作目标的差异。

![Isaac 同格成功和失败尝试的积木高度与夹爪开度](../../../data/archive/bulk_original_20261123/evidence/isaac_physics_attempts.png)

## 3. 新机位重跑 Flash 投影遮罩

从近顶视相机位姿和垂直 FOV 计算 `K` 与 `T_front_base`。从腕部相机和夹爪基座取 `T_ee_wrist`。两套相机轴均转换为 OpenCV 的右、下、前三轴。在 54 个 MuJoCo 物理姿态中，复用的 FK 模型对 `Link6` 的平移与渲染状态最大差 2.83×10⁻⁸ m。该误差衡量软件模型一致性。 [可直接使用的标定与策略](../../../../occlusion-masking/data/flash_aloha_small_red_cube_20261123.4Jf2jbAb/mujoco_camera_projection/masking.json) · [FK 核对](../../../../occlusion-masking/data/flash_aloha_small_red_cube_20261123.4Jf2jbAb/mujoco_camera_projection/projection_calibration.json)

同一姿态下，用 `observation.state` 的前 7 个弧度值算 FK，再将矩形投影到 `observation.images.front`。下表的红积木和工作区像素保留率以**同帧原图中仍可见的语义像素**为分母。54 个 MuJoCo 近顶视抽样状态里人体代理像素为零，所以本实验测的是遮罩的任务信息损失。 [逐帧数据](../../../../occlusion-masking/data/flash_aloha_small_red_cube_20261123.4Jf2jbAb/mujoco_camera_projection/projection_masks.csv)

| 近顶视策略 | 平均遮掉画面 | 原画面红积木像素保留 | 工作区像素保留 | 积木可见 ≥20 px |
| --- | ---: | ---: | ---: | ---: |
| 原图 | 0% | 100% | 100% | 54 / 54 |
| `end_effector` | 35.66% | 5.94% | 67.25% | 3 / 54 |
| `end_effector_tuned` | 3.44% | 100% | 97.21% | 54 / 54 |

![同帧比较原图、原版 FK 投影和调校投影](../../../data/archive/bulk_original_20261123/evidence/mujoco_flash_projection.png)

已有的 LeRobot 遮罩入口成功预览第 192 回合，共 306 张逐帧对照图。该投影标定对应 MuJoCo 的 `table_steep` 和腕部相机。Isaac Sim 腕部由 USD 资产定义，真实相机也有自己的内外参，需要分别做标定。 [第 192 回合遮罩审计](../../../../occlusion-masking/data/flash_aloha_small_red_cube_20261123.4Jf2jbAb/flash_projection_preview/preview.json)

## 4. LeRobot v3.0 合同和读法

| 字段 | 类型和物理含义 |
| --- | --- |
| `robot_type` | `litearm_grip_camera` |
| `observation.images.front` / `observation.images.wrist` | 30 FPS，640×480 RGB，H.264 视频，单帧元数据 `[480,640,3]` |
| `observation.state` | `float32[8]`，`joint1.pos` 到 `joint7.pos` 为位置弧度，第 8 项 `gripper.pos` 为正向张开弧度 |
| `action` | `float32[8]`，同字段顺序，绝对关节目标与夹爪张开角目标 |
| `episode_index` / `frame_index` / `index` | 回合号、回合内帧号、全局行号 |
| `timestamp` | 回合内时刻，`frame_index / 30` s |
| `task` | `Pick up the small red cube and place it on the green plate.` |

夹爪关闭为 `0 rad`，仿真最大张开为 `1.14 rad`。该范围由仿真夹爪的全行程归一化而来。接到具体 LiteGrip 前需要按其位移–电机角换算核对开度。参考实现以 `position_mm / rad_to_mm` 转为正向开度。 [真机字段合同](../../../../lerobot_robot_litearm/src/lerobot_robot_litearm/_hardware/contract.py) · [真机夹爪换算](../../../../lerobot_robot_litearm/src/lerobot_robot_litearm/_hardware/gripper.py:346) · [LeRobot v3 格式](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3)

读盘检查逐值比较原始 NPZ 的状态、动作及 Parquet 的时间戳、帧号、行号，核对元数据里的 episode 边界，再解码两路全部视频帧，检查尺寸、帧率、帧数和视频 PTS。原生 `LeRobotDataset` 随机访问首、中、尾索引作第二种回读。 [验证入口](../../../../occlusion-masking/scripts/verify_flash_aloha_data.py) · [仓库测试日志](../../../../occlusion-masking/data/flash_aloha_small_red_cube_20261123.4Jf2jbAb/pytest.log)

两套数据逐帧解码共 **157,104 帧图像**，两路相机的 PTS 最大误差均为 **0 s**，状态、动作、时间戳和索引均通过比对。仓库原有测试 **59 项通过**，`test_policy.py` 记录了一条张量转标量警告。 [正式数据文件 SHA-256](../../../data/archive/bulk_original_20261123/evidence/lerobot_datasets.sha256)

另外从两个 Isaac 批次抽取 3 个回合，其中 2 个属于位置留出。将 639 帧的物理积木中心投影到近顶视图像，与原始 FFV1 视频里最大红色连通域的中心对比。三个回合都逐帧找到红色目标，中心误差中位数 1.54–3.50 px，P95 为 5.74–7.34 px。可见表面的中心会随遮挡与透视变化，该检查用于发现明显的图像和轨迹错配。 [逐帧投影核对](../../../data/archive/bulk_original_20261123/evidence/isaac_cube_alignment.csv) · [投影统计](../../../data/archive/bulk_original_20261123/evidence/isaac_cube_alignment_summary.json)

`meta/info.json` 的训练与测试范围按左闭右开记录。LeRobot 0.4.4 可用 `episodes=list(range(start, stop))` 读指定回合。整个数据集的 `meta/stats.json` 聚合了两个 split。严格做位置留出评估时，可以用 LeRobot 的 `split_dataset` 生成独立根目录，让训练侧仅用训练回合形成归一化统计。已用 MuJoCo 的第 0 和第 192 回合验证独立根目录可回读，每组状态与动作统计各含 306 行。 [独立分组回读日志](../../../../occlusion-masking/data/flash_aloha_small_red_cube_20261123.4Jf2jbAb/lerobot_split_smoke.log)

在 `litearm-lerobot` 环境运行下列代码，从已有 `lerobot_v3` 根目录写出训练与测试两套数据；`output_dir` 使用新目录。

```python
from pathlib import Path
from lerobot.datasets.dataset_tools import split_dataset
from lerobot.datasets.lerobot_dataset import LeRobotDataset

root = Path("/absolute/path/to/lerobot_v3")
dataset = LeRobotDataset("local/red_cube", root=root, video_backend="torchcodec")
splits = {}
for name, interval in dataset.meta.info["splits"].items():
    start, end = map(int, interval.split(":"))
    splits[name] = list(range(start, end))
split_dataset(dataset, splits, output_dir=root.parent / "train_test_datasets")
```

## 5. 本机复现命令

使用已安装的 `litearm-lerobot` 环境和本机 Isaac Sim 包。LeRobot 的 Python 3.10 负责 IK 计划、MuJoCo、v3 写盘与检查，Isaac 自带 Python 3.12 负责 PhysX 和摄像。`ffmpeg` 需要支持 `ffv1`，两个模拟器使用无窗口模式。所用 `litearm-vla-sim`、机械臂 MJCF、夹爪 MJCF、参考合同均为只读输入。 [环境和目录约定](../../../../occlusion-masking/CLAUDE.md) · [LeRobot 流式编码说明](https://huggingface.co/docs/lerobot/v0.4.4/en/streaming_video_encoding)

```bash
cd /home/yd/wl/VLA/occlusion-masking
PY=/home/yd/miniconda3/envs/litearm-lerobot/bin/python
ISAAC=/home/yd/isaacsim/python.sh
RUN=$(mktemp -d "$PWD/data/flash_aloha_repeat.XXXXXXXX")
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
ffmpeg -hide_banner -encoders | rg ffv1

"$PY" scripts/collect_flash_aloha_sim.py probe --out "$RUN/mujoco_camera_projection"
"$PY" scripts/collect_flash_aloha_sim.py plan --train 18 --test 6 --seed 38201 --out "$RUN/isaac_plans"
"$ISAAC" --no-ros-env isaac/collect_flash_aloha.py --probe --limit 3 \
  --plans "$RUN/isaac_plans" --out "$RUN/isaac_camera_pilot"
"$ISAAC" --no-ros-env isaac/collect_flash_aloha.py \
  --plans "$RUN/isaac_plans" --out "$RUN/isaac_physx"
"$PY" scripts/verify_flash_aloha_data.py isaac-export \
  --raw "$RUN/isaac_physx" --out "$RUN/isaac_v3"
"$PY" scripts/verify_flash_aloha_data.py verify --run "$RUN/isaac_v3"

"$PY" scripts/collect_flash_aloha_sim.py collect --train 192 --test 48 --seed 1123 \
  --out "$RUN/mujoco_bulk"
"$PY" scripts/verify_flash_aloha_data.py verify --run "$RUN/mujoco_bulk"
"$PY" scripts/prepare_lerobot.py inspect --root "$RUN/mujoco_bulk/lerobot_v3"
```

检查 `recording.json` 的 `requested` 和 `episodes` 来确认收录回合数。需补采时保持相同 seed、网格和编号，使用 `plan --isaac-grasp-height-offset-mm 6 10 4 12` 生成抬高的抓取候选，只将缺失回合写入补采计划的 `episodes` 并带上其 NPZ 文件。将已录目录交给 `isaac-recover` 生成完整导出清单。这个命令也能从中断目录已写完的尝试日志恢复回合。

```bash
"$PY" scripts/verify_flash_aloha_data.py isaac-recover --plans "$RUN/isaac_plans" \
  --capture "$RUN/isaac_physx" --capture "$RUN/isaac_retry" --out "$RUN/isaac_accepted"
"$PY" scripts/verify_flash_aloha_data.py isaac-export \
  --raw "$RUN/isaac_accepted" --out "$RUN/isaac_v3_combined"
"$PY" scripts/verify_flash_aloha_data.py verify --run "$RUN/isaac_v3_combined"
```

以下命令预览 MuJoCo 的首个位置留出回合。相机或分辨率变动后重新生成投影标定。需要训练与部署视图对称时，在训练和部署端加载相同的机位标定及遮罩策略。

```bash
"$PY" scripts/prepare_lerobot.py flash --root "$RUN/mujoco_bulk/lerobot_v3" \
  --config "$RUN/mujoco_camera_projection/masking.json" --strategy end_effector_tuned \
  --joint-unit rad --preview-episode 192 --output "$RUN/flash_projection_preview"
```

## 6. 验收边界

本轮证据覆盖单臂脚本抓放、机位、人形几何遮挡和相机/状态/动作数据合同。位置泛化指同一套场景内的物体起点空间留出。固定了桌面、目标颜色、放置盘位置及正式相机，未测材质、照明、人物站位变化等因素的外推。旧录像、现实拖拽、力控和 VLA 训练未参与本轮采集。实机抓取成功率及遮挡处理对真实训推差异的影响仍需实测。
