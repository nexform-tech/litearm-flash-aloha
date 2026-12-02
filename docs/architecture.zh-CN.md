[English](architecture.md) | 简体中文

本文帮助开发者接入 LiteArm Flash ALOHA 的任一环节，或追踪一次完整的仿真或真机运行。
你可以查到观测、数据集、遮罩、checkpoint 和动作块在模块之间的传递方式。

## 工作流模块

各 Python 包直接放在 `src/` 下。在仓库根目录运行脚本。
根据当前环节选择主机侧扩展依赖或 Isaac Sim SDK 运行环境。[环境配置](setup.zh-CN.md)

| 模块 | 输入与输出 | 实现与入口 |
| --- | --- | --- |
| `simulation` | 接收机器人模型、场景配置、复位位姿或动作。返回仿真状态，并按需渲染相机。 | `simulation.mujoco` 构建和复位场景，提供 `Replay` 渲染已记录的位姿。Isaac 采集和评测共用 `simulation/isaac/pick_place_scene.py`。[仿真指南](simulation.zh-CN.md) |
| `simulation.control` | 接收物体起点、抓放路径点和夹爪反馈，生成按时间采样的关节绝对目标和夹爪开度。 | `simulation.control.pick_place` 规划并执行 MuJoCo 脚本，`simulation.control.trajectory` 采样轨迹，`simulation.control.isaac` 定义抓取和释放的门控条件。 |
| `simulation.collection` | 接收仿真轨迹、同步图像和空间划分，写入原生 Dataset v3.0 和运行元数据。 | 使用 `scripts/collect_flash_aloha_sim.py` 或 `isaac/collect_flash_aloha.py`。用 `scripts/prepare_lerobot.py` 检查、预览或遮罩现有数据集，用 `scripts/verify_flash_aloha_data.py` 导出 Isaac 录制结果或校验采集数据。 |
| `masking` | 接收按相机命名的图像和同一时步测得的状态，返回指定像素置黑后的 RGB。 | `masking.FlashTransform` 绑定图像键和状态字段。`masking.FlashAlohaMasker` 应用固定区域遮罩，或将 FK 几何投影到相机。[遮罩指南](masking.zh-CN.md) |
| `training` | 接收本地 LeRobot 数据集和训练配方，写出最终配置、训练日志、指标和包含处理器的 checkpoint。 | 使用 `scripts/train_lerobot_policy.py` 运行 ACT 配方，使用 `scripts/train_smolvla_action_expert.py` 在本地训练 SmolVLA 动作专家。[ACT 工作流](act-workflow.zh-CN.md) [SmolVLA 配方](mask-ablation.zh-CN.md) |
| `simulation.inference` | 接收 checkpoint 及实时或已记录的观测，输出动作块，并在仿真闭环中记录运行结果。 | 使用 `scripts/deploy_bus_table.py` 启动带看板的 Bus Table 部署，使用 `scripts/eval_policy_bus_table.py` 做批量评测。使用 `scripts/eval_act_mujoco.py` 评测 ACT 基线，使用 `scripts/eval_policy_mujoco.py` 评测小红块 LeRobot 工作流，或用 `scripts/eval_policy_isaac.py` 启动 Isaac 和本地 TCP 服务。 |

主机与 Isaac 脚本入口直接导入工作流包。
真机的三个子目录分别负责只读示教录制、设备反馈与受控下发、本地策略试跑与闭环。
`shared` 提供 LeRobot 数据读写、checkpoint 加载和日志格式。
真机按标定开度角记录夹爪，并核验设备和策略配置。 [真机指南](real-robot.zh-CN.md)

```mermaid
flowchart LR
    Control[脚本控制] --> Simulation[仿真]
    Simulation --> Collection[回合采集]
    Collection --> Raw[原始 LeRobot v3]
    Raw --> Training[策略训练]
    Raw --> Export[可选遮罩导出]
    Export --> Training
    Training --> Checkpoint[Checkpoint 与处理器]
    Checkpoint --> Inference[策略推理]
    Simulation --> Live[实时 RGB 与状态]
    Live --> Inference
    Inference -->|动作块| Simulation
```

每个仿真器为采集和评测提供共用的场景及相机代码。数据导出和推理使用同一份
`FlashTransform` 实现。闭环评测在请求下一个动作块前读取新的图像和状态。

## 数据集字段与时序

从 `lerobot_v3/meta/info.json` 读取特征的名称和维度。从运行目录的 `collection.json`
查相机预设、单位、夹爪开度量程和验收通过的起始位置。下表对应模块拆分验收使用的
LiteArm 仿真配置。

| 字段 | 布局与单位 | 含义 |
| --- | --- | --- |
| `observation.images.front`、`observation.images.wrist` | 每路保存 RGB 视频。验收运行录制 `640 × 480` 像素。遮罩输入为 `H × W × 3` 的 `uint8` 数组。 | 前视和腕部图像与同一行的实测状态对应。LeRobot 解码为 `3 × H × W` 张量，`shared.lerobot.to_rgb` 将其转换为遮罩输入。 |
| `observation.state` | `float32[8]`，依次为 `joint1.pos` 至 `joint7.pos` 和 `gripper.pos`，单位均为弧度。 | 执行该行的动作前测得的关节位置与夹爪开度。 |
| `action` | `float32[8]`，字段顺序相同。前七维为弧度制关节绝对目标，第八维为弧度制目标开度。 | 读取观测后执行的指令。 |
| `timestamp`、`frame_index` | 时间戳以秒为单位。帧索引从每个回合的零开始计数。30 Hz 时 `timestamp = frame_index / 30`。 | 对齐同一回合内的状态、指令与相机图像。 |
| `index`、`episode_index`、`task` | 全局行索引、回合编号和任务文本。 | 定位数据行，为语言条件策略提供任务指令。 |

将 `gripper.pos` 除以 `gripper.sim_full_open_rad`，得到仿真所用的开度比例。
记录中的 MuJoCo 量程为 `1.14 rad`，因此 `0.57 rad` 表示半开，闭合为 `0 rad`。
Isaac 计划通过 `gripper_span_rad` 保存量程，并将开度比例转换为两个夹爪滑动关节的
位置目标。

在记录的 30 Hz 配置下，相邻数据行间隔 `1/30 s`。MuJoCo 以 1,200 Hz 执行每个动作的
40 个物理步，Isaac Sim 以 120 Hz 执行四个物理步。分析其他运行时，使用清单中的 FPS。
采集器按工作空间网格分配训练和留出回合。校验器检查两个分组的网格互斥，并核对数据行、
轨迹与视频时间戳。[仿真指南](simulation.zh-CN.md)

### Bus Table 数据契约

Bus Table 沿用上述两路相机名和通道顺序。`collection.json` 的 `state_units` 记录前七维为
弧度制关节位置，第八维为米制夹爪滑动位移。`action_units` 记录对应的绝对位置目标。
部署入口按训练集清单核对任务和单位，按 checkpoint 核对特征形状和相机尺寸，再将渲染
得到的 RGB 观测交给 checkpoint 自带的处理器。

部署时从 `meta/bus_table_episodes.jsonl` 或原始归档的 `initial_positions.csv` 读取摆位
和种子。确认某个场景是否参与训练时，查看 checkpoint 的 `train_config.json` 中的数据集
根目录和回合列表。跨数据集版本对照时，再核对实际摆位。[数据集管理](bus-table-dataset-management.zh-CN.md)

Bus Table 视频按配置 FPS 编码，每个完成的控制步对应一帧。`control_period_s` 记录每个
动作的物理步进时间。例如在 30 FPS、物理步长 1 ms 时，每个动作执行 33 个物理步。
实际指令间隔使用主机单调时钟上的 `command_consumed` 时间戳计算。

## 遮罩契约

`FlashTransform` 接收 YAML 路径、策略名、以 `(width, height)` 表示的相机尺寸、按顺序
排列的状态字段，以及投影所用的关节单位。`region` 使用归一化图像坐标，`project` 使用
连杆正运动学和相机内外参，将以米为单位的三维点投影成像素。投影按字段名选取
`joint1.pos` 至 `joint7.pos`，配置为度时转成弧度。数据集保留 `gripper.pos`。

使用遮罩图像训练的 checkpoint 时，在策略缩放和归一化前对实时 RGB 与同步状态应用
同一变换。将导出审计中的 `flash_contract` 与 `transform.contract()` 比对。
契约在 `masker` 中记录策略和标定文件摘要，还记录相机尺寸、关节单位、状态字段及 FK
关节顺序。契约不一致时，先核对配置、相机几何或状态映射，再复用 checkpoint。
在视频编码前对照离线和在线的像素结果。[遮罩指南](masking.zh-CN.md)

## 策略执行

训练写出 `train/checkpoints/<step>/pretrained_model/`。一同保留模型、`config.json`、
两个处理器的配置及其已保存的状态。选择部分回合训练时，ACT 入口生成派生数据集并
重新计算归一化统计量。ACT 闭环使用 `configs/act_mujoco_rollout.json` 中的
`execute_steps`，也可以用 `--execute-steps` 覆盖。通用评测可以设置 `--n-action-steps`。
从 checkpoint 配置读取预测长度，执行窗口应在动作块长度以内。参考 ACT checkpoint
每次预测 32 个动作，闭环配置执行其中 16 个。以 30 Hz 执行且未提前停止时，下一次查询前
仿真推进约 0.53 s。`result.json` 的 `simulated_seconds` 和 `wall_seconds` 分别记录
仿真时间与实际耗时。[ACT 工作流](act-workflow.zh-CN.md)

Bus Table 的控制循环和事件记录器运行在主机进程内。异步模式用一个后台工作线程准备
下一个动作块。看板在单独的 HTTP 线程中通过回环地址读取已记录事件。部署入口在回合
结束后保留服务供回放。[部署与回放](deployment-trace-viewer.zh-CN.md)

MuJoCo 评测在主机 Python 进程中执行。评测 Isaac Sim 时，主机启动器在环回地址启动策略
服务，Isaac SDK 进程负责物理步进和相机采集。客户端发送 `front` 和 `wrist` 的 RGB、
八维状态及任务文本。服务端应用所选遮罩和策略处理器，返回 `float32[N, 8]` 动作块。
出现端口占用或启动失败时，查看 `policy_server.log` 和 `isaac_eval.log`。
[Isaac 和 MuJoCo 评测命令](mask-ablation.zh-CN.md)

## 运行产物

配置和标定文件放在 `configs/`。每次运行写到 `data/` 下的新目录或仓库外的新目录。
保留源数据，便于与派生数据或重采结果对照。

| 产物 | 用途 |
| --- | --- |
| `collection.json`、`attempts.jsonl` | 查场景参数、验收通过的回合，以及记录了原因或测量值的失败尝试。 |
| `traces/episode_*.npz`、`lerobot_v3/` | 将仿真轨迹与原生数据行和编码视频对照。Isaac 原始录制在每个录制目录中写入 `trajectory.npz`。 |
| `dataset_validation.json` | 查看帧数、空间留出、视频 PTS 误差与回读检查结果。 |
| `meta/occlusion_workflow.json` | 查派生数据集的来源、遮罩配置和编码前的 RGB 审计。 |
| `training_data.json`、`train_config.json`、`train.log`、`artifacts.json` | 追踪训练子集、最终配方和 checkpoint。 |
| `result.json`、闭环 `.npz` 和 `.mp4` | 核对仿真实际执行的动作、停止原因和物理成功标志，对照预览视频。 |
| Bus Table `summary.json`、回合 `timeline/`、`encoder.log` | 定位所选回合、查阅推理与控制事件的顺序、排查编码错误。 |

模块拆分的两个试采回合及轻量复跑步骤见[验证指南](validation.zh-CN.md)。
