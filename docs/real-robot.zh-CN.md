[English](real-robot.md) | 简体中文

本指南用于在一台 LiteArm、一个 LiteGrip 和 `front`、`wrist` 两路 USB 相机上录制示教，
并评测 ACT 或 SmolVLA。开始实机运动前，先验证本地配置和录制观测。

## 1. 准备环境

在 Ubuntu 22.04 的仓库根目录激活项目 Python 3.10 环境，通过项目扩展安装 LeRobot
`0.4.4` 和 `litearm-python` `2.1.0`。从有权访问的工作区安装 `litearm-lerobot`。
`teleop` 扩展提供本机回环录制传输，适配器依赖元数据固定 LiteGrip SDK 版本。源码接入
使用适配器提交 `faa1a80`，其中包含受控停机实现。

```bash
source .venv/bin/activate
python -m pip install -e '.[hardware,lerobot]'
python -m pip install -e "${LITEARM_LEROBOT_ROOT:?set the adapter checkout path}[teleop]"
python -c 'from importlib.metadata import version; print(version("litearm-python"), version("lerobot"))'
```

从 `configs/real_robot.example.json` 创建本地配置。填写稳定的 USB CDC 和 V4L 设备路径、
已经配置的 SocketCAN 接口与电机收发 ID，以及对应当前电机和安装方向的 LiteGrip 标定文件。
标定路径可相对配置文件或使用绝对路径。运行账号需要串口、相机与指定 CAN 接口的访问权限。
录制时还需要本机已经运行的示教服务。

```bash
cp -n configs/real_robot.example.json configs/real_robot.local.json
PROFILE=configs/real_robot.local.json
python -m real_robot.control check --config "$PROFILE"
```

示例配置能通过 JSON 校验，`motion_limits_configured` 为 `false`。任务指令与训练数据保持
一致。用 `640 × 480`、30 FPS 核对相机身份和方向。`timing` 字段以秒限制样本时效和时间差，
根据工位实测来验收这些设置。

## 2. 检查设备及运动条件

检查设备前关闭占用该机械臂、CAN 电机和相机的其他客户端。探测要求机械臂和夹爪反馈新鲜
且电机处于失能，并检查固件关节限位及双摄。SDK 通过 USB CDC 和 CAN 状态查询读取当前反馈。

```bash
python -m real_robot.control probe --config "$PROFILE"
```

首次点动或策略运动前，由操作人员验收工作空间、机械支撑、物理急停，并核对本地 `motion`
配置中的全部字段。

| 字段 | 配置或测量内容 |
| --- | --- |
| `joint_min_rad`、`joint_max_rad` | 按 `joint1` 到 `joint7` 顺序填写七轴工作范围，单位 rad。所设范围须落在扣除驱动安全裕量后的固件软限位内。 |
| `joint_speed_rad_s`、`joint_accel_rad_s2` | 驱动器使用的七轴正值速度和加速度上限。 |
| `joint_torque_nm`、`max_arm_temp_c` | 七轴实测力矩停机阈值和一个温度停机阈值，单位分别为 N·m 和 °C。执行器侧力矩限制由固件负责。 |
| `max_target_delta_rad` | 相对于实测关节位置及上一条接受目标的最大步进，单位 rad。 |
| `gripper_open_mm`、`gripper_speed_mm_s`、`gripper_force_n`、`max_gripper_temp_c` | 夹爪张开行程、运动速度、抓握力与温度停机阈值。 |
| `gripper_mode` | `calibrated_opening_rad_to_open_grasp`。适配器以标定行程的中点为界，将请求开度角转换为张开或抓握指令。 |
| `command_timeout_s` | 限制相邻接受目标之间的间隔以及推理输入的年龄。至少覆盖一个 30 Hz 控制周期，并实测包含推理和设备反馈的端到端耗时。 |

授权运动后，将 `JOINT`、`DELTA_RAD` 和 `SECONDS_LIMIT` 设置为已验收的轴、小步进和时长。
点动仅下发机械臂目标。

```bash
python -m real_robot.control jog --config "$PROFILE" \
  --joint "$JOINT" --delta-rad "$DELTA_RAD" --seconds "$SECONDS_LIMIT" --confirm-motion
```

比较末次实测位置与目标，在可触及物理急停的条件下验证停机。正常停机由适配器交接至固件
持位。急停、断电或通信故障可能失去保持力矩，初期测试须支撑机构并单独验证物理急停。
Python 与操作系统调度会带来抖动。根据实测的反馈年龄和动作间隔验收控制。

## 3. 录制一个有时长上限的示教回合

使用同一台主机上已经批准的示教服务，要求它发布 `litearm-lerobot` 的 `record_info` 和
`record_status` 流。示教服务持有执行器，采集端订阅状态并打开双摄。确认发布端提供的夹爪
标定文件 SHA-256 与本地一致，并且已经进入稳定跟随状态。

```bash
RUN=data/real_robot/bus_table_episode_001
python -m real_robot.collection.record record --config "$PROFILE" \
  --port 17449 --arm-id armA --seconds "$EPISODE_SECONDS" --out "$RUN"
python -m real_robot.collection.record verify --run "$RUN"
```

每次录制命令把一个通过校验的回合写入新目录。查看输出的视频 PTS 误差、解码帧数和主机
时间差。LeRobot 数据行包含机械臂及夹爪实测位置和伺服速率限制前的示教接受目标，八维均
使用 rad。`frames.jsonl` 保留来源序列号及主机时间。相机使用 RGB 转换完成后的主机时间，
机械臂和夹爪的采样时间根据来源的反馈年龄估算。数据集 `timestamp` 使用 LeRobot 的标称
30 FPS 时间间隔。

`collection.json` 和 `lerobot_v3/meta/real_robot_collection.json` 记录任务、动作来源和
标定摘要。回合中断或校验失败时查看 `recording_failure.json`。

## 4. 验证并运行本地 checkpoint

准备完整的 `pretrained_model/` 和 `train_config.json` 指向的本地训练数据。保留原始数据集
供部署预检追溯采集契约。若训练用了遮罩，推理时传入导出所用的 `--mask-config` 和
`--mask-strategy`。投影还需要匹配的 FK 模型和实机相机标定。用现有流程对照原始与遮罩图像。
[遮罩指南](masking.zh-CN.md)

```bash
python -m real_robot.inference.run check \
  --config "$PROFILE" --checkpoint "$CHECKPOINT"
python -m real_robot.inference.run dry-run \
  --config "$PROFILE" --checkpoint "$CHECKPOINT" --device cpu \
  --observations "$RUN/lerobot_v3" --frame 0 --out data/real_robot/bus_table_dry_run_001
```

离线试跑写出预测动作块，`accepted_targets` 为 `0`。Bus Table 仿真 checkpoint 使用米制夹爪
标签。真机入口要求标定角度契约和两个原生相机输入，且在使能前核验模型的真机训练来源与
夹爪标定摘要。

授权运动后，使用 `STEP_LIMIT` 和 `SECONDS_LIMIT` 设置有界试跑。从每次本地推理执行一个
动作开始，核对时序后再增加执行窗口。

```bash
python -m real_robot.inference.run execute \
  --config "$PROFILE" --checkpoint "$CHECKPOINT" --device cuda \
  --steps "$STEP_LIMIT" --seconds "$SECONDS_LIMIT" --confirm-motion \
  --out data/real_robot/bus_table_live_001
```

从 `result.json` 和 `timeline/` 查看推理、接受目标、实测反馈与停机原因。主机看门狗在策略
计算期间继续运行，在超时或反馈故障后停止接收目标。现场单独评价抓取和放置是否成功。自动
验证使用本地数据或替身设备，完整闭环前须在目标硬件验收时序、力矩限制和停机行为。
