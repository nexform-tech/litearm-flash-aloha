[English](simulation.md) | 简体中文

本指南用于运行 LiteArm 小红方块抓放脚本和遮挡配对渲染。采集器保留轨迹、相机录像与
按位置划分的训练和测试集，便于核验各个数据集。

## 1. 准备仿真输入

从仓库根目录运行。激活已安装 `sim` 和 `lerobot` 扩展的主机环境。将以下路径调整为
可信的本地工作目录和已安装的 Isaac Sim 启动脚本。运行过程只读取这些路径中的资产。

```bash
SIM_ROOT="$PWD/../litearm-vla-sim"
ARM_ROOT="$PWD/../mujoco_sim_system"
GRIPPER_ROOT="$PWD/../litegrip-mujoco"
REFERENCE="$PWD/../lerobot_robot_litearm/src/lerobot_robot_litearm/_hardware/contract.py"
ISAAC="$HOME/isaacsim/python.sh"
USD="$SIM_ROOT/isaac_usd/litearm7_pick_place.usd"
MODEL="$SIM_ROOT/isaac_usd/mjcf/litearm7_gripper.xml"
mkdir -p data
RUN=$(mktemp -d "$PWD/data/flash_sim.XXXXXXXX")
```

仿真代码读取 `SIM_ROOT/src/litearm_vla_sim`。机械臂和夹爪工作目录提供 MJCF、网格
模型及 Python 常量。参考模块提供相机参数和特征名。读取两个 Python 常量模块时会执行
它们的顶层代码。 [输入来源](provenance.zh-CN.md)

两套采集器均以 30 Hz 记录状态、动作和相机帧。MuJoCo 的物理步频为 1,200 Hz，
Isaac Sim 为 120 Hz。Flash ALOHA 上游单臂示例的机器人采样和动作频率为 100 Hz，
相机模式单独配置。 [上游任务配置](../upstream/flash-aloha/src/config/tasks/single_arm.yaml)

五次轨迹从 0.480 米高的末端姿态出发，释放后抬升到 0.465 米收尾。起止目标相差
35 毫米，方向相差约 8.5°。默认俯视机位 `table_outward` 的世界坐标 Z 为 0.98 米，
垂直视场为 39°，光轴相对 `table_high` 向远离机械臂基座的方向外转约 10°。

动作方向兼容的路点连续通过。夹爪在下降阶段 `descend` 从全开收至 55% 开度，
此时两指垫的名义间距约为 49 毫米，给边长 24 毫米的方块留出净空。在 30 Hz 下，
`settle` 占一帧，之后完成余下的闭合。闭合后的保持和末尾高位停稳的名义时长各为
0.10 秒。机械臂每轴的指令上限为 2.05 rad/s 和 8.0 rad/s²，夹爪开度指令的上限为
3.40 rad/s 和 17.0 rad/s²。Isaac Sim 采集时将两指驱动的阻尼设为 18 N·s/m，
抑制预闭合到最终夹持之间的回弹。

用轨迹中的 `state` 和 `tool_pose` 衡量仿真实测运动。`tool_pose` 每行记录夹爪
基座的世界坐标位置和四元数，位置单位为米，四元数顺序为 WXYZ。`jaw_contact`
按右指、左指顺序记录布尔接触状态。MuJoCo 读取指垫与方块之间的有效接触约束，
Isaac Sim 的每指接触力阈值为 0.03 N。合格回合在 `settle` 结束前的采样帧中无夹爪
接触，并且在 `lift` 首帧双指接触。五指网格使用写入同帧 `observation.state` 的实测
开度驱动弯曲。录制画面隐藏与夹爪重叠的橙色末端参考网格及 TCP 标记。

## 2. 运行 MuJoCo 试采

探索时两套采集器默认在每组各录制一个回合。MuJoCo 的无界面渲染默认使用 EGL。

```bash
python scripts/collect_flash_aloha_sim.py collect --train 1 --test 1 --seed 1123 \
  --sim-root "$SIM_ROOT" --arm-root "$ARM_ROOT" --gripper-root "$GRIPPER_ROOT" \
  --reference-contract "$REFERENCE" --out "$RUN/mujoco"
python scripts/verify_flash_aloha_data.py verify --run "$RUN/mujoco"
```

通过验收的回合需落盘接触、抬升至少 25 mm 并稳定放置。原生视频和特征位于
`lerobot_v3/`，原始状态和动作轨迹位于 `traces/`，证据记录在 `attempts.jsonl`、
`collection.json` 和 `dataset_validation.json`。指定新的输出路径使用 `probe` 模式，
比较仿真机位和投影遮罩。其 `--mask-model` 默认使用所选 `SIM_ROOT` 中的 `MODEL`。

重采时可将上一轮的 `collection.json` 作为 `--start-manifest` 传给 `collect` 或
`plan`，并用 `--train` 和 `--test` 指定回合数量。采集器先尝试归档中的方块位置和
偏航角，再在原空间网格和分组内尝试其他位置。通过新的 `--out` 目录保存本次录制。

## 3. 录制并导出 Isaac Sim 试采

主机 Python 使用 MuJoCo 生成目标。Isaac 用 PhysX 判断接触与放置，并用 RTX 录制
相机图像。每次运行一个 Isaac 进程。检查 `ffmpeg` 是否支持原始录制所需的 `ffv1`。

```bash
ffmpeg -hide_banner -encoders 2>/dev/null | rg ffv1
python scripts/collect_flash_aloha_sim.py plan --train 1 --test 1 --seed 1123 \
  --sim-root "$SIM_ROOT" --arm-root "$ARM_ROOT" --gripper-root "$GRIPPER_ROOT" \
  --reference-contract "$REFERENCE" --out "$RUN/plans"
"$ISAAC" --no-ros-env isaac/collect_flash_aloha.py --usd "$USD" \
  --plans "$RUN/plans" --out "$RUN/isaac_raw"
python scripts/verify_flash_aloha_data.py isaac-export \
  --raw "$RUN/isaac_raw" --out "$RUN/isaac_v3"
python scripts/verify_flash_aloha_data.py verify --run "$RUN/isaac_v3"
```

另选路径使用 `--probe --limit 1` 采集相机画面，或使用 `--physics-only --limit 1`
检查接触和位姿。需要合并多次通过验收的录制时，给 `isaac-recover` 传入原始
`--plans`，并为每次原始运行传入一个 `--capture`，再从恢复目录导出。
`attempts.jsonl` 记录实测开度、夹指接触力和失败原因。Isaac 在两侧夹指接触方块后
才抬升，两侧都张开并脱离方块后才撤离。两项条件都要求连续满足三帧，新版在名义阶段
结束后最多额外等待 0.20 秒。抓取高度默认在原 IK 目标上增加 `8 10 6 12 4 14` mm 作为候选。
释放目标默认提高 10 mm，为夹爪在盘面上方张开留出空间。更换场景时可用
`--isaac-grasp-height-offset-mm` 和 `--isaac-release-height-mm` 调整。

## 4. 复现配对遮罩评估

配对渲染器在采集有人与无人视角前设置相同的录制关节与物体状态。它从
`--rollouts-root` 读取 ACT 和 SmolVLA 轨迹归档。

```bash
"$ISAAC" --no-ros-env isaac/render_occlusion_matrix.py --usd "$USD" \
  --rollouts-root "$SIM_ROOT/data/policy_eval" --smoke --cases cal_rear \
  --out "$RUN/paired_smoke"
```

完整标定渲染使用新的输出路径，省略 `--smoke --cases cal_rear`。绘图需要安装
`analysis` 扩展。

```bash
"$ISAAC" --no-ros-env isaac/render_occlusion_matrix.py --usd "$USD" \
  --rollouts-root "$SIM_ROOT/data/policy_eval" --out "$RUN/paired"
python isaac/calibrate_flash_aloha.py --render "$RUN/paired" \
  --out "$RUN/calibration" --model "$MODEL"
python scripts/tune_flash_aloha.py --render "$RUN/paired" \
  --config "$RUN/calibration/masking.yaml" --cases cal_rear \
  --out "$RUN/calibration/masking.tuned.yaml" --report "$RUN/tuning.json"
python isaac/analyze_flash_aloha.py --render "$RUN/paired" \
  --config "$RUN/calibration/masking.tuned.yaml" --out "$RUN/analysis" --save-masks
python isaac/verify_flash_aloha_parity.py --render "$RUN/paired" \
  --config "$RUN/calibration/masking.tuned.yaml" --out "$RUN/parity.json"
```

同时报告人体覆盖率和保留的任务像素。渲染器测量固定状态下的可见性。物理采集在仿真器
中评估抬升、接触和放置。 [归档结果](validation.zh-CN.md)
