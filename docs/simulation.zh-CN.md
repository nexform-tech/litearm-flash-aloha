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

## 2. 运行 MuJoCo 试采

从每组各一个回合开始。无界面渲染默认使用 EGL。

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
`--plans`，并为每次原始运行传入一个 `--capture`，再从恢复目录导出。方块未能
抬升时，查看 `attempts.jsonl`。测试一组新偏移时，用相同的种子和分组大小重新规划，
并传入 `--isaac-grasp-height-offset-mm 6 10 4 12`。仅录制缺失的回合，保留其
原网格位置和引用的 NPZ 文件。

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
