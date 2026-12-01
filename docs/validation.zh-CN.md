[English](validation.md) | 简体中文

用本指南验证 LiteArm Flash ALOHA 的改动，并查找遮罩、LeRobot v3 和仿真的实测结果。
安装 `test` 和 `lerobot` 扩展后，从仓库根目录运行 CPU 测试。

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  OMP_NUM_THREADS=2 python -m pytest -q -p no:cacheprovider
```

## 模块拆分验证

Issue #17 的轻量验证使用 Python 3.10.22、LeRobot 0.4.4 和 MuJoCo 3.15.0，覆盖
模块边界，以及一次小规模的 MuJoCo 数采、训练和推理入口验证。
[实测记录](evidence/module_split_smoke.json)

| 检查项 | 实测结果 |
| --- | --- |
| CPU 回归与命令行入口 | 43 项测试通过，覆盖原生 LeRobot 导出与遮罩。12 个现有主机侧命令成功返回 `--help`。 |
| MuJoCo 无界面新采与回读 | 训练、留出各一个回合，位于不同网格。每路相机 297 帧，分辨率 640 × 480，帧率 30 Hz。校验器将状态和动作逐行与轨迹比对，视频 PTS 误差为零。 |
| ACT 训练 | 使用试采中训练组的 148 帧在 CPU 完成一步优化。新 checkpoint 及两个处理器均成功加载。 |
| ACT 闭环冒烟 | 已归档的 checkpoint 在留出回合 36 查询两次，执行两步动作。闭环达到两步上限后停止。 |
| SmolVLA 推理 | 使用归档中的一条 MuJoCo 观测在 CPU 推理一次，得到数值有限的 `50 × 8` 动作块。 |
| Isaac Sim | 从归档的训练和留出回合各抽样一个，回读双摄及其对齐的状态和动作。静态检查了改动后的 SDK 入口。此次改动的 Isaac 新采集与闭环仍待验证。 |

## 验证仿真与真机工作流拆分

MuJoCo 迁移前后分别使用同一 seed、资产和起点各采集一个训练回合和一个留出回合。记录的
状态与动作目标一致，两路相机各解码 297 帧，视频 PTS 误差均为零。Bus Table SmolVLA
执行到四步上限并保存双摄录像及追踪。旧版在 CPU 重跑时也出现了预测动作的波动。

Isaac SDK 录制并导出一个 148 帧的回合，并通过主机策略启动器单独完成两步 ACT 闭环。
真机工作流冒烟使用替身示教源和相机。一个回合经 LeRobot 导出后，两路各解码六帧，PTS
误差为零。本地 ACT 离线试跑返回 `2 × 8` 动作块，设备接受目标数为零。真机预检拒绝了
使用米制夹爪标签的 Bus Table 仿真 checkpoint。现场验收分阶段进行。 [真机指南](real-robot.zh-CN.md)

## 复跑 MuJoCo 和 ACT 冒烟

在仓库根目录的同一个 Bash 会话中依次运行以下各节。激活安装了 `lerobot` 和 `sim`
扩展的主机环境，确认已提供 `jq` 和支持 `libx264` 的 FFmpeg。示例使用参考工作站的
外向相机数据及已归档的 ACT checkpoint。将 `ARM_ROOT` 和 `GRIPPER_ROOT` 指向你的本地
资产仓库。[仿真输入](simulation.zh-CN.md)

### 1. 每个分组采集一个回合

```bash
CASE="$PWD/data/act/mujoco_outward_20261125/mujoco"
ARM_ROOT="${ARM_ROOT:-$PWD/../../sim/mujoco_sim_system}"
GRIPPER_ROOT="${GRIPPER_ROOT:-$PWD/../../litearm-PhyAgentOS/upstream/litegrip-mujoco}"
RUN=$(mktemp -d /tmp/litearm-module-check.XXXXXXXX)
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1

python scripts/collect_flash_aloha_sim.py collect \
  --train 1 --test 1 --seed 1123 --camera table_outward --operator none \
  --start-manifest "$CASE/collection.json" --arm-root "$ARM_ROOT" \
  --gripper-root "$GRIPPER_ROOT" --out "$RUN/mujoco"
python scripts/verify_flash_aloha_data.py verify --run "$RUN/mujoco"
```

查看 `$RUN/mujoco` 下的 `dataset_validation.json`。训练和留出各应有一个网格，两路
相机的解码帧数均应等于 `frames`。校验器还会核对数据行和轨迹，并要求视频 PTS 误差
不超过 1 ms。如果所选网格的尝试全部失败，检查 `attempts.jsonl`。

### 2. 在 CPU 完成一步训练并保存 checkpoint

```bash
jq '.policy.device = "cpu" | .policy.pretrained_backbone_weights = null
    | .dataset.video_backend = "pyav" | .batch_size = 1
    | .num_workers = 0 | .save_freq = 1' \
  configs/act_mujoco_train.json > "$RUN/act_train_config.json"

CUDA_VISIBLE_DEVICES='' python scripts/train_lerobot_policy.py train \
  --dataset-root "$RUN/mujoco/lerobot_v3" --split train --steps 1 \
  --config "$RUN/act_train_config.json" --out "$RUN/act_train"
jq -r '.checkpoint' "$RUN/act_train/artifacts.json"
```

此运行在本地初始化骨干网络，验证训练和保存流程。打印的 checkpoint 路径相对于
`$RUN/act_train`。在 `train.log` 和 `train_metrics.csv` 中查看优化器的更新记录。
完整训练配方见 ACT 指南。[ACT 工作流](act-workflow.zh-CN.md)

### 3. 用已归档的 ACT checkpoint 执行两步控制

```bash
BASELINE="$PWD/data/runs/act_train_rollout_20261125"
jq '.max_steps = 2 | .stable_frames = 2 | .execute_steps = 1' \
  configs/act_mujoco_rollout.json > "$RUN/act_rollout_config.json"

CUDA_VISIBLE_DEVICES='' python scripts/eval_act_mujoco.py \
  --collection "$CASE/collection.json" --episode 36 \
  --checkpoint "$BASELINE/train/checkpoints/002400/pretrained_model" \
  --arm-root "$ARM_ROOT" --gripper-root "$GRIPPER_ROOT" --device cpu \
  --config "$RUN/act_rollout_config.json" --out "$RUN/act_rollout"
jq '{steps, queries, stop_reason, success}' "$RUN/act_rollout/result.json"
```

预期执行两步、查询两次，`stop_reason` 为 `maximum_steps`。冒烟在两步时停止，记录的
`success` 为 `false`。验证抓放完成时使用完整闭环配置。Isaac 新采和 SmolVLA 评测可按
对应指南运行。[仿真流程](simulation.zh-CN.md) [SmolVLA 评测](mask-ablation.zh-CN.md)

## 验证 Bus Table 录制与回放

运行 Bus Table 部署示例并设置 `--max-steps 120`。参考冒烟使用种子 219 的训练回合 0，
执行了完整的 120 步预算。部署时打开打印的回环 URL。看到回放提示后，检查
`timeline/status.json` 是否标记录制完成，用 `ffprobe` 确认解码帧数是否与 `result.json`
中的执行步数一致，最后按 Ctrl+C 关闭 HTTP 服务。
[部署命令与产物检查](deployment-trace-viewer.zh-CN.md#3-录制-bus-table-回合并实时观看)

此检查覆盖启动、录制和回放。评估 checkpoint 的任务成功率时，使用完整回合及其落篮结果。

## 早期仓库拆分验证

- 在 Ubuntu 22.04、Python 3.10 和 LeRobot 0.4.4 上通过 40 项 CPU 测试。原生
  回读跨两个回合检查源文件哈希，以及导出的时间戳、帧索引、任务、状态和动作值。
  同时检查夹爪字段及编码前的 RGB 审计。
- 无界面 MuJoCo 试采通过两个回合，每个空间分组各一个。每路相机成功解码 612 帧，
  报告的视频 PTS 误差为零。校验器将状态和动作逐行与保存的轨迹比较。 [MuJoCo 试采校验](evidence/mujoco_pilot_validation.json)
- Isaac Sim PhysX 试采记录了 10 次尝试，并恢复出两个通过验收的回合。第二个回合
  使用了新的一组抓取高度偏移。两路相机各解码 426 帧，报告的 PTS 误差为零。 [Isaac 试采校验](evidence/isaac_pilot_validation.json)
- Isaac Sim 配对渲染试采用 `cal_rear` 的一个已录制状态和四个视角，每个视角各一帧
  有人和无人画面。投影一致性检查通过，分辨率对齐后的 IoU 为 0.99733。 [配对试采一致性](evidence/paired_pilot_parity.json)

## 归档复现记录

| 证据 | 记录结果 |
| --- | --- |
| [投影一致性](evidence/archived_mask_parity.json) | 三个归档仿真状态。有人和无人输入使用相同遮罩，不同分辨率对齐后的 IoU 最低为 0.99435 |
| [Isaac v3 回读](evidence/isaac_archive_validation.json) | 24 个 PhysX 回合，18 个训练、6 个按位置留出，每路相机 5,112 帧 |
| [MuJoCo v3 回读](evidence/mujoco_archive_validation.json) | 240 个 MuJoCo 回合，192 个训练、48 个按位置留出，每路相机 73,440 帧 |
| [合成诊断](evidence/synthetic_policy.png) | 平面策略比较原图、手臂带遮罩、完整遮罩和背景参考四组条件 |

本机当前的仿真数据和共用证据位于
`data/datasets/bulk_smoothed_20261125/`。两套原生数据集根目录是
`isaac_v3/lerobot_v3/` 和 `mujoco/lerobot_v3/`。
从该数据集目录运行 `sha256sum --check evidence/lerobot_datasets.sha256` 可校验两套数据。
2026-11-23 的早期批次已清理，仅保留证据和少量元数据于
`data/archive/bulk_original_20261123/`。

三份中文原报告中的证据链接指向本机归档和原工作目录。
[方法指南](evidence/zh-CN/FLASH_ALOHA_GUIDE.md) ·
[遮罩复现报告](evidence/zh-CN/FLASH_ALOHA_REPRO_REPORT.md) ·
[仿真采集报告](evidence/zh-CN/FLASH_ALOHA_SIM_COLLECTION.md)

Isaac 全量校验会读取 `occlusion-masking` 中的原始轨迹。早期预处理证据在该工作目录的
`isaac/outputs/flash_aloha_repro_20261119/`。指标对应记录中的仿真或合成场景。
物理装置需要使用自己的标定并验证可见性。

## 重跑合成诊断

安装 `bench` 扩展后，从仓库根目录启动一次简短的 CPU 试跑。四组条件分别写入权重，
并输出指标 JSON。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 python scripts/run_flash_aloha_policy.py \
  --train 64 --val 4 --test 4 --epochs 1 --out data/flash_diagnostic_smoke
```
