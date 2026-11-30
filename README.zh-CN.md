[English](README.md) | 简体中文

LiteArm Flash ALOHA 帮助机器人开发者将单臂示教数据用于策略学习，并在推理时应用同一套
RGB 遮罩。项目支持预览和导出本地 LeRobot v3 数据集、在仿真中采集 LiteArm 与 LiteGrip
脚本抓放回合，以及在本地训练和评测 ACT、SmolVLA 策略。

## 快速开始

在仓库根目录创建独立的 Python 3.10 环境，然后对一张合成 RGB 图像应用固定区域遮罩。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python - <<'PY'
import numpy as np
from occlusion_masking import FlashAlohaMasker

camera = 'observation.images.front'
masker = FlashAlohaMasker('overhead_left_edge', 'configs/flash_region_example.yaml')
rgb = np.full((48, 64, 3), 255, dtype=np.uint8)
masked, _ = masker.mask({camera: rgb}, np.empty(0))
print(int(np.count_nonzero(masked[camera][:, :, 0] == 0)))
PY
```

示例对一张 `48 × 64` 的合成图像进行处理，输出 `384`，表示被置黑的像素数。
此示例只需基础 Python 依赖，用于检查内存中的遮罩变换。

## 选择运行环境

参考主机使用 Ubuntu 22.04 和 Python 3.10。在已激活的项目环境中运行主机端脚本。

| 工作流 | 环境要求 |
| --- | --- |
| 对内存中的 RGB 帧应用遮罩 | `python -m pip install -e .`。经标定的 FK 投影还需要 `sim` 扩展，以及匹配的 MJCF 和相机标定。 |
| 预览或导出 LeRobot v3 数据 | `python -m pip install -e '.[lerobot]'`，将 LeRobot 固定为 `0.4.4`。 |
| 在 MuJoCo 中采集或评测 | `python -m pip install -e '.[sim,lerobot]'`、MuJoCo `3.15.0`、LiteArm 和 LiteGrip 资产，以及用于无界面渲染的 EGL。 |
| 在 Isaac Sim 中采集或评测 | Isaac Sim 6.1、自带的 Python 和 RTX 设备。目标规划、LeRobot 导出及策略服务使用主机 Python。 |

FFmpeg 要求和 Python 环境的检查方法见[环境配置](docs/setup.zh-CN.md)。

## 运行工作流

### 部署 Bus Table 并打开看板

在仓库根目录激活 MuJoCo 运行环境。将 `CHECKPOINT` 指向完整的 `pretrained_model/`
目录，`CATALOG` 指向对应数据集的 `meta/bus_table_episodes.jsonl`。从目录索引中选择回合编号。

```bash
python scripts/deploy_bus_table.py \
  --checkpoint "$CHECKPOINT" --catalog "$CATALOG" --episodes 467:468 \
  --device cuda --lookahead-steps 2 --blend-steps 4
```

打开终端打印的 `Trace viewer` 地址。部署会在 `data/` 下创建新目录，将正视和腕部画面
保存进 `rollout.mp4`，同时记录可回放的 `timeline/`。回合结束后按 Ctrl+C 关闭看板。
需要录完自动退出时用 `--no-view`。训练场景路径、同步对照和产物校验见部署指南。
[Bus Table 部署与回放](docs/deployment-trace-viewer.zh-CN.md#3-录制-bus-table-回合并实时观看)

### 检查和预览现有数据集

在仓库根目录激活安装了 `lerobot` 扩展的 Python 环境。示例使用本地已有的外向相机归档。
将 `SOURCE` 指向自己的 LeRobot v3 根目录，也可以按仿真指南生成数据集。数据集根目录
包含 `meta/info.json`、`data/` 和 `videos/`。[仿真指南](docs/simulation.zh-CN.md)

```bash
SOURCE="${SOURCE:-$PWD/data/act/mujoco_outward_20261125/mujoco/lerobot_v3}"
RUN=$(mktemp -d /tmp/litearm-mask-preview.XXXXXXXX)

python scripts/prepare_lerobot.py inspect --root "$SOURCE"
python scripts/prepare_lerobot.py flash --root "$SOURCE" --video-backend pyav \
  --config configs/flash_region_example.yaml --strategy overhead_left_edge \
  --preview-episode 0 --output "$RUN/preview"
```

打开 `$RUN/preview/observation.images.front/00000000.png` 查看并排对照图，在
`preview.json` 中查看每帧受影响的像素比例。导出训练数据时，选择新的输出目录，
检查新数据集中的 `meta/occlusion_workflow.json`。[遮罩指南](docs/masking.zh-CN.md)

### 采集仿真示教

使用 `scripts/collect_flash_aloha_sim.py collect` 进行 MuJoCo 采集，或用其 `plan` 模式
为 Isaac Sim 生成脚本目标。Isaac 入口 `isaac/collect_flash_aloha.py` 记录 PhysX 轨迹和
相机数据。使用 `scripts/verify_flash_aloha_data.py isaac-export` 将采集结果转换为原生
LeRobot v3，再用 `verify` 比对数据、轨迹与视频时间戳。[仿真指南](docs/simulation.zh-CN.md)

采集 Bus Table 时，依次用 `plan_bus_table_layouts.py` 生成候选摆位、
`collect_bus_table_sim.py` 录制验收通过的回合、`finalize_bus_table_collection.py` 导出
数据集。部署时可从新数据集的 `meta/bus_table_episodes.jsonl` 选择确切摆位。
[Bus Table 采集](docs/simulation.zh-CN.md#6-采集-lerobot-v3-bus-table-数据集) · [数据集发布与校验](docs/bus-table-dataset-management.zh-CN.md)

### 训练和运行 checkpoint

ACT 使用 `scripts/train_lerobot_policy.py` 和 `configs/act_mujoco_train.json`。
SmolVLA 动作专家使用 `scripts/train_smolvla_action_expert.py`。保留完整的
`pretrained_model/` 目录，推理时会加载模型及输入和输出处理器。
[ACT 工作流](docs/act-workflow.zh-CN.md) · [SmolVLA 工作流](docs/mask-ablation.zh-CN.md)

使用 `scripts/eval_act_mujoco.py` 评测 ACT 基线，使用 `scripts/eval_policy_mujoco.py` 评测
通用 LeRobot 策略。`scripts/eval_policy_isaac.py` 通过本地 TCP 服务在主机 Python 中运行
策略，并在 Isaac SDK 中运行仿真。训练使用遮罩图像时，推理需要匹配遮罩配置和输入相机
几何。[策略执行](docs/architecture.zh-CN.md#策略执行)

## 仓库结构

| 模块 | 位置 | 职责 |
| --- | --- | --- |
| 仿真 | `src/occlusion_masking/simulation/`、`isaac/pick_place_scene.py` | 为采集和评测提供共用的场景复位、相机渲染和标定。 |
| 控制 | `src/occlusion_masking/control/` | 脚本抓放、轨迹采样和夹爪门控。 |
| 数采 | `src/occlusion_masking/collection/`、`isaac/collect_flash_aloha.py` | 录制回合、导出 LeRobot、按空间划分数据并校验。 |
| 遮罩 | `src/occlusion_masking/masking.py`、`src/occlusion_masking/flash_aloha.py` | 共用的 `FlashTransform`、固定区域遮罩和经标定的 FK 投影。 |
| 训练 | `src/occlusion_masking/training/` | 策略配方、训练指标和 checkpoint。 |
| 推理 | `src/occlusion_masking/inference/`、`isaac/eval_policy.py` | 加载 checkpoint、预测动作和运行仿真闭环。 |

主机端命令放在 `scripts/`，纳入版本管理的配方与标定放在 `configs/`。数据集、日志和
checkpoint 写到 `data/` 下的新目录或仓库外的新目录。[架构说明](docs/architecture.zh-CN.md)

## 数据与运行产物

- **观测与动作。** `observation.images.front` 和 `observation.images.wrist` 保存两路相机数据。`observation.state` 和 `action` 各有八个值，依次为七个关节及 `gripper.pos`。机械臂动作为弧度制绝对关节目标。小红块工作流使用弧度制夹爪开度，闭合时为零。Bus Table 使用米制夹爪滑动位移。从运行目录的 `collection.json` 读取单位、量程和 FPS。[数据契约](docs/architecture.zh-CN.md#数据集字段与时序)
- **采集。** `collection.json` 记录场景和通过验收的回合。`attempts.jsonl` 记录采集尝试。`dataset_validation.json` 报告数据行对齐、分组覆盖和视频 PTS 误差。
- **训练与推理。** `artifacts.json` 指向训练配置、日志和 checkpoint。checkpoint 的 `train_config.json` 可用于核对训练回合。闭环的 `result.json` 记录实际执行步数、停止原因和仿真落篮结果。Bus Table 还会保存 `trace.npz`、回放事件、编码诊断和运行摘要 `summary.json`。

## 验证

模块拆分通过 43 项 CPU 测试。MuJoCo 新试采通过两个回合，每路相机 297 帧，报告的视频
PTS 误差为零。ACT 完成一次 CPU 训练更新，并用归档 checkpoint 独立执行两步闭环。
SmolVLA 在 CPU 上推理一次，输出 `50 × 8` 动作块。Isaac Sim 的检查覆盖归档抽样回读及
SDK 入口静态检查。[实测记录](docs/evidence/module_split_smoke.json)

按验证指南复跑 MuJoCo 和 ACT 冒烟。[验证指南](docs/validation.zh-CN.md)

查阅全部指南、外部来源与许可信息。[文档索引](docs/index.zh-CN.md) · [来源](docs/provenance.zh-CN.md)
