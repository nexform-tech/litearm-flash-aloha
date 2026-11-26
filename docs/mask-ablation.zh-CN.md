[English](mask-ablation.md) | 简体中文

本报告评估：在训练图像上应用 Flash ALOHA 算法遮罩，是否能改善在同一 LiteArm 场景、无操作者条件下部署的 SmolVLA 动作专家。它面向在脚本化 LiteArm 数据上比较遮罩策略的工程师，并记录一次受控 2 x 2 实验的场景、数据集、训练配方、部署协议和证据。

## 1. 实验设计

实验是 2 x 2 因子设计。两个因子是仿真器（MuJoCo 或 Isaac Sim）与算法遮罩（关或开）。四个策略都在“有人手”采集上训练，并在各自仿真器的“无人手”场景中部署。

| 单元 | 训练帧 | 仿真器 | 算法遮罩 |
| --- | --- | --- | --- |
| A | 有人手 | MuJoCo | 关 |
| B | 有人手 + `operator_mask` | MuJoCo | 开 |
| C | 有人手 | Isaac Sim | 关 |
| D | 有人手 + `operator_mask` | Isaac Sim | 开 |

本仓库的四个场景是两个仿真器与“有人手/无人手”的交叉。有人手场景提供训练数据，无人手场景提供部署数据；算法遮罩是在有人手帧之上的一种变换，而不是替换场景。

## 2. 场景与数据集

两份源采集都使用种子 1123、`preclose_quintic_v4` 轨迹、640 x 480 的 `table_outward` 前视相机、30 帧每秒、八维状态与动作，以及空间网格划分。

| 场景或数据集 | 用途 | Episodes | Frames | 划分 |
| --- | --- | ---: | ---: | --- |
| MuJoCo 有人手 | 训练源 | 240 | 34,778 | train 0:192, test 192:240 |
| MuJoCo 无人手 | 部署场景 | 240 | 34,778 | test 192:240 |
| Isaac 有人手 | 训练源 | 80 | 11,708 | train 0:64, test 64:80 |
| Isaac 无人手 | 部署场景 | 80 | 11,708 | test 64:80 |
| MuJoCo `operator_mask` | 单元 B 训练数据 | 240 | 34,778 | train 0:192, test 192:240 |
| Isaac `operator_mask` | 单元 D 训练数据 | 80 | 11,708 | train 0:64, test 64:80 |

无人手数据集保留全部状态、动作、时间戳、episode 边界、相机名称和划分单元；只有 RGB 内容改变。归档源数据集位于 `data/runs/bulk_20261125.ly90eZgy/`。运行目录是 `data/runs/mask_ablation_20261126.CA6yocWw/`，其中的 `experiment.json` 是机器可读的单元清单。

## 3. 算法遮罩

遮罩来自 `src/occlusion_masking/` 的 Flash ALOHA `FlashTransform`。它由观测自身的七个关节值计算，把被遮像素置黑，并在导出训练帧和部署时使用完全相同的变换。策略 `operator_mask` 组合两种操作：

- 以腕部连杆为锚点、使用 `configs/flash_aloha_litearm/` 中调好的矩形做前向运动学投影，覆盖前视相机中的操作者前臂；
- 腕部相机顶部 42% 的固定带，覆盖操作者手指出现的区域。

标定由 MuJoCo 场景在 640 x 480 下生成，因此前视相机内参、腕部内参和末端变换都与采集一致。遮罩不改变记录的 state 或 action。

| 相机 | 操作者像素（均值） | 遮罩占比 | 遮罩后剩余操作者 |
| --- | ---: | ---: | ---: |
| `front` | 1.3% | 9.4% | 操作者像素的 32% |
| `wrist` | 9.2% | 42.1% | 0% |

腕部相机承载了大部分操作者信号，已被完全覆盖。前视相机在夹爪附近仍留有少量手部；调好的矩形故意止于腕部，以保留夹爪和方块的像素。预览和覆盖面板在 `masking_v2/coverage/` 下。

## 4. 训练配方

每个策略微调 `lerobot/smolvla_base`，冻结视觉-语言骨干，只训练动作专家和状态投影。微调前先把基础配置改写为本数据集的状态与相机模式；否则原版配置（六维状态、三个相机）会让最后两个关节缺少归一化。

| 设置 | 值 |
| --- | --- |
| 可训练参数 | 99,880,992 / 450,046,176 |
| 步数 | 20,000 |
| Batch size | 4 |
| 保存间隔 | 4,000 步 |
| 种子 | 1125 |
| 优化器 | 基础预设，峰值学习率 1e-4，余弦衰减到 2.5e-6 |
| 精度 | AMP |
| Chunk size | 50 |
| 图像预处理 | 512 x 512 等比缩放并填充 |
| 数据增强 | 无 |

四次训练都使用 `scripts/train_smolvla_action_expert.py`。检查点位于 4,000、8,000、12,000、16,000、20,000 步，以及 `last`。训练使用完整数据集的归一化统计量；episode 选择器只把采样限制在训练划分内，不会在该划分上重新计算统计量。

## 5. 部署协议

每个策略在各自仿真器的无人手场景中部署：相同相机预设、物体起始位置、桌面、盘子和方块，相同物理步频，只是隐藏操作者。遮罩单元在部署时也应用 `operator_mask`，使用与训练相同的标定契约。遮罩是策略输入的一部分，不是采集属性。

MuJoCo 使用 `scripts/eval_policy_mujoco.py`：30 Hz、每个动作 40 个物理子步、关节限位裁剪、240 步。Isaac 使用 `isaac/eval_policy.py` 与项目环境中的 `scripts/serve_policy_tcp.py`；Isaac Python 负责渲染和 PhysX 步进，服务端应用遮罩并返回动作块。两者都每次查询执行 16 个动作，种子为 `1125 + episode_index`，并使用十二个留出起始位置。流匹配采样器从全局生成器取噪声，因此设种后重复运行完全一致；重复运行在步数、抬升和放置误差上完全复现。

MuJoCo 成功条件要求盘子接触、抬升至少 25 mm、最终方块漂移小于 3 mm、落在盘子内且边缘余量 3 mm、高度容差 3.5 mm。Isaac 评分使用归档 Isaac 校验器的阈值：抬升至少 25 mm、漂移小于 4 mm、距盘子中心 45 mm 以内、高度容差 3.5 mm。

## 6. 结果

每个单元用种子 1125 跑十二个留出起始位置，每次查询执行 16 个动作。

| 仿真器 | 算法遮罩 | 成功 | 平均抬升 (mm) | 平均放置误差 (mm) | 平均步数 |
| --- | --- | ---: | ---: | ---: | ---: |
| MuJoCo | 关 | 11/12 (92%) | 66.5 | 21.5 | 142.3 |
| MuJoCo | 开 | 12/12 (100%) | 75.5 | 4.8 | 135.4 |
| Isaac | 关 | 11/12 (92%) | 63.6 | 27.6 | 240.0 |
| Isaac | 开 | 12/12 (100%) | 72.3 | 9.9 | 240.0 |

全体均值包含每个无遮罩单元中的那一次抓取失败，其方块最终远离盘子。仅统计成功 rollout：

| 仿真器 | 算法遮罩 | 成功 rollout 平均抬升 (mm) | 成功 rollout 平均放置误差 (mm) |
| --- | --- | ---: | ---: |
| MuJoCo | 关 | 72.1 | 7.1 |
| MuJoCo | 开 | 75.5 | 4.8 |
| Isaac | 关 | 68.9 | 10.0 |
| Isaac | 开 | 72.3 | 9.9 |

一致的效果是：遮罩在两个仿真器中都消除了抓取失败。在成功的 rollout 中，抬升余量在两个仿真器中都提高约 3.4 mm；MuJoCo 的放置误差从 7.1 降到 4.8 mm，Isaac 的放置误差基本不变。MuJoCo 遮罩单元以 135 步完成稳定放置并撤离，无遮罩为 142 步。Isaac 评分器对两个单元都跑满 240 步预算，因此步数不区分二者。

图为 `data/runs/mask_ablation_20261126.CA6yocWw/report/success_rates.svg`。逐 episode 的 rollout 视频、轨迹和 `result.json` 位于 `data/runs/mask_ablation_20261126.CA6yocWw/eval/`。

## 7. 解释与局限

- 遮罩在训练导出和部署时都应用。无遮罩单元两个阶段都不遮，因此比较的是完整的 Flash ALOHA 契约，而不是只在训练时干预。两个仿真器方向一致：成功率提高一次 rollout，放置误差降低四到五倍。
- 两个无遮罩单元各有一个抓取失败（抬升约 5–6 mm），遮罩消除了该失败。在成功的 rollout 中，抬升余量在两个仿真器中都提高约 3.4 mm。MuJoCo 的放置误差从 7.1 降到 4.8 mm；Isaac 的放置误差基本不变，约 10 mm。
- 遮罩在 MuJoCo 场景上标定。Isaac 相机与关节约定和归档采集一致，两个仿真器使用同一标定；不同的 Isaac 相机标定需要新的遮罩契约。
- 遮罩在前视相机中仍留有部分操作者手部，并遮住腕部图像顶部 42%。两者都是标定矩形与腕部固定带的可量化取舍，不是逐 episode 调参。
- 每个单元一个训练种子、每个单元十二次 rollout，使成功率分辨率较粗。抬升、放置误差和步数比二值成功标志包含更多信息。
- 报告结果是仿真闭环部署。物理样机需要自己的相机标定、操作者遮罩和安全检查。

## 8. 复现

在仓库根目录、安装 `lerobot` 和 `sim` extras 后运行。命令构建遮罩标定与数据集、训练缺失单元、在每个单元的无人手场景中评测，并写出表格。

```bash
RUN=$(mktemp -d "$PWD/data/runs/mask_ablation_20261126.XXXXXXXX")
python scripts/build_algorithmic_mask_config.py config \
  --run data/runs/bulk_20261125.ly90eZgy/mujoco \
  --out "$RUN/masking" --arm-root /home/yd/wl/sim/mujoco_sim_system
python scripts/build_algorithmic_mask_config.py coverage \
  --run data/runs/bulk_20261125.ly90eZgy/mujoco \
  --config "$RUN/masking/algorithmic_masking.yaml" \
  --out "$RUN/masking/coverage" --arm-root /home/yd/wl/sim/mujoco_sim_system
python scripts/build_operator_masked_dataset.py mujoco \
  --run data/runs/bulk_20261125.ly90eZgy/mujoco \
  --out "$RUN/datasets/mujoco_hand_mask" \
  --arm-root /home/yd/wl/sim/mujoco_sim_system \
  --mask-config "$RUN/masking/algorithmic_masking.yaml" \
  --mask-strategy operator_mask
python scripts/prepare_lerobot.py flash \
  --root data/runs/bulk_20261125.ly90eZgy/isaac_v3/lerobot_v3 \
  --video-backend pyav --config "$RUN/masking/algorithmic_masking.yaml" \
  --strategy operator_mask --joint-unit rad \
  --output "$RUN/datasets/isaac_hand_mask/lerobot_v3"
python scripts/run_mask_experiment.py init --run "$RUN" \
  --mask-config "$RUN/masking/algorithmic_masking.yaml"
python scripts/run_mask_experiment.py train --run "$RUN"
python scripts/run_mask_experiment.py eval --run "$RUN" \
  --arm-root /home/yd/wl/sim/mujoco_sim_system --n-action-steps 16 --seed 1125
python scripts/run_mask_experiment.py analyze --run "$RUN"
```

有人手采集保持只读。每份遮罩数据集和每次 rollout 都写入新目录；工具拒绝覆盖已存在的路径。
