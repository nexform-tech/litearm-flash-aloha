[English](act-workflow.md) | 简体中文

# 训练 LeRobot 策略并在 MuJoCo 验证 ACT

本指南供 LiteArm 开发者使用本地数据集训练策略、保留训练记录，并加载 ACT 权重，
用 MuJoCo 的实时观测执行抓放回合。

## 1. 准备环境

从仓库根目录执行命令。参考环境使用 Ubuntu 22.04、Python 3.10、LeRobot 0.4.4、
MuJoCo 3.15.0 和支持 CUDA 的 PyTorch。激活项目环境，并按环境指南安装 Python
依赖。MuJoCo 默认通过 EGL 渲染。预览视频编码需要支持 `libx264` 的 FFmpeg。
ACT 配置使用 TorchVision 本地 ImageNet 缓存初始化 ResNet-18。 [环境指南](setup.zh-CN.md)

~~~bash
cd /home/yd/wl/VLA/litearm-flash-aloha
conda activate litearm-lerobot
python -c 'from importlib.metadata import version; import torch; print(version("lerobot"), version("mujoco"), torch.cuda.is_available())'
ffmpeg -hide_banner -encoders | rg libx264
~~~

## 2. 准备数据分组并训练

训练入口读取包含 RGB 视频的本地 LeRobot v3 数据集。分组名称及连续回合范围来自
`meta/info.json`。对外转机位的 MuJoCo 数据，`train: 0:32` 选中回合 0 到 31，
共 4,837 帧。回合 32 到 39 是空间留出组。训练入口使用 LeRobot 从选中的回合
导出派生数据集并重新计算统计量。训练时，LeRobot 从派生数据集读取状态和动作的
归一化统计。

~~~bash
CASE="$PWD/data/act/mujoco_outward_20261125/mujoco"
RUN=$(mktemp -d "$PWD/data/act_workflow.XXXXXXXX")
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1

python scripts/train_lerobot_policy.py train \
  --dataset-root "$CASE/lerobot_v3" --split train \
  --config configs/act_mujoco_train.json --mixed-precision bf16 \
  --out "$RUN/training"
~~~

配置执行 2,400 次优化更新，批大小为 8。ACT 每次观测预测 32 步动作。
Checkpoint 中默认执行前 6 步再重新预测。下一节的闭环配置执行 16 步。
添加 `--steps 2` 并使用新的输出目录，可短训检查训练链路。

| 训练输出目录下的路径 | 内容 |
| --- | --- |
| `training_data.json` | 源路径、所选回合、帧数、帧率和相机键 |
| `train_config.json` 与 `train_command.sh` | 生效的 LeRobot 配置和实际启动命令 |
| `train.log` 与 `train_metrics.csv` | 原始进程日志，以及损失、梯度范数、学习率和耗时记录 |
| `train/checkpoints/<step>/pretrained_model/` | 模型、策略配置和已拟合的输入输出处理器 |
| `artifacts.json` | 日志、配置及最终编号 checkpoint 的相对路径 |

## 3. 加载权重并执行留出回合

部署时保留完整的 `pretrained_model` 目录，包含两个 `policy_*processor.json`
文件及对应的 `.safetensors` 状态。相邻的 `training_state` 目录包含续训需要的
优化器和随机数状态。

仿真从采集清单读取物体起点、相机预设、操作员视角和采集频率。状态和动作各有八个
分量，依次为 `joint1.pos` 至 `joint7.pos`，以及 `gripper.pos`。仿真接收以
弧度表示的关节绝对目标，并根据记录的夹爪量程将开度弧度换算为开度比例。两路 RGB
的输入键是 `observation.images.front` 和 `observation.images.wrist`。
[仿真资产与采集](simulation.zh-CN.md)

~~~bash
BASELINE="$PWD/data/runs/act_train_rollout_20261125"
python scripts/eval_act_mujoco.py \
  --checkpoint "$BASELINE/train/checkpoints/002400/pretrained_model" \
  --collection "$CASE/collection.json" --episode 36 \
  --sim-root "$PWD/../litearm-vla-sim" \
  --arm-root /home/yd/wl/sim/mujoco_sim_system \
  --config configs/act_mujoco_rollout.json --device cuda \
  --out "$RUN/rollout_ep0036"
~~~

用 `--checkpoint "$RUN/training/train/checkpoints/last/pretrained_model"`
验收刚训练的权重。若夹爪资产或参考合同已经迁移，用 `--gripper-root` 和
`--reference-contract` 指定新位置。每次试验使用新的输出路径。用
`--execute-steps 6` 对比短执行窗口，其余参数沿用闭环配置。

评估入口每次重新预测都读取当前双摄画面和关节反馈。它执行所选动作，每步推进 40 个
MuJoCo 物理子步。闭环配置检查方块抬升、盘面接触和末尾 15 帧的漂移。方块放稳后，
夹爪张开且末端抬到 0.38 米时结束回合。输出包含 `result.json`、状态与动作轨迹
`act_rollout.npz` 和同步预览 `act_rollout.mp4`。轨迹同时记录反归一化后的
策略目标和限幅后实际送入仿真的动作。物理验收以 `result.json` 的 `success`
字段为准，文件也记录回合的停止原因。仿真时间与墙钟时间分别记录。

## 4. 查阅基线与复用工具

打开 `$BASELINE/artifacts.json` 可查到原始命令、训练数据统计、编号 checkpoint
和两个闭环回合的文件。原有日志包含 48 条训练指标。第 50 步记录的损失是 0.691，
第 2,400 步是 0.088。

| 回合 36 使用相同权重 | 实测结果 |
| --- | --- |
| 每执行 6 步重新预测 | 夹爪未夹到方块 |
| 每执行 16 步重新预测 | 方块抬升 72.9 mm，稳定落在距盘心 12.2 mm 处。放置并撤离用时 4.37 秒仿真时间 |

这组结果用于比较同一空间留出起点下的执行窗口。更换起点或策略时，保存对应的独立结果。

可复用入口验证了 CUDA 两步短训及 checkpoint 导出，也用 CUDA 复跑了留出回合 36。
复跑在 130 步内放稳方块并撤离，仿真耗时 4.33 秒。CPU 检查加载同一权重并执行了
两个控制步。

- 接入其他 LeRobot 策略时，将其训练 JSON 传给同一个 `train` 入口。核对相机键、动作维数和单位是否与源数据集和执行适配一致。
- 更换仿真场景时，保留模型及已保存的输入输出处理器接口，在新场景提供观测并执行目标。本指南中的 ACT 适配器使用带仿真操作员的原图。若使用遮罩数据训练，在策略预处理前应用相同的标定变换。 [遮罩指南](masking.zh-CN.md)
- 用 `metrics` 子命令提取其他 LeRobot 0.4.4 训练日志。CSV 在 `step_label` 保留 `2K` 之类的四舍五入标签，并在原日志有精确值时写入 `step`。

~~~bash
python scripts/train_lerobot_policy.py metrics \
  --log "$BASELINE/train.log" --out "$RUN/baseline_metrics.csv"
~~~
