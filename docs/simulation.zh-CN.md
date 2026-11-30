[English](simulation.md) | 简体中文

本指南用于运行 LiteArm 小红方块抓放脚本和遮挡配对渲染。采集器保留轨迹、相机录像与
按位置划分的训练和测试集，便于核验各个数据集。最后一节介绍用于收餐具的 MuJoCo
BUS TABLE 场景及其随机复位方式。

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

## 5. 复位并试跑 BUS TABLE 场景

在仓库根目录运行，激活已安装 `sim` 扩展的 Python 环境。准备 LiteArm 和 LiteGrip
的组合 MJCF，以及已转换的 SimReady 资产目录。该目录下每个物体都有一个
`manifest.json` 和相应的 OBJ 文件。

```bash
mkdir -p data
BUS_RUN=$(mktemp -d "$PWD/data/bus_table.XXXXXXXX")
BUS_ASSETS="$PWD/data/bus_table_scene_20261127_rim/assets"
python scripts/preview_bus_table_scene.py \
  --asset-root "$BUS_ASSETS" --seed 219 --out "$BUS_RUN/reset"
python scripts/run_bus_table_pilot.py \
  --asset-root "$BUS_ASSETS" --seed 219 --video --out "$BUS_RUN/pilot"
```

`scene_montage.png` 展示五个已配置机位。`preview.json` 记录 seed、通过筛选的 XY 和
偏航角、篮筐位姿、缩放后的尺寸和初始 `qpos`。相机约定沿用 MuJoCo 积木抓放场景：
`front` 是位于远侧桌沿上方的世界相机，图像上方向沿 -X；
`wrist` 装在 `grip_base_link` 上，采用积木场景的腕部相机局部位姿。
`top`、`side` 和 `close` 仍作为诊断视角。试跑输出 `summary.json`、
`trace.json`，加 `--video` 时每个录制机位输出一段 60 FPS 视频，默认是
`pilot_front.mp4` 和 `pilot_wrist.mp4`。用 `--camera front` 或逗号分隔的机位
子集可录制其他视角。用 `--object plate`、`--object bowl` 或 `--object mug`
可单独测试口沿抓取。若本地检出路径不同，用 `--robot-xml` 和 `--kinematics`
指向组合模型和可信的本地 IK 模块。

用 `scripts/convert_simready_usd.py` 和配置中固定版本的 `assets` 条目重新转换资产。
在仓库根目录使用安装了 `usd-core`、`trimesh` 和 `scipy` 的独立环境。
将 `SIMREADY_SOURCE` 指向本地的源资产根目录，其中包含场景配置列出的各个资产目录。

```bash
python3.10 -m venv "$HOME/.venvs/litearm-usd"
source "$HOME/.venvs/litearm-usd/bin/activate"
python -m pip install usd-core trimesh scipy
python scripts/convert_simready_usd.py --config configs/bus_table_scene.json \
  --source-root "$SIMREADY_SOURCE" --out "$BUS_RUN/converted_assets"
deactivate
```

在 `conversion.json` 核对源资产与工具版本，在各资产的 `manifest.json` 核对导出的网格。
重新激活 MuJoCo 环境后，在预览命令加 `--asset-root "$BUS_RUN/converted_assets"`
验证新资产。D00637 和碗分别保留源资产的 29 和 66 个碰撞分块。杯子保留可视网格，碰撞模型由杯底、
24 片杯壁和独立杯把组成，名义内口径为 48 mm。预览使用纯色材质。
[场景配置](../configs/bus_table_scene.json) · [D00637 源资产](https://huggingface.co/datasets/PalatialSim/palatial-nv-asset-library/blob/69a87329036cec0440403351c12230970c4e67d8/D00637/simready_usd/D00637.usd)

桌面世界坐标 Z = 0.140 m。固定网篮中心为 (0.318, 0.132) m，外轮廓为
269 × 217 mm，篮沿高 70 mm。盘、碗、杯开口朝上，勺面朝上。四件物品共用 Y 负侧
一片连续的中心采样区，X 为 0.185 至 0.429 m，Y 为 −0.280 至 −0.055 m。每个
seed 为物品抽取中心与偏航角，按占地从大到小摆放并检查旋转后的占地边界。物品之间
至少留 22 mm，桌边至少留 18 mm。单件最多尝试 32 个位置，整组最多尝试配置中的
256 次。

| 物品 | 缩放后尺寸（X × Y × Z，mm） | 偏航角（°） |
| --- | --- | --- |
| 双耳深碟（盘） | 127 × 89 × 54 | −44 至 −16 |
| 碗 | 76 × 76 × 37 | −38 至 22 |
| 杯 | 52 × 78 × 66 | −126 至 −96 |
| 勺 | 141 × 36 × 14 | −97 至 −67 |

每回合通过 `occlusion_masking.simulation.bus_table` 的
`sample_layout(config, assets["sizes_m"], seed)` 抽取布局，再调用
`reset_scene(model, data, config, layout)` 复位。复用 `build_scene_xml`
生成并编译的模型。保持复位关节与夹爪目标，等仿真稳定后再读取物体位姿和抓取目标。
随回合保留 seed 和通过筛选的位姿，训练、验证和闭环评测各使用独立的 seed 清单。
[场景实现](../src/occlusion_masking/simulation/bus_table.py)

控制文档说明抓取位姿、路线评分、运动曲线及三个试跑录像。[BUS TABLE 控制](bus-table-control.zh-CN.md)

失败分析与两次已丢弃的改进尝试见
[BUS TABLE 规划器失败经验](bus-table-planner-lessons.zh-CN.md)。

## 6. 采集 LeRobot v3 BUS TABLE 数据集

采集器按 30 Hz 写入 8 维契约状态和动作，以及 `wrist`、`front` 两路视频。
七个机械臂分量单位为弧度，夹爪分量为仿真直线行程，单位为米。布局规划器
在中心与偏航的候选池上做均衡选择，使 4 × 4 中心直方图和计划的每个前缀都能覆盖
采样区。

```bash
BUS_DATA=$(mktemp -d "$PWD/data/bus_table_lerobot.XXXXXXXX")
python scripts/plan_bus_table_layouts.py \
  --out "$BUS_DATA/layout_plan" --pool-size 20000 --count 1200
python scripts/collect_bus_table_sim.py \
  --plan "$BUS_DATA/layout_plan/layout_plan.json" \
  --out "$BUS_DATA/worker0" --repo-id local/litearm_bus_table_w0 \
  --workers 1 --worker-index 0 --deadline 13:00
python scripts/finalize_bus_table_collection.py \
  --root "$BUS_DATA" --repo-id local/litearm_bus_table \
  --plan "$BUS_DATA/layout_plan/layout_plan.json"
```

每个 worker 使用互不相同的 `--worker-index` 和同一份计划并行采集，各自在
`worker<n>/lerobot_v3` 写入一个 v3 分片。汇总脚本合并非空分片，回读验证原生数据集，
并写出 `initial_positions/initial_positions_overview.png`、计划阶段的
`layout_overview.png`、`layout_coverage.png`，记录全部接受与拒绝 seed 的
`collection.json`，以及 `lerobot_v3/meta/` 下的场景快照、回合目录和来源目录。
`--deadline` 按本地时间或 epoch 秒停止启动新回合，
`--episode-timeout-s` 限制单个 seed 的路径搜索时长。
