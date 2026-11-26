# Flash ALOHA 单臂遮罩复现：LiteArm + LiteGrip

2026-11-19 · Ubuntu 22.04.5 · Isaac Sim 6.1 / RTX 4060 · MuJoCo 3.15 · Python 3.10

论文原理、官方工程依赖和 LiteArm 上的复现入口见 [Flash ALOHA 详解与复现条件](FLASH_ALOHA_GUIDE.md)。

后续实验降低顶视相机并换为边长 24 mm 的红积木，在新机位测量 FK 遮罩的目标保留率并采集双路 LeRobot v3 数据。 [新机位和仿真采集报告](FLASH_ALOHA_SIM_COLLECTION.md)

## 结论

1. **遮罩机制已复现。** 上游 Flash ALOHA / ALOHA Lightning 的 `masking.yaml` 数据模型、FK 投影、分辨率无关缩放、训练/部署同函数与 checkpoint 契约都在 LiteArm 上跑通。17 项新增 CPU 测试和仿真标定上的 parity 检查全部通过；同一观测得到逐字节相同的遮罩，标定或策略变化会被契约拒绝。
2. **原版 `end_effector` 只在后站位覆盖较高。** 在 14 个场景、224 个状态、4 机位的配对渲染上，overhead 操作员覆盖率按站位为 rear **81.0%**、left **36.4%**、right **13.3%**、lean **5.3%**。后站位覆盖 81% 的代价是 overhead 里的目标、夹爪像素被全部遮掉、放置盘只剩 59.2%；双视角任务可用率仍为 **100%**，因为 wrist 视角保留了目标和夹爪。
3. **固定站位标定不能外推。** 按后站位标定后的矩形在标定集上覆盖 **95.0%**（最差帧 90.6%），在留出后站位为 **96.0%**，同时保留目标、夹爪和放置盘（100% / 100% / 99.8%）；但在 left/right/lean 三个留出站位覆盖为 **0%**。这直接复现了上游“一套物理 setup 一份标定”的前提，也重复了多场景报告的结论：站位变化需要重新标定或改机位。
4. **wrist 视角是本单臂 rig 的主要剩余差异。** 单臂配置没有 `other` arm，上游 `end_effector` 跳过所有 wrist 操作；本 rig 的 wrist 相机有 **18.4%** 人体像素，遮罩只能把 overhead+wrist 的残余人体像素从 **12.74%** 降到 **11.06%**。把 wrist 整路置零可降到 **1.85%**，但 overhead 看不到目标，双视角任务可用率降到 **0%**。接触区不能靠遮罩恢复。
5. **合成机制实验复现了论文 Table I 的方向。** `mask_full` 0.973 > `mask_hand_band` 0.867 > 背景修复 0.567 > 原图 0.197；但这是受控 2D 诊断，不是 ACT 或实机成功率。
6. **未复现的部分**：ACT 训练、双臂交叉遮罩、真实手柄几何、实机闭环、test-time smoothing。原因和边界见第 8 节。

![配对渲染上的遮罩、训练输入与部署输入](../../../../occlusion-masking/isaac/outputs/flash_aloha_repro_20261119/analysis/figures/mask_gallery.png)

## 1. 复现范围

上游实现见 [Flash ALOHA 论文](https://arxiv.org/abs/2611.21919) 与仓库 `docs/image_preprocessing.md`、`src/utils/masking.py`、`src/config/masking_config.py`、`calibration/masking/masking.yaml`、`src/utils/masking_calibration.py`。本轮复现的是**图像空间遮罩**这条链路，不是整篇系统：

| 上游组件 | 本轮处理 |
|---|---|
| `masking.yaml` 的 calibration + strategies | 复现，新增 LiteArm 标定与 `masking.tuned.yaml` |
| `project` / `region` / `blank` / `zero: proprioception` | 复现 |
| FK 只取 link 平移、使用 arm base 轴 | 复现；另做 `full_pose=True` 消融 |
| 内参按标定分辨率缩放 | 复现；480×360 与 240×180 的 mask IoU 0.994 |
| 训练/部署共用 `Masker` | 复现，并由 parity 脚本逐帧检查 |
| checkpoint 契约（策略 + 标定摘要） | 复现；篡改摘要会被拒绝 |
| `end_effector` / `moving_block` / `arm_cameras` / `prioproceptive` / `overhead_left_90px` / `left_right_overhead` | 复现；`end_effector_*_arm_cameras` 是本轮组合 |
| ACT 训练、双臂 `arm: other`、test-time smoothing、实机 | 不在本轮范围 |

上游 `project` 的语义是：角点是米制坐标，位于某个 link 的局部坐标系，但使用该臂 base 的轴向；overhead 相机经 `T_cam_base` 投影，wrist 相机经 `inv(T_base_ee @ T_ee_camera)` 投影；点落在相机后方的被夹到 1 cm 前，整数像素裁剪到 ±3000。角点按 float32→float64 解释，`mirror_y` 取反 y。本轮逐项对齐。

**LiteArm 适配的三处改动：**

1. 上游用 URDF + PyKDL；LiteArm 资产只有 `litearm7_gripper.xml`，所以配置键改为 `model`，用 MuJoCo 在同一份 MJCF 上做 FK。`links` 仍声明 `base_link` / `Link6` / `grip_base_link`。
2. 上游矩形是在 ARX 臂 base 轴上写的。LiteArm 的臂沿 `+X` 接近工作区，因此把 0.45×0.75 m 矩形旋转 90°，长轴沿 `-X`（夹爪后方、朝底座）。未旋转的字面移植作为负对照 `end_effector_literal`。
3. 单臂 setup 只有一个 arm；上游对 `arm: other` 的操作在找不到唯一“另一条臂”时跳过。因此原版 `end_effector` 在本 rig 上只遮 overhead，不遮 wrist。这是上游代码在单臂配置下的行为，不是遗漏。

配置与标定见 [masking.yaml](../../../../occlusion-masking/configs/flash_aloha_litearm/masking.yaml)、[masking.tuned.yaml](../../../../occlusion-masking/configs/flash_aloha_litearm/masking.tuned.yaml)、[calibration_report.json](../../../../occlusion-masking/configs/flash_aloha_litearm/calibration_report.json)。

## 2. 标定与相机

机位与上游一致：一路顶视 + 一路腕部。顶视使用宽视场的 `flash_overhead`；腕部使用 USD 原始 `cam_wrist`，另渲染 `wrist_forward` 作对照，`front_high` 只作外部参考，不参与 Flash ALOHA 策略。渲染为 480×360，14 个场景、224 个状态、每状态有/无人两张图，共 **896 对**画面。

| 相机 | 位置 / 安装 | 视场 | 角色 |
|---|---|---|---|
| `flash_overhead` | `(0.31, 0.00, 1.10)`，目标 `(0.31, -0.04, 0.16)` | 45° | 上游 `overhead` |
| `flash_wrist` | 原 USD 腕部，装在 `grip_base_link` | 60° | 上游 `wrist` |
| `flash_wrist_forward` | 夹爪前方 `(0.039, -0.064, 0.065)` | 60.4° | 机位对照 |
| `front_high` | `(0.70, -0.21, 0.92)` | 27.6° | 外部参考 |

标定由 [calibrate_flash_aloha.py](../../../../occlusion-masking/isaac/calibrate_flash_aloha.py) 从渲染元数据和 manifest 生成：内参取 `render_metadata.json`，`base_in_overhead` 取 `inv(T_world_camera)`，`camera_on_end_effector` 取 `inv(T_world_ee) @ T_world_camera`。在 224 帧上复核：

| 检查 | 最大误差 |
|---|---:|
| MuJoCo FK 与渲染记录的夹爪位姿（平移） | 2.08 mm |
| MuJoCo FK 与渲染记录的夹爪位姿（旋转） | 0.376° |
| 固定外参预测的 wrist 相机位姿（平移） | 3.4×10⁻⁸ m |
| 固定外参预测的 wrist 相机位姿（旋转） | 0.056° |

**顶视看不到目标。** 在 480×360 下，`flash_overhead` 的无人参考目标像素均值只有 **6.2 px**（P95 38），因为方块在多数阶段位于夹爪正下方；wrist 的目标像素均值 **19,376 px**。这与多场景报告“overhead 172/176 个状态的无人目标不足 80 像素”的结论一致，也决定了下文的双视角判读：顶视负责画面/机械臂，wrist 负责接触区。

![各策略的操作员覆盖与被遮面积](../../../../occlusion-masking/isaac/outputs/flash_aloha_repro_20261119/analysis/figures/mask_coverage.png)

## 3. 遮罩质量

判定口径与多场景报告一致：以同状态无人渲染的语义像素为分母，`operator_coverage` 是操作员人体像素被遮掉的比例；`*_visible_ratio` 是目标/夹爪/放置盘在遮罩后仍可见的比例。差异消除率是遮罩后 operator/clean 的 RGB MAE 相对原图 MAE 的下降比例。下表为 176 个留出状态、overhead 机位：

| 策略 | 操作员覆盖 | 遮罩面积 | 目标可见 | 夹爪可见 | 放置盘可见 | 差值消除 |
|---|---:|---:|---:|---:|---:|---:|
| `none` | 0.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| `end_effector`（原版矩形） | **0.537** | 0.398 | 0.000 | 0.000 | 0.545 | **0.649** |
| `end_effector_tuned`（后站位标定） | 0.524 | **0.282** | 1.000 | 1.000 | 0.999 | 0.486 |
| `end_effector_centered` | **0.631** | 0.375 | 0.000 | 0.000 | 0.022 | 0.665 |
| `end_effector_literal` | 0.167 | 0.206 | 0.000 | 0.000 | 0.207 | 0.237 |
| `moving_block` | 0.191 | 0.250 | 1.000 | 1.000 | 1.000 | 0.132 |
| `oracle`（人体真值） | 1.000 | 0.071 | 0.813 | 0.851 | 0.842 | 0.602 |

`end_effector` 和 `centered` 的覆盖更高，但把 overhead 的目标和夹爪全部遮掉；`tuned` 用略低的覆盖换来目标/夹爪/放置盘基本完整。`literal` 说明直接把 ARX base 轴上的角点搬到 LiteArm 会遮错位置。`moving_block` 的“前方墙”在 LiteArm 几何下对 overhead 操作员只覆盖 19.1%；它在 wrist 上遮住 52.1% 的画面，但目标/夹爪/放置盘只剩 47.8% / 48.7% / 43.7%，不能作为可用替代。

wrist 视角没有被这些策略遮罩：人体像素均值 **18.41%**，目标/夹爪/放置盘可见率均为 1.000。用人体真值遮罩时，wrist 的目标、夹爪也只剩 **0.841 / 0.822**，放置盘 0.994——这是接触区真实被手挡住的像素，是遮罩的上限，不是遮罩的误差。

### 3.1 站位外推

同一策略按站位拆分（留出集，overhead）：

| 站位 | 帧数 | 原版覆盖 | 原版 ≥80% 帧 | 标定版覆盖 | 标定版 ≥80% 帧 | 标定版目标/夹爪/盘 |
|---|---:|---:|---:|---:|---:|---|
| rear | 96 | 0.810 | 42.7% | **0.960** | **100%** | 1.000 / 1.000 / 0.998 |
| left | 32 | 0.364 | 0% | **0.000** | 0% | 1.000 / 1.000 / 1.000 |
| right | 32 | 0.133 | 0% | **0.000** | 0% | 1.000 / 1.000 / 1.000 |
| lean | 16 | 0.053 | 0% | **0.000** | 0% | 1.000 / 1.000 / 1.000 |

标定后的矩形在留出后站位 100% 的帧达到 80% 以上覆盖（最差帧 92.5%；标定集最差帧 90.6%）；离开后站位后，人的手/前臂从侧面进入画面，矩形仍停在“夹爪后方”的固定区域，因此覆盖为 0。原版矩形在侧面能碰到一部分，是因为它更大、更偏，但代价是遮住任务区。结论不是“某个矩形更好”，而是**同一固定几何不能覆盖多个站位**；这与多场景报告“机位/站位是第一杠杆”的结论一致。

![按站位的操作员覆盖](../../../../occlusion-masking/isaac/outputs/flash_aloha_repro_20261119/analysis/figures/pose_coverage.png)

### 3.2 标定（离线调参）

上游提供 `scripts/setup/tune_masking.py` 在录制 episode 上交互调整多边形。本轮用无头等价物 [tune_flash_aloha.py](../../../../occlusion-masking/scripts/tune_flash_aloha.py) 在**只含后站位**的 `cal_rear` 上扫描：

- 3,360 个候选（前缘、后缘、横向半宽/中心、平面高度）；
- 约束：目标与放置盘的最差帧可见率 ≥95%；夹爪不设约束，因为上游顶视遮罩本来就会遮住夹爪后方；
- 选择：约束内最大化平均操作员覆盖，再取遮罩面积更小者。

结果 **618 个可行候选**，选中角点 `x∈[-0.4, -0.02]`、`y∈[-0.20, 0.40]`、`z=+0.10`（相对 Link6），在标定集上覆盖 **0.950**（最差 0.906）、遮罩面积 **28.8%**、目标/夹爪 1.000、放置盘 0.999。注意平面在腕部上方 0.1 m，而不是上游的“下方 0.1 m”：本 rig 的操作员前臂在腕部上方，标定把这个符号也一并调了。

把 `cal_rear`/`cal_left`/`cal_right` 三个站位一起放进目标函数重跑，选中的角点**完全相同**，但平均覆盖只有 0.317——优化器仍偏向覆盖量最大的后站位，侧面站位的覆盖无法用一个矩形同时抬高。两种标定的元数据都保留在 [tuning_rear.json](../../../../occlusion-masking/isaac/outputs/flash_aloha_repro_20261119/tuning_rear.json) 和 [tuning_all_cal.json](../../../../occlusion-masking/isaac/outputs/flash_aloha_repro_20261119/tuning_all_cal.json)。

![调参的覆盖/面积与覆盖/任务保留权衡](../../../../occlusion-masking/isaac/outputs/flash_aloha_repro_20261119/analysis/figures/tuning_pareto.png)

### 3.3 完整位姿消融

上游只取 link 平移。把 link 旋转也纳入投影（`full_pose=True`）会随腕部转动矩形，结果（留出集，overhead）：

| 站位 | 平移版覆盖 | 平移版盘/夹爪 | 完整位姿覆盖 | 完整位姿盘/夹爪 |
|---|---:|---:|---:|---:|
| rear | 0.959 | 0.998 / 1.000 | 0.000 | 0.571 / 0.629 |
| left | 0.000 | 1.000 / 1.000 | **0.739** | 0.533 / 0.514 |
| right | 0.000 | 1.000 / 1.000 | **0.594** | 0.414 / 0.483 |
| lean | 0.000 | 1.000 / 1.000 | **0.710** | 0.476 / 0.560 |

完整位姿能把侧面站位“转”进遮罩，但仍会在后站位失效，并把约一半任务像素一起遮掉。它没有解决“一个多边形覆盖所有站位”的问题，只是把失效站位换了个位置。上游选择平移版是与其固定手柄/固定站位匹配的；本项目继续把完整位姿作为可选消融，不作为默认。

### 3.4 双视角任务可用性

按多场景报告的阈值（目标 ≥80 px、夹爪 ≥120 px、放置盘 ≥150 px，保留率 ≥80%），在 overhead+wrist 两路上统计：

| 策略 | 单视角看全所需部件 | 逐部件任一视角可见 | 残余人体像素（两路均值） |
|---|---:|---:|---:|
| `none` | 1.000 | 1.000 | 0.1274 |
| `end_effector` | **1.000** | **1.000** | 0.1106 |
| `end_effector_tuned` | **1.000** | **1.000** | 0.1119 |
| `end_effector_and_arm_cameras` | 0.000 | 0.000 | 0.0185 |
| `arm_cameras` | 0.011 | 0.011 | 0.0353 |
| `oracle` | 0.580 | 0.676 | 0.0000 |

`end_effector` 在 overhead 里遮掉目标和夹爪，但 wrist 仍能单独看全所有必需部件，所以双视角可用率保持 100%。把 wrist 整路置零可以几乎消除人体残余（1.85%），但 overhead 看不到目标，任务可用率降到 0；这是“遮挡 vs 信息”的直接交换。人体真值遮罩的上限也只有 0.580/0.676，因为手确实挡住了接触区——再次说明遮罩不能恢复被挡像素。

![遮罩后的双视角任务可用性](../../../../occlusion-masking/isaac/outputs/flash_aloha_repro_20261119/analysis/figures/multi_view.png)

![各策略保留的任务像素](../../../../occlusion-masking/isaac/outputs/flash_aloha_repro_20261119/analysis/figures/task_preservation.png)

## 4. 训练/部署契约

`FlashAlohaMasker` 在训练和部署两侧调用同一份配置、同一组内参缩放和同一 FK；每个观测的遮罩只由该观测的 qpos 决定。Checkpoint 保存 `contract()` 的策略、操作、完整位姿标志和标定文件摘要，部署侧重建后必须逐项相等。[parity.json](../../../../occlusion-masking/isaac/outputs/flash_aloha_repro_20261119/evidence/parity.json) 在 3 个真实状态上验证：

| 检查 | 结果 |
|---|---|
| 同一观测两次调用得到相同遮罩 | 通过 |
| 输入图像与 qpos 未被修改 | 通过 |
| 有人图/无人图使用同一遮罩 | 通过 |
| 遮罩像素在两侧都为 0 | 通过 |
| 480×360 与 240×180 遮罩上采样 IoU | **0.994** |
| 契约摘要 | `5775c83a…3ed0` |
| 篡改摘要被拒绝 | 通过 |
| `prioproceptive` 置零 qpos | 通过 |
| `arm_cameras` 置零 wrist | 通过 |
| qpos 改变会改变遮罩 | 通过 |

新增 17 项测试覆盖配置校验、单臂 `other` 跳过、分辨率无关、投影落点、训练/部署一致、契约稳定性、篡改拒绝和完整位姿消融；全量 CPU 套件 **57 passed**。

## 5. 合成策略机制实验

为复现论文 Table I 的**方向**（遮罩 > 原图，修复不如遮罩），在仓库原有的受控 2D 单臂诊断上重跑 4 个条件。映射关系：`mask_hand_band` = 跟随末端的 hand+前臂带，是上游顶视腕部矩形的 2D 类比；`mask_full` 再加固定躯干边条，对应上游 `left_right_overhead`；`inpaint_bg` 是背景参考修复。该场景刻意让操作员侧与目标侧相关，策略会学“看采集员”的捷径。

| 条件 | 无人部署成功 | 有人训练分布 | Gap | 操作员注意力 |
|---|---:|---:|---:|---:|
| `raw` | 0.197 | 1.000 | +0.803 | 0.331 |
| `mask_hand_band` | **0.867** | 0.973 | +0.107 | 0.223 |
| `mask_full` | **0.973** | 0.973 | +0.000 | 0.092 |
| `inpaint_bg` | 0.567 | 0.000 | −0.567 | 0.465 |

方向与论文一致：解析遮罩最好，修复次之，原图最差；加固定边条补上“机械臂外的人”后，训练/部署差距归零。论文报告的电池插入整任务为遮罩 85%、原图 75%、修复 65%（[Table I](https://arxiv.org/html/2611.21919v1)），本表的绝对数值不可与 ACT/实机直接比较，只能说明机制在本仓库的诊断场景里重现。

![合成诊断的成功率](../../../../occlusion-masking/isaac/outputs/flash_aloha_repro_20261119/policy/policy_diagnostic.png)

## 6. 与多场景遮挡报告的关系

| 多场景报告的结论 | 本轮 Flash ALOHA 复现的对应结果 |
|---|---|
| 机位/站位是第一杠杆；overhead 看不到目标 | `flash_overhead` 目标均值 6.2 px；双视角任务由 wrist 承担 |
| 左右对侧外部机位通过率最高 | 本轮不用外部机位，改用上游 overhead+wrist；后站位可工作，侧站位需重新标定 |
| 背光下阴影仍留在轮廓外 | 本轮未改灯光；遮罩只处理几何，不处理阴影（上游同样保留投影/反射） |
| 遮罩不能恢复接触区 | `oracle` 也只剩 0.58/0.68 的双视角可用率；wrist 目标/夹爪上限 0.84/0.82 |
| 训练/部署必须对称 | parity 与契约检查全部通过；blank wrist 虽对齐却丢失任务信息 |

新增的可操作结论是：**Flash ALOHA 的遮罩是“固定 setup + 固定站位”的工程契约，不是跨站位的通用分割器。** 迁移到 LiteArm 时，(a) 必须重标定矩形（含平面高度符号），(b) 必须确认 wrist 相机是否看到人体，(c) 站位变化时应重新标定或换机位，而不是期待一个多边形自动适应。

## 7. 复现

```bash
cd /home/yd/wl/VLA/occlusion-masking
set -euo pipefail
runtime=/home/yd/miniconda3/envs/vla_test/bin/python
out=isaac/outputs/flash_aloha_repro_20261119
mkdir -p "$out"

# 1. 配对渲染：14 场景 × 16 状态 × 4 机位 × 有/无人
/home/yd/isaacsim/python.sh --no-ros-env isaac/render_occlusion_matrix.py \
  --config configs/flash_aloha_repro.json --out "$out/raw" > "$out/render.log" 2>&1

# 2. 从渲染元数据写 Flash ALOHA 标定
"$runtime" isaac/calibrate_flash_aloha.py --render "$out/raw" \
  --out configs/flash_aloha_litearm \
  --model /home/yd/wl/VLA/litearm-vla-sim/isaac_usd/mjcf/litearm7_gripper.xml

# 3. 只在后站位标定集上调矩形，写 masking.tuned.yaml
PYTHONPATH="$PWD/src:$PWD/scripts" "$runtime" scripts/tune_flash_aloha.py \
  --render "$out/raw" --config configs/flash_aloha_litearm/masking.yaml \
  --out configs/flash_aloha_litearm/masking.tuned.yaml \
  --cases cal_rear --report "$out/tuning_rear.json"

# 4. 遮罩质量、图与逐帧 CSV
PYTHONPATH="$PWD/src" "$runtime" isaac/analyze_flash_aloha.py \
  --render "$out/raw" --config configs/flash_aloha_litearm/masking.tuned.yaml \
  --out "$out/analysis" --save-masks

# 5. 训练/部署契约
PYTHONPATH="$PWD/src" "$runtime" isaac/verify_flash_aloha_parity.py \
  --render "$out/raw" --config configs/flash_aloha_litearm/masking.tuned.yaml \
  --out "$out/evidence/parity.json"

# 6. 平移 vs 完整位姿消融
PYTHONPATH="$PWD/src" "$runtime" isaac/compare_flash_aloha_projection.py \
  --render "$out/raw" --config configs/flash_aloha_litearm/masking.tuned.yaml \
  --out "$out/analysis/full_pose_ablation.csv"

# 7. 合成策略机制实验（约 2 分钟）
PYTHONPATH="$PWD/src" "$runtime" scripts/run_flash_aloha_policy.py --out "$out/policy"

# 8. 测试
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$runtime" -m pytest -q -p no:cacheprovider
```

| 证据 | 可复核内容 |
|---|---|
| [render.log](../../../../occlusion-masking/isaac/outputs/flash_aloha_repro_20261119/render.log) · [completion.json](../../../../occlusion-masking/isaac/outputs/flash_aloha_repro_20261119/raw/completion.json) | 14 场景、224 状态、896 对渲染与耗时。 |
| [render_metadata.json](../../../../occlusion-masking/isaac/outputs/flash_aloha_repro_20261119/raw/render_metadata.json) · [cal_rear/manifest.json](../../../../occlusion-masking/isaac/outputs/flash_aloha_repro_20261119/raw/cal_rear/manifest.json) | 内参、逐帧关节、相机位姿、语义计数；同目录 `frame_NNNN/` 为原始画面。 |
| [calibration_report.json](../../../../occlusion-masking/configs/flash_aloha_litearm/calibration_report.json) | FK 与固定外参的逐帧最大误差。 |
| [tuning_rear.json](../../../../occlusion-masking/isaac/outputs/flash_aloha_repro_20261119/tuning_rear.json) · [tuning_rear.csv](../../../../occlusion-masking/isaac/outputs/flash_aloha_repro_20261119/tuning_rear.csv) | 3,360 个候选、约束、选中角点与逐候选指标。 |
| [frame_metrics.csv](../../../../occlusion-masking/isaac/outputs/flash_aloha_repro_20261119/analysis/frame_metrics.csv) · [strategy_camera.csv](../../../../occlusion-masking/isaac/outputs/flash_aloha_repro_20261119/analysis/strategy_camera.csv) | 逐帧、逐策略、逐机位的覆盖/任务保留/差异消除。 |
| [multiview.csv](../../../../occlusion-masking/isaac/outputs/flash_aloha_repro_20261119/analysis/multiview.csv) · [summary.json](../../../../occlusion-masking/isaac/outputs/flash_aloha_repro_20261119/analysis/summary.json) | 双视角可用率与汇总。 |
| [parity.json](../../../../occlusion-masking/isaac/outputs/flash_aloha_repro_20261119/evidence/parity.json) | 训练/部署一致性、分辨率无关、契约拒错。 |
| [full_pose_ablation.csv](../../../../occlusion-masking/isaac/outputs/flash_aloha_repro_20261119/analysis/full_pose_ablation.csv) | 平移 vs 完整位姿的逐站位结果。 |
| [flash_aloha_policy.json](../../../../occlusion-masking/isaac/outputs/flash_aloha_repro_20261119/policy/flash_aloha_policy.json) · [policy.log](../../../../occlusion-masking/isaac/outputs/flash_aloha_repro_20261119/policy.log) | 4 个合成条件的成功率、Gap 与注意力。 |

## 8. 局限

- **人体是程序化代理，不是真人**；手指、肘部、躯干是几何体，未建模布料、软组织、自动曝光和真实手柄。wrist 视角的 18.4% 人体像素与本项目的手部几何强相关；上游真实手柄可能让手落在相机后方。
- **只复现了单臂、单站位标定**；双臂的 `arm: other`、左右交叉 wrist 遮罩、真实 ARX 标定未在本轮验证。
- **没有训练 ACT/π0.5，也没有实机**；第 5 节是 2D 机制诊断，不能外推为论文的 50 demo、80%+ 成功率。
- **顶视机位是宽视场**，目标只有 6.2 px；这既是对 LiteArm 任务布局的如实反映，也意味着本轮的双视角结论依赖 wrist。换更近的顶视会改变像素预算，需要重新标定。
- **未复现光照/阴影对齐**。遮罩只把人体像素置零；背光下的投影、反射和阴影仍留在轮廓外，这与多场景报告第 3 节一致。
- **未比较 SAM 2/ProPainter**。本轮是解析遮罩的复现；修复基线只在合成诊断里用背景参考修复作代表。

## 9. 参考

- Flash ALOHA / ALOHA Lightning, arXiv:2611.21919 — FK 几何遮罩 + 训练/部署对称 + test-time smoothing
- [Flash ALOHA 代码与遮罩文档](https://github.com/JohnYao93/flash-aloha/blob/main/docs/image_preprocessing.md)
- [多场景遮挡测试](../../../../occlusion-masking/MULTISCENE_OCCLUSION_REPORT.md)；[后站位与训推一致性](../../../../occlusion-masking/isaac/REAR_LAYOUT_REPORT.md)
- [LiteArm + LiteGrip USD 资产](../../../../litearm-vla-sim/isaac_usd/README.md)
- KineDex, arXiv:2505.01974；HALO（Lingbot-ALOHA）处理链
