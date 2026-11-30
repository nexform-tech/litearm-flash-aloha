[English](bus-table-dataset-management.md) | 简体中文

本指南供 LiteArm MuJoCo Bus Table 数据采集人员盘点、检查和扩展示范数据。按下文可
复查哪些布局已经尝试、每个成功回合包含什么，以及下一批优先补哪些位置和方向组合。

## 1. 查看当前发布集

当前本地发布集位于 `data/bus_table_mujoco_merged_20261129.sZoGHXE4/`，由三批
兼容的成功示范合并而成。

| 数据项 | 已验证结果 |
| --- | --- |
| 原生 LeRobot v3.0 | 220 回合、147,397 帧，`front` 和 `wrist` 均为 640 × 480、30 FPS |
| 训练区 | 179 回合、120,218 帧，回合区间 `0:179` |
| 空间留出区 | 41 回合、27,179 帧，回合区间 `179:220` |
| 成功示范来源 | 参考集 120、试采 4、批量采集 96 |
| 历史候选结果 | 1,200 个不同 seed，220 个收录，713 个达到规划预算提前结束，267 个其他拒收，待试 0 个 |
| 回合标识 | 发布集包含 220 个唯一 seed 和 220 个唯一布局 ID |

原候选计划已全部处理，下一批从新候选开始。达到规划预算表示该次搜索在对应设置下
触及上限，布局的物理可行性仍待确认。

### 方向审计结果

下表使用 220 个成功回合的初始状态。前视角度由资产参考方向经记录的前视相机投影
得到，最后一列取每回合最后一个稳定阶段的采样点。

| 物体 | 配置的初始世界 yaw | 实测初始世界 yaw | 初始前视方向 | 停稳时世界 yaw |
| --- | ---: | ---: | ---: | ---: |
| 勺子 | −97° 至 −67° | −97.0° 至 −67.0° | 长轴 −22.3° 至 +6.9° | −9.5° 至 +2.2° |
| 双耳深碟 | −44° 至 −16° | −44.0° 至 −16.5° | 双耳轴 −72.8° 至 −44.2° | −2.0° 至 +0.9° |
| 碗 | −38° 至 +22° | −38.0° 至 +21.9° | 俯视近圆形 | −0.1° 至 +1.8° |
| 杯子 | −126° 至 −96° | −126.0° 至 −96.0° | 指向杯把 −83.4° 至 −51.8° | −94.8° 至 −88.4° |

- 220 个勺子样本中有 174 个的前视主轴距水平不超过 15°。220 个深碟的双耳轴均沿右上至左下的斜线。
- 四种物体的初始位置各自覆盖全部 16 个 XY 网格。勺子在 48 个曾尝试的 XY × yaw 组合格中成功覆盖 38 个，深碟覆盖已尝试的全部 32 个组合格，但这些格子仍处于较窄的方向范围。选择新布局前查看每格的计数。
- 41 个留出回合覆盖空间格 `11`，其 yaw 范围与训练区接近。要衡量对新朝向的泛化，需要建立单独的方向留出组。
- 控制器的篮内标称释放 yaw 对深碟、碗和勺子都是 0°，杯子为 −90°。表中停稳范围反映释放目标和物理稳定过程的共同结果。

打开 `inventory/orientation_examples.png` 可看勺子和深碟角度极值对应的首帧。
图中线段由投影得到，叠加在已解码的 `front` 原始帧上。

### 坐标与证据

- 世界坐标用米，使用 MuJoCo `wxyz` 四元数保存原始姿态。由旋转的 Z-Y-X 分解得到以度为单位的 roll、pitch、yaw。比较完整三维姿态时使用四元数。
- 图像以左上角为像素原点，X 向右、Y 向下。无向轴使用 `[-90°, 90°)`，0° 为水平。有向角使用 `[-180°, 180°)` 并保留勺柄或杯把的方向。跨角度边界时使用最短覆盖弧。
- 勺子和双耳深碟的图像轴由局部 X 轴上的两个采样点投影得到。杯把方向从杯口中心沿局部 −Y 指向杯把。近圆形碗保留世界 yaw，图像朝向字段填 `null`。
- 投影中心、深度和是否入框来自相机与该采样点的仿真姿态。判断遮挡和抓取特征是否可见时，查看原视频或单独生成的遮挡掩膜。

## 2. 找到并查询回合特征

| 运行目录下的产物 | 用途 |
| --- | --- |
| `lerobot_v3/` | 原生训练数据、`meta/bus_table_scene.json` 场景快照、`meta/bus_table_episodes.jsonl` 逐回合目录，以及 `meta/bus_table_sources.json` 来源目录。轨迹保留在 `worker*/traces`，由目录文件引用。 |
| `inventory/inventory_manifest.json` | 清单版本、场景和采样器 ID、输入哈希、状态和动作单位、数量与重复布局诊断 |
| `inventory/episodes.jsonl` | 每回合一条，含来源、seed、布局 ID、划分、合并后的帧范围、视频偏移量、控制、规划、阶段与运动统计 |
| `inventory/episode_objects.parquet` | 每回合每物体一条，含四个时点的实测位姿与相机投影、抓取顺位、抬升高度和篮筐内坐标 |
| `inventory/attempts.parquet` | 候选标识、布局、运行批次、划分、结果、失败阶段和原因、规划预算、耗时和成功回合关联 |
| `inventory/coverage.json` | 按物体与划分汇总方向、XY 与 XY × yaw 覆盖、尝试与成功计数、抓取顺序和运动范围 |
| `inventory/orientation_examples.png` | 勺子与双耳深碟的首帧投影例图 |
| `inventory/inputs/<source run>/` | 每批来源清单与布局计划的独立快照 |

逐回合的 `split` 以 `meta/bus_table_episodes.jsonl` 为准。留出的空间格可能在各
worker 分片间与训练回合交错，因此划分不连续时，汇总脚本向 `meta/info.json` 写入
`{"all": "0:N"}`；每个划分都构成连续区块时，写入原生的 `train` 与 `test` 区间。
采集器按“观测先于动作”记录：`observation.state` 是执行该帧 `action` 之前的状态，
与积木采集器和 `sample_trajectory` 的约定一致。

物体位姿取自四个时点 `initial`、`close_end`、`open_start` 和
`settled_sample`，每个时点的帧号以当前回合为起点。`close_phase_frames`、
`open_phase_frames` 和 `dataset_frame_range` 为左闭右开区间。
`open_start` 是首次观测到开始张开的帧。对于有详细记录的 96 个批量回合，
`source_placement` 还保留控制器记录的实际释放姿态和最终稳定姿态。

逐回合记录包括抓取顺序和证据来源、轨迹阶段、路径长度、采样速度、各轴的状态和
动作范围及两者差值的 RMS，以及顺序为右指垫、左指垫的接触力，单位 N。七个关节
单位为 rad，夹爪为仿真滑移行程，单位 m。速度统计来自 30 Hz 轨迹采样。本批控制器
按 1 ms 仿真步执行自身的指令检查。

规划字段保留可取得的路线排名、可行路线数、IK 前缀数、物理预演数、规划 CPU 时间、
预算、每个物体的接近与搬运曲线、腕部翻转、所选落点和事件。早期 124 个回合的抓取
顺序和位姿由轨迹恢复。源数据缺少的规划及事件字段保留 `null`。

在仓库根目录激活已安装 `sim` 和 `lerobot` 扩展的 Python 3.10 环境，再运行下列命令。

```bash
RUN="$PWD/data/bus_table_mujoco_merged_20261129.sZoGHXE4"
python scripts/build_bus_table_inventory.py --run "$RUN" \
  --out "$RUN/inventory_recheck"

python - "$RUN/inventory" <<'PY'
from pathlib import Path
import json
import sys
import pyarrow.parquet as pq

root = Path(sys.argv[1])
table = pq.read_table(root / "episode_objects.parquet",
    columns=["episode_index", "seed", "object", "split",
             "initial_yaw_world_deg", "initial_front_axis_deg"])
spoons = [row for row in table.to_pylist() if row["object"] == "spoon"]
print("Spoons at most 15 degrees from horizontal",
      sum(abs(row["initial_front_axis_deg"]) <= 15 for row in spoons))
report = json.loads((root / "coverage.json").read_text())
counts = report["all"]["items"]["spoon"]["initial_xy_yaw_counts"]
print("Spoon XY-and-yaw cells", counts["accepted_nonempty_cells"],
      "accepted out of", counts["attempted_nonempty_cells"], "attempted")
PY
```

每次重建指定新的输出目录。工具使用归档的场景快照和来源清单。资产或机器人路径
变化时传入 `--asset-root` 和 `--robot-xml`。单次采集的配置快照保存在原生数据集
外时传入 `--config`。迁移后按清单中的原始顺序，给 `inventory/inputs/` 下的每份
清单传一个 `--source-collection`，并保留同目录的 `layout_plan.json`。
已有的清单表可直接读取。

## 3. 管理版本、状态和覆盖率

1. 对每个发布集分配固定的发布 ID，归档原生数据、清单、验证报告、回合特征和方向证据。每次发布写入独立目录，训练配置记录当前使用的发布路径。
2. 分别标记场景观测版本和采样器版本。`scene_id` 纳入物理设置、相机、机器人和餐具资产指纹、场景构建器、FPS 和分辨率。`sampler_id` 还纳入复位区域和初始方向配置。每批运行另记控制器和规划器版本及预算。连续调整采样器时，按实验生成清单快照，使每份统计都对应一套已知的方向设置。
3. 每个候选记录 seed、采样器版本、`layout_id` 和来源计划。布局 ID 对场景和四件物体的复位 XY/yaw 做哈希，位置精度为 1 μm，角度精度为 0.000001°。启动前用台账比较 seed 和布局。成功布局保持唯一。主动复跑已失败布局时，新建尝试记录并关联原结果。
4. 运行期间跟踪 `pending`、`running`、`physics_passed`、`encoding`、`accepted`。保存 `fast_failed` 和 `rejected` 的阶段、原因及规划预算。四件物品在篮内停稳、两路视频和向量通过回读后，将回合计入原生数据集的成功数。聚合分片时沿用实际留出划分。
5. 按目标 yaw 桶、XY × yaw 组合格、抓取顺序、落点比较尝试与成功数。非对称朝向使用有向的 360° 分桶。深碟双耳和勺子长轴的图像外观用 180° 轴角统计。当前报告采用 4 × 4 XY 网格和 15° yaw 桶。结合尝试过的可行候选判断哪些观测格子仍为空。近重复诊断比较四件物体的中心距离是否均在 5 mm 内、yaw 差是否均在 3° 内。复查被标记的布局及训练与留出组的重合情况。
6. 在相似布局上对比多个角度前，先为相关布局分配稳定的组 ID。同组变体进同一划分。与本发布集对照时，训练沿用 `00`、`01`、`10`，空间留出沿用 `11`。另行记录留出的角度组，用于方向泛化评估。

## 4. 下一轮方向试采方案

方向试采目前处于计划阶段。先补明显倾斜或接近竖直的勺子，再补沿另一条对角线
或接近水平的深碟双耳朝向。每次只调整一种物体的初始 yaw 范围，对照试验沿用现有的
释放和放置配置。从通过桌沿和物体间距检查的布局开始。对每个目标角度和涉及的空间区，
记录尝试、成功和预算超时数。选中的角度桶至少检查两个成功样本后再放量，这是待执行
的试采目标。某桶无成功样本时，先复查几何、抓取和 IK，再决定是否增加预算或配额。

下例规划勺子的世界 yaw 为 −145° ±5°，并以现有台账过滤候选。在实际视频或预览帧
里核对投影角度，确认其确实覆盖了目标桶。

```bash
RUN="$PWD/data/bus_table_mujoco_merged_20261129.sZoGHXE4"
ASSETS="$PWD/data/bus_table_scene_20261127_rim/assets"
PILOT=$(mktemp -d "$PWD/data/bus_table_orientation_pilot.XXXXXXXX")

python - "$RUN/lerobot_v3/meta/bus_table_scene.json" "$PILOT/scene.json" <<'PY'
from pathlib import Path
import json
import sys

source, dest = map(Path, sys.argv[1:])
config = json.loads(source.read_text())
config["objects"]["spoon"].update(yaw_deg=-145.0, yaw_jitter_deg=5.0)
dest.write_text(json.dumps(config, indent=2) + "\n")
PY

python scripts/plan_bus_table_layouts.py \
  --config "$PILOT/scene.json" --asset-root "$ASSETS" \
  --out "$PILOT/proposed" --pool-size 2000 --count 24

python - "$PILOT/proposed/layout_plan.json" "$RUN/inventory" "$PILOT/scene.json" \
  "$PILOT/layout_plan/layout_plan.json" <<'PY'
from pathlib import Path
import hashlib
import json
import sys
import pyarrow.parquet as pq

sys.path.insert(0, "scripts")
from build_bus_table_inventory import layout_id

source, inventory, config, dest = map(Path, sys.argv[1:])
plan = json.loads(source.read_text())
manifest = json.loads((inventory / "inventory_manifest.json").read_text())
seen = pq.read_table(inventory / "attempts.parquet", columns=["seed", "layout_id"])
seeds, layouts = set(seen["seed"].to_pylist()), set(seen["layout_id"].to_pylist())
plan["episodes"] = [row for row in plan["episodes"] if row["seed"] not in seeds
                    and layout_id(manifest["scene_id"], row["layout"]) not in layouts]
if not plan["episodes"]:
    raise SystemExit("Increase the candidate pool before launching the pilot")
plan["selected_count"] = len(plan["episodes"])
plan["config"] = str(config.resolve())
plan["config_sha256"] = hashlib.sha256(config.read_bytes()).hexdigest()
plan["filtered_against_inventory"] = str((inventory / "inventory_manifest.json").resolve())
dest.parent.mkdir()
dest.write_text(json.dumps(plan, indent=2) + "\n")
print("Fresh planned candidates", len(plan["episodes"]), "plan", dest)
PY
```

审核候选布局后，用现有采集器运行有限规模的试采，并生成对应清单。清单使用
`collection.json` 中逐回合的划分；当留出格在各分片间交错时，原生元数据可能使用
单一的 `all` 区间。

```bash
DEADLINE=$(($(date +%s) + 1200))
python scripts/collect_bus_table_sim.py --config "$PILOT/scene.json" \
  --asset-root "$ASSETS" --plan "$PILOT/layout_plan/layout_plan.json" \
  --out "$PILOT/worker0" --repo-id local/bus_table_orientation_pilot_w0 \
  --limit 6 --deadline "$DEADLINE" --episode-timeout-s 150

python scripts/finalize_bus_table_collection.py --root "$PILOT" \
  --config "$PILOT/scene.json" --asset-root "$ASSETS" \
  --plan "$PILOT/layout_plan/layout_plan.json" --repo-id local/bus_table_orientation_pilot

python scripts/build_bus_table_inventory.py --run "$PILOT" \
  --config "$PILOT/scene.json" --out "$PILOT/inventory"
```

审核试采的有符号前视角度、视频里的抓取可见性、抓取顺序和实际落点。检查成功样本
确实补到目标桶，并检查布局 ID 和训练、留出划分的独立性。按每桶接受率和失败记录
分配后续批量配额。固定物体中心、只扫描 yaw 属于单独的采样器实验。当前采样器改变
yaw 范围后会重新按旋转占地检查抽样，因此 XY 也可能改变。

## 5. 验收每个新发布集

- 重建清单。工具逐行比对原生数据和轨迹中的状态、动作，核对回合内时间戳和帧编号、布局是否唯一，以及训练与留出的空间格是否独立。确认清单计数与发布记录、尝试台账一致。
- 为每路相机记录解码帧数和最大时间戳误差。在仓库根目录的 `lerobot` 环境中，对最终原生数据路径运行以下检查。

```bash
python - "$RUN/lerobot_v3" <<'PY'
from pathlib import Path
import sys

sys.path.insert(0, "src")
from occlusion_masking.collection.lerobot import open_dataset
from occlusion_masking.collection.verify import verify_videos

dataset = open_dataset(Path(sys.argv[1]), "torchcodec")
height, width, _ = dataset.features["observation.images.front"]["shape"]
print(verify_videos(dataset, width, height))
PY
```

- 对比新旧版本在目标 XY × yaw 格中的成功数量、各桶的成功与超时次数，以及两个划分的总数。训练加载时传入已记录的训练回合区间。切到新集时保留上一版发布集。

[场景与采集命令](simulation.zh-CN.md) ·
[抓取、路线与落点配置](bus-table-control.zh-CN.md) ·
[规划器失败证据](bus-table-planner-lessons.zh-CN.md)
