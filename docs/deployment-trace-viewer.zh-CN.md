[English](deployment-trace-viewer.md) | 简体中文

本指南说明如何部署 Bus Table 权重、自动保存录像和实时查看时间轴，以及核对哪些预测步最终形成了执行指令。

# 观看部署追踪

## 1. 打开已有记录

在仓库根目录激活项目 Python 环境后，把查看器指向回合的 `timeline` 目录。
其中包含 `run.json` 和 `events.jsonl`，完成录制后还有 `status.json`。

```bash
python scripts/view_deployment_trace.py --run "$TRACE_DIR"
```

把 `TRACE_DIR` 设成回合的实际 `timeline` 路径，打开命令打印的地址。默认地址为
`http://127.0.0.1:8766`。端口占用时可以用 `--port 8767`。查看器在本机监听。

## 2. 阅读时间轴

- **Inference P95** 是当前回合推理耗时的 95 百分位数。**Observation to execution P95**
  从观测采集计到执行器首次消费使用该动作块的指令。
- 点击时间轴或拖动滑块移动游标。**Window** 默认显示 2 秒，选择 **Entire episode**
  可查看完整回合。**Follow latest** 跟随实时记录，**Play** 从游标处开始回放。
- **Active chunks** 色带从记录的动作块激活时刻开始，色带与下方对应动作块行同色，
  色带交界处是切换到下一块的时刻。
- **Inference** 中紫色条表示后台请求，条内数字是该请求期间实际消费的指令数。
  **Ready chunks** 显示新块从返回到激活或丢弃的等待区间。
- **Action chunks** 中绿色代表直接执行，紫色代表参与混合并执行，橙色斜纹代表已丢弃。
  相邻两步在「已用于执行」和其他状态之间切换时，用深色竖线标出分界。
  行标签显示已用于执行的预测步数，其中包括参与混合的步。
- 点选预测步可查看原始预测值、等待时间和已记录的丢弃原因。混合步还会显示来源块、步号和权重。
  以 Bus Table 示例的 50 步预测、16 步执行窗口、前视 2 步、混合 4 步为例，首块有 16 步直接执行、
  4 步参与后续混合、30 步被丢弃。
- 在 **Channel** 选择关节或夹爪，对照选中的预测目标、实际下发值和实测反馈。
  Bus Table 的关节用弧度，夹爪用米。指令与反馈单位不同时，用 **Units** 切换两组曲线。
  回合录像 `rollout.mp4` 位于 `timeline` 的同级目录，
  可按记录中的控制步和报告里的帧率定位相应画面。

| 预测步状态 | 对应记录 |
| --- | --- |
| Executed | 执行器消费了该预测步形成的指令。 |
| Blended | 该步和另一来源共同形成一条已被消费的指令。 |
| Pending | 回合仍在进行，该步尚待处理。 |
| Discarded | 已记录前视跳过、换块替换或回合结束等丢弃原因。 |
| Dispatched only | 有指令引用该步，消费事件缺失。 |
| Unknown | 记录已经关闭，该步的结果证据不足。 |

远程推理的详情显示客户端往返耗时，服务端耗时有记录时单独显示。界面顶部会标记事件丢失
或文件不完整。出现这些状态时可以检查 `status.json`。

## 3. 录制 Bus Table 回合并实时观看

在仓库根目录运行。激活安装了 `sim`、`lerobot` 扩展的 Python 3.10 环境，准备支持
`libx264` 的 FFmpeg、完整的 `pretrained_model/` 目录和场景目录索引。示例使用归档的
SmolVLA 权重和留出回合 467。把路径和回合范围改成自己的归档。场景资产迁移时使用
`--asset-root` 和 `--robot-xml`。如果 `train_config.json` 里的数据集路径已迁移，
用 `--training-collection` 指向该数据集的 `collection.json`。
[环境配置](setup.zh-CN.md) · [仿真资产](simulation.zh-CN.md)

```bash
CHECKPOINT="../litearm-flash-aloha/data/runs/bus_table_smolvla_20261127.5IBSp3/train/checkpoints/040000/pretrained_model"
CATALOG="data/bus_table_mujoco_balanced_20261129.F6UDulIG/cumulative_lerobot_v3/meta/bus_table_episodes.jsonl"
MUJOCO_GL=egl python scripts/deploy_bus_table.py \
  --checkpoint "$CHECKPOINT" --catalog "$CATALOG" --episodes 467:468 \
  --device cuda --max-steps 1200 --n-action-steps 16 \
  --lookahead-steps 2 --blend-steps 4
```

命令默认选取 `test` 分组的第一个回合，使用异步推理，并在第一次预测前启动看板。
录制时直接打开终端打印的 `Trace viewer` 地址。回合结束后可在同一看板回放。
看到回放提示后按 Ctrl+C 关闭服务。
在回合进行中按 Ctrl+C 会中断动作并关闭时间轴，这时形成的是部分录制。

| 选项 | 用法 |
| --- | --- |
| `--episodes 467:468` | 从传入的目录索引中选中编号 467。范围右端不包含，编号以该目录索引为准。 |
| `--start-positions PATH` | 从原始归档的 `initial_positions.csv` 读取摆位。参考训练归档可用 `--episodes 0:1` 选中场景种子 219 的回合。 |
| `--out PATH` | 在指定位置创建新目录。省略时在 `data/simulation/` 下创建独立的 `bus_table_deploy_*` 目录。 |
| `--view-port PORT` | 指定本地端口。默认选一个可用端口并打印实际地址。 |
| `--no-view` | 保存录像、事件和摘要，回合结束后退出。可配合 `--limit` 批量运行所选分组。 |
| `--inference-mode sync` | 用相同的录像和看板选项运行同步对照。 |

在远程 Linux 开发机运行时，用 SSH 转发服务打印的回环端口。将 `DEPLOY_HOST` 设为
SSH 目标，将 `VIEW_PORT` 设为远端看板端口，然后在工作站打开 `http://127.0.0.1:8766`。

```bash
ssh -N -L "8766:127.0.0.1:$VIEW_PORT" "$DEPLOY_HOST"
```

### 核验录制产物

使用终端打印的 `Run directory`。命令在 MP4 写完后打印 `Video saved`，在摘要写完后
打印 `Run summary`。

| 文件 | 用途 |
| --- | --- |
| `summary.json` | 查看回合范围、结束状态和落篮汇总。 |
| `episode_0467/rollout.mp4` | 左侧正视、右侧腕部。默认 `1280 × 480`、30 FPS，每条录制的控制步对应一帧。 |
| `episode_0467/result.json` | 查看权重和场景哈希、控制时序、推理延迟以及逐件结果。 |
| `episode_0467/trace.npz` | 查看状态、选中预测、实际下发指令和仿真反馈数组。 |
| `episode_0467/timeline/` | 保存回放所需的 `run.json` 清单、`events.jsonl` 事件和 `status.json` 录制状态。 |
| `episode_0467/encoder.log` | 编码失败时查看 FFmpeg 诊断信息。 |

以回合 467 为例，将 `RUN_DIR` 设为终端打印的目录后在第二个终端执行下面的检查。
核对视频解码帧数和 `result.json` 中的 `steps`，并检查 `timeline/status.json` 中的
`complete` 与 `events_dropped`。之后可按第 1 节重新打开回放。

```bash
EPISODE_DIR="$RUN_DIR/episode_0467"
ffprobe -v error -count_frames -select_streams v:0 \
  -show_entries stream=width,height,avg_frame_rate,nb_read_frames \
  -of json "$EPISODE_DIR/rollout.mp4"
python -m json.tool "$EPISODE_DIR/timeline/status.json"
```

### 排查启动和回放

| 现象 | 检查方法 |
| --- | --- |
| 场景文件或 checkpoint 缺失 | 检查 `--asset-root`、`--robot-xml`，确认 `--checkpoint` 指向完整的 `pretrained_model/`。 |
| 任务、单位或相机信息不匹配 | 核对训练集的 `collection.json` 和场景相机尺寸。归档路径迁移时用 `--training-collection` 指定。 |
| 指定看板端口被占用 | 更换 `--view-port`，或让部署命令选择空闲端口。 |
| 录制缺失或不完整 | 查终端的停止原因、`encoder.log` 和 `timeline/status.json`。确认 FFmpeg 提供 `libx264`。 |
| 需要重新打开已结束的回合 | 按第 1 节使用独立查看器，并传入回合的 `timeline/` 目录。 |

## 4. 对比异步动作执行

在仓库根目录沿用第 3 节的权重和场景目录索引。批量评估器在回合结束后退出，指定
`--view` 时为单回合启用看板。下面使用相同场景和步数参数做对照，两种模式写入各自的新目录。

```bash
mkdir -p data
TRACE_RUN="$(mktemp -d "$PWD/data/bus-table-trace.XXXXXXXX")"
for MODE in sync async; do
  MUJOCO_GL=egl python scripts/eval_policy_bus_table.py \
    --checkpoint "$CHECKPOINT" --catalog "$CATALOG" --episodes 467:468 \
    --device cuda --inference-mode "$MODE" --max-steps 1200 --n-action-steps 16 \
    --lookahead-steps 2 --blend-steps 4 --trace --out "$TRACE_RUN/$MODE"
done
python scripts/view_deployment_trace.py --run "$TRACE_RUN/async/episode_0467/timeline"
```

测量事件写入开销时，用相同输入和调度参数重跑一种模式，省略 `--trace` 并使用新的
`--out`。对照两份结果中的 `control_loop_period_ms` 和 `command_period_ms`。

首块就绪后，异步模式按 `--fps` 对应的墙钟周期推进。控制线程继续步进物理仿真，
一个后台请求准备后续动作块。自动预取先根据首块延迟估算，取得后台推理样本后，
用观测采集到动作块就绪的滚动 P95 加一个控制周期计算。也可以用
`--prefetch-lead-steps` 指定实测预算。

`--n-action-steps` 是执行窗口上限。运行器根据实收动作块的长度扣除已经过去的控制步、
额外的 `--lookahead-steps` 偏移和 `--blend-steps` 的重叠预留，再确定有效窗口。
换块时用 sigmoid 权重混合同一控制步的两份预测。新块迟到时，在预取预算内继续执行
旧块有效尾部。预算或预测时域耗尽时，以 `action_buffer_exhausted` 结束回合。

面板顶部显示后台推理与指令执行的重叠次数、相邻指令间隔的 P95 和最大值、漏拍数与缓冲耗尽数。
指令间隔按执行器消费时间戳计算。选中动作块可查看观测步、激活步、起始预测索引、
有效执行窗口及换块的指令间隔。选中混合步可核对两个来源的索引和权重。

每次运行的 `result.json` 还记录尾部执行情况、实际预取步数、执行窗口和返回块长度。
每次运行同时保存落篮结果、原始时间轴和 `rollout.mp4`。

[扩展开发指南](deployment-trace-development.zh-CN.md)
