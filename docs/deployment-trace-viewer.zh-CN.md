[English](deployment-trace-viewer.md) | 简体中文

本指南说明如何实时查看正在录制的部署过程、回放 Bus Table 回合，以及核对哪些预测步最终形成了执行指令。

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

以下命令使用仿真工作流已有的 Bus Table 数据和 SmolVLA 权重。激活安装了 `sim`、
`lerobot` 扩展的 Python 3.10 环境，并准备场景资产。把两个输入路径改为本机的位置。
资产或训练清单迁移后可用 `--asset-root`、`--robot-xml` 和 `--training-collection`
指定路径。[环境配置](setup.zh-CN.md) · [仿真资产](simulation.zh-CN.md)

```bash
CHECKPOINT="../litearm-flash-aloha/data/runs/bus_table_smolvla_20261127.5IBSp3/train/checkpoints/040000/pretrained_model"
CATALOG="data/bus_table_mujoco_balanced_20261129.F6UDulIG/cumulative_lerobot_v3/meta/bus_table_episodes.jsonl"
TRACE_RUN="$(mktemp -d "$PWD/data/bus-table-trace.XXXXXXXX")"
MUJOCO_GL=egl python scripts/eval_policy_bus_table.py \
  --checkpoint "$CHECKPOINT" --catalog "$CATALOG" --episodes 467:468 \
  --device cuda --inference-mode sync --max-steps 1200 --n-action-steps 16 \
  --lookahead-steps 2 --blend-steps 4 --trace --out "$TRACE_RUN/trace_on"
```

当回合的 `timeline` 目录出现运行清单和事件文件时，在另一个终端打开。运行结束后，
同一视图可用于回放。

```bash
python scripts/view_deployment_trace.py \
  --run "$TRACE_RUN/trace_on/episode_0467/timeline"
```

在第二个终端沿用 `TRACE_RUN` 的实际值。回合结果文件保存实际落篮结果和主机控制循环周期统计。
测量记录开销时，用相同输入和调度参数再跑一次，省略 `--trace`，并设置
`--out "$TRACE_RUN/trace_off"`。比较两个 `result.json` 的 `control_loop_period_ms`。
目标周期由配置控制频率计算，报告周期是部署主机上实际采样到的循环间隔。

## 4. 对比异步动作执行

在仓库根目录沿用第 3 节的权重、场景目录索引和输出根目录。命令使用归档回合的调度参数做对照。

```bash
MUJOCO_GL=egl python scripts/eval_policy_bus_table.py \
  --checkpoint "$CHECKPOINT" --catalog "$CATALOG" --episodes 467:468 \
  --device cuda --inference-mode async --max-steps 1200 --n-action-steps 16 \
  --lookahead-steps 2 --blend-steps 4 --trace --out "$TRACE_RUN/async"
python scripts/view_deployment_trace.py --run "$TRACE_RUN/async/episode_0467/timeline"
```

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
