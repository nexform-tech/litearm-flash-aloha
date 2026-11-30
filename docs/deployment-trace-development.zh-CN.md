[English](deployment-trace-development.md) | 简体中文

本指南面向新增推理入口、动作调度器或执行器的开发者，说明在哪里记录事件，以及怎么把它们接入部署可视化。

# 扩展部署追踪

## 1. 确定记录位置

| 模块 | 记录位置 |
| --- | --- |
| 策略适配器 | 在部署端记录观测采集、推理开始和结果可用的时间。策略后处理输出命令单位后，记录完整动作块。 |
| 动作调度器 | 记录动作块激活、每条指令选中的预测步和权重，以及丢弃的索引区间。 |
| 执行器 | 按后端实际可提供的数据，记录指令下发、目标被消费的确认和实测状态。 |
| 查看器 | 根据事件显示信息。运行控制由事件的生产端负责。 |

MuJoCo Bus Table 的记录入口在 `inference/bus_table.py`。
`inference/deployment_trace.py` 提供可选的 `TraceRecorder`，通过有界队列接收快照，由后台线程写 JSONL。
`control/action_chunks.py` 的调度器返回目标和来源步号，可复用于其他执行入口。
浏览器端的投影逻辑在 `inference/trace_web/timeline.mjs`。实时查看和回放读取同一份文件。

## 2. 使用事件契约

每次记录调用 `TraceRecorder(new_directory, metadata)`。它写入带版本和运行 ID 的 `run.json`，
追加 `events.jsonl`，并在关闭时生成 `status.json`。在元数据填写 `scenario_name`、
`backend`、`evidence_kind` 和有序的 `channels`。每个通道填写 `name`、
`action_unit` 和 `state_unit`。模型回合还应填写权重和场景来源。预测、指令和反馈采用相同通道顺序。
Bus Table 的关节绝对目标以弧度为单位，夹爪滑移行程以米为单位。

在事件发生处调用 `trace.record(event_type, **fields)`。同一回合使用同一个字符串
`episode_id`，回合内的观测、请求、动作块和指令编号分别保持唯一。录制器分配事件序号，
并用部署端单调时钟记录相对于录制起点的纳秒值。如果要携带先前采集的时间，
先调用 `trace.now_ns()`，再把该值传给 `t_ns`。仿真进度写入独立的 `sim_time_s`。
跨机器部署在客户端计算往返耗时，再将服务端本地测得的耗时写为 `server_inference_ns`。

| 事件 | 除 `episode_id` 外的字段 |
| --- | --- |
| `episode_started`、`episode_ended` | 可选 `sim_time_s`。结束时提供 `reason`。 |
| `observation` | `observation_id`，可选 `control_step` 和 `sim_time_s`。 |
| `inference_started` | `request_id`、`observation_id`、`mode` 为 `local` 或 `remote`。 |
| `inference_finished` | `request_id`、`status`（例如 `ok` 或 `error`），可选 `server_inference_ns`。 |
| `chunk_received` | `chunk_id`、`request_id`、按 `[步数][通道数]` 保存的完整 `actions`。 |
| `chunk_activated` | `chunk_id`，可选 `control_step` 和 `sim_time_s`。 |
| `chunk_discarded` | `chunk_id`、从零计数的半开区间 `start` 和 `stop`，以及 `reason`。 |
| `command_dispatched` | `command_id`、选择或混合后的 `prediction`、下发 `values`、`sources`，可选 `control_step` 和 `sim_time_s`。每个来源含 `chunk_id`、`step_index` 和 `weight`。 |
| `command_consumed` | `command_id`、可选 `sim_time_s`。在执行后端确认目标被消费时记录。 |
| `feedback` | 实测 `values`，可选 `command_id`、`source`、`control_step` 和 `sim_time_s`。无指令编号的反馈可按时间绘制。 |

传入可编码成 JSON 的有限数值。控制循环会复用的数组要先复制成新的列表。按适配器的事件突发量设置
`capacity`。队列满时 `record()` 返回 false，并计入丢失事件。查看器以
`command_consumed` 确认来源步已参与执行。下发和实测反馈各有自己的记录。MuJoCo 在目标
实际作用于第一个物理子步后记录消费，控制周期结束时读取反馈。

换块时记录已经确定丢弃的区间。留给平滑用的步在执行或丢弃前保持可用。
复位会推进一代调度。提交请求时记录该代编号和递增请求顺序，交给
`ActionChunkScheduler.replace` 判定迟到响应。回合结束时记录明确的丢弃原因和终止事件。
证据缺失的步在查看器标为「Unknown」。事件序号间隙和结束时的丢失计数表示录制缺口。

## 3. 试接一个适配器

在仓库根目录和项目 Python 环境中执行。这个合成回合用于验证扩展接口。

```bash
TRACE_EXAMPLE_DIR="$(mktemp -d "$PWD/data/trace-adapter.XXXXXXXX")"
PYTHONPATH=src TRACE_EXAMPLE_DIR="$TRACE_EXAMPLE_DIR" python - <<'PY'
import os
from pathlib import Path
from occlusion_masking.inference.deployment_trace import TraceRecorder

root = Path(os.environ["TRACE_EXAMPLE_DIR"])
metadata = {
    "scenario_name": "Adapter example",
    "backend": "example",
    "evidence_kind": "synthetic",
    "channels": [{"name": "joint1.pos", "action_unit": "rad_absolute", "state_unit": "rad"}],
}
with TraceRecorder(root / "timeline", metadata) as trace:
    episode = {"episode_id": "0"}
    trace.record("episode_started", **episode)
    trace.record("observation", observation_id="o0", **episode)
    trace.record("inference_started", request_id="r0", observation_id="o0", mode="local", **episode)
    trace.record("inference_finished", request_id="r0", status="ok", **episode)
    trace.record("chunk_received", request_id="r0", chunk_id="c0", actions=[[0.1], [0.2]], **episode)
    trace.record("chunk_activated", chunk_id="c0", **episode)
    trace.record("command_dispatched", command_id="d0", prediction=[0.1], values=[0.1],
                 sources=[{"chunk_id": "c0", "step_index": 0, "weight": 1.0}], **episode)
    trace.record("command_consumed", command_id="d0", **episode)
    trace.record("feedback", command_id="d0", values=[0.09], source="synthetic", **episode)
    trace.record("chunk_discarded", chunk_id="c0", start=1, stop=2, reason="episode_end", **episode)
    trace.record("episode_ended", reason="example_complete", **episode)
PY
python scripts/view_deployment_trace.py --run "$TRACE_EXAMPLE_DIR/timeline"
```

打开脚本打印的地址，检查第 0 步显示为已执行，第 1 步显示为已丢弃。真实接入时，把这些事件放在
实际采集与执行位置，并填入正确的反馈来源。

## 4. 验证扩展

- 在调度器或浏览器投影测试中覆盖新行为。在仓库根目录运行 Python 和 Node.js 投影测试。
- 用相同模型、场景、种子和调度设置对照记录开关。检查下发目标、控制循环周期和日志丢失计数。
- 在版本 1 中把兼容新增字段定义为可选字段。新增事件可以先保留在 JSONL，随后增加浏览器投影和测试。
  变更不兼容的事件信封格式时，显式更新版本并提供相应读法。

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -p no:cacheprovider
node --test tests/test_deployment_timeline.mjs
```

[观看指南](deployment-trace-viewer.zh-CN.md)
