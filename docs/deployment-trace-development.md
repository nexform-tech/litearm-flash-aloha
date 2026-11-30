English | [简体中文](deployment-trace-development.zh-CN.md)

Use this guide to instrument a new inference path, action scheduler, or executor
and display its events with the deployment trace viewer.

# Extend deployment tracing

## 1. Choose the capture points

| Component | Capture at |
| --- | --- |
| Policy adapter | Observation capture on the deployment host, inference start, result readiness, and the complete action chunk after the policy postprocessor returns it in command units. |
| Action scheduler | Activation of a chunk, the indices and weights selected for each command, and discarded index ranges. |
| Executor | Dispatch, confirmation that a target was consumed, and measured state, using the data available from that backend. |
| Viewer | Display from recorded events. Runtime control remains in the producer. |

The MuJoCo Bus Table producer lives in `inference/bus_table.py`. The optional
`TraceRecorder` in `inference/deployment_trace.py` takes snapshots through a
bounded queue and writes JSONL in a worker thread. The reusable
`control/action_chunks.py` scheduler returns a target and its source indices.
The browser projection lives in `inference/trace_web/timeline.mjs`. The local
server follows the same file for live viewing and replay.

## 2. Use the trace contract

Create `TraceRecorder(new_directory, metadata)` for each recording. It writes
`run.json` with the schema version and run ID, appends to `events.jsonl`,
and writes `status.json` on close. Include `scenario_name`, `backend`,
`evidence_kind`, and an ordered `channels` list in the metadata. Each entry
contains `name`, `action_unit`, and `state_unit`. For model runs, include
checkpoint and scene provenance. Use the same channel order for predictions,
commands, and feedback. Bus Table uses absolute joint targets in radians and
gripper slide travel in metres.

Call `trace.record(event_type, **fields)` at the event source. Use one string
`episode_id` for events from each episode and unique observation, request,
chunk, and command IDs within it. The recorder supplies the sequence number
and time in nanoseconds relative to its local monotonic clock. To carry a
timestamp captured earlier, take it with `trace.now_ns()` and pass it as
`t_ns`. Use a separate `sim_time_s` field for simulation progress. Across
machines, measure the round trip on the deployment host and pass the server's
own measured duration as `server_inference_ns`.

| Event | Fields in addition to `episode_id` |
| --- | --- |
| `episode_started`, `episode_ended` | Optional `sim_time_s`. Supply a terminal `reason` on end. |
| `observation` | `observation_id`, optional `control_step` and `sim_time_s`. |
| `inference_started` | `request_id`, `observation_id`, `mode` set to `local` or `remote`. |
| `inference_finished` | `request_id`, `status` such as `ok` or `error`, optional `server_inference_ns`. |
| `chunk_received` | `chunk_id`, `request_id`, all `actions` in `[steps][channels]` order. |
| `chunk_activated` | `chunk_id`, optional `control_step` and `sim_time_s`. |
| `chunk_discarded` | `chunk_id`, zero-based half-open `start` and `stop`, and `reason`. |
| `command_dispatched` | `command_id`, `prediction` after selection or blending, dispatch `values`, `sources`, and optional `control_step` and `sim_time_s`. Each source contains `chunk_id`, `step_index`, and `weight`. |
| `command_consumed` | `command_id`, optional `sim_time_s`. Emit at the backend's confirmation boundary. |
| `feedback` | Measured `values`, optional `command_id`, `source`, `control_step`, and `sim_time_s`. Untagged feedback can be plotted by time. |

Pass finite JSON-compatible values and use fresh lists for buffers the
controller will reuse. Size the `capacity` argument for the event bursts your
adapter can produce. A full queue makes `record()` return false and contributes
to the dropped-event count. The viewer uses `command_consumed` to confirm that a
source step contributed to execution. Dispatch and measured feedback each have
their own evidence. In the MuJoCo producer, consumption is confirmed after the
first physics step that applies a command, and feedback is sampled at the end
of that control period.

When replacing a chunk, log the discarded ranges and keep any steps reserved
for blending available until they are used or discarded. A reset advances the
scheduler generation. Capture that generation and the increasing request order
at submission, then use them with `ActionChunkScheduler.replace` to classify
stale responses. Close the episode and discard its remaining steps with an
explicit reason when execution ends. The viewer marks steps with incomplete
evidence as unknown. Sequence gaps and the final dropped-event count show
recording loss.

## 3. Try a small adapter

Run from the repository root in the project Python environment. This synthetic
run demonstrates the extension API without loading a model.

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

Open the address printed by the viewer and verify that step 0 is executed and
step 1 is discarded. In a real adapter, place the same events at the actual
capture points and report the correct source for feedback.

## 4. Validate a change

- Add coverage of the event behavior to the scheduler or projection tests. Run
  the Python tests and the Node.js projection tests from the repository root.
- Compare an enabled recording with a baseline using the same model, scenario,
  seed, and scheduling settings. Inspect target values, control-loop periods,
  and dropped events.
- Add compatible fields to version 1 as optional fields. New event types can be
  retained in JSONL and displayed by adding a projection and a test. A breaking
  envelope change needs an explicit schema version and reader support.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -p no:cacheprovider
node --test tests/test_deployment_timeline.mjs
```

[Viewing guide](deployment-trace-viewer.md)
