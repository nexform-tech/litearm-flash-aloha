English | [简体中文](deployment-trace-viewer.zh-CN.md)

Use this guide to watch a running deployment recording, replay a completed
Bus Table episode, and check how predicted steps become executed commands.

# View a deployment trace

## 1. Open an existing recording

From the repository root in the project Python environment, point the viewer
at the episode's `timeline` directory, which contains `run.json` and
`events.jsonl`. A completed recording also contains `status.json`.

```bash
python scripts/view_deployment_trace.py --run "$TRACE_DIR"
```

Set `TRACE_DIR` to the actual episode timeline path. Open the address printed
by the command. The default is `http://127.0.0.1:8766`. Use `--port 8767` if
that port is in use. The viewer binds to the local machine.

## 2. Read the timeline

- Check **Inference P95** and **Observation to execution P95** for the selected
  episode. These report separate intervals. The latter ends when the executor
  first consumes a command that uses the corresponding chunk.
- Click the timeline or drag its slider to move the cursor. Use **Window** to
  zoom around a chunk change. The default window is 2 seconds. **Entire episode**
  shows the full recording. **Follow latest** tracks a live recording, and **Play**
  replays from the cursor.
- In **Active chunks**, the colored bands start at recorded chunk activations.
  Each band uses the same color as its action chunk row. The edge marks the
  switch to the next chunk.
- In **Inference**, purple bars show background requests. The number on each
  bar counts commands consumed during the request. **Ready chunks** shows the
  interval between receipt and activation or discard.
- In **Action chunks**, green steps are direct executions, purple steps
  contributed through blending, and striped orange steps were discarded.
  A dark line marks each transition between a step used in a consumed command
  and an adjacent step with any other status. The row label reports the number
  of prediction steps used, including blend contributions.
- Click a step to see its raw prediction, wait time, and recorded discard reason.
  A blended step shows each contributing chunk, index, and weight. In the Bus
  Table example with 50 predicted steps, a 16-step execution window, two lookahead
  steps, and four blending steps, the first chunk has 16 direct executions,
  four later blend contributions, and 30 discards.
- Select a **Channel** to compare the prediction selected for execution, the
  dispatched target, and measured state. For Bus Table, joint values use
  radians and the gripper uses metres. When command and feedback units differ,
  use **Units** to switch between the two scales. The rollout video is stored beside
  the timeline directory as `rollout.mp4`. Use the recorded control step
  and the report's frame rate to look up a video frame.

| Step state | Evidence shown |
| --- | --- |
| Executed | The executor consumed a command from this step. |
| Blended | The step contributed to a consumed command with another source. |
| Pending | The episode is active and the step's outcome is open. |
| Discarded | A recorded reason applies, such as lookahead, replacement, or episode end. |
| Dispatched only | A command references this step and a consumption event is unavailable. |
| Unknown | The closed trace has insufficient evidence to determine the outcome. |

For remote requests, the inspector shows the client round trip and a
server-side inference duration when available. The trace header marks loss
or incomplete files. Inspect `status.json` if either occurs.

## 3. Record a Bus Table episode and watch it live

The following commands use the local Bus Table dataset and SmolVLA checkpoint
from the simulation workflow. Activate the Python 3.10 environment with the
`sim` and `lerobot` extras and prepare the scene assets. Adjust the two input
paths to point at your local copies. For relocated assets or training
manifests, see `--asset-root`, `--robot-xml` and `--training-collection`.
[Environment setup](setup.md) · [Simulation assets](simulation.md)

```bash
CHECKPOINT="../litearm-flash-aloha/data/runs/bus_table_smolvla_20261127.5IBSp3/train/checkpoints/040000/pretrained_model"
CATALOG="data/bus_table_mujoco_balanced_20261129.F6UDulIG/cumulative_lerobot_v3/meta/bus_table_episodes.jsonl"
TRACE_RUN="$(mktemp -d "$PWD/data/bus-table-trace.XXXXXXXX")"
MUJOCO_GL=egl python scripts/eval_policy_bus_table.py \
  --checkpoint "$CHECKPOINT" --catalog "$CATALOG" --episodes 467:468 \
  --device cuda --inference-mode sync --max-steps 1200 --n-action-steps 16 \
  --lookahead-steps 2 --blend-steps 4 --trace --out "$TRACE_RUN/trace_on"
```

As soon as the episode's timeline directory contains its run manifest and
event file, start the viewer in another terminal using that directory.
When the run finishes, the same view can replay the saved events.

```bash
python scripts/view_deployment_trace.py \
  --run "$TRACE_RUN/trace_on/episode_0467/timeline"
```

Carry the value of `TRACE_RUN` into the second terminal. The episode result
contains placement outcomes and wall-clock control-loop period statistics.
To measure recording overhead, repeat the rollout with the same inputs and
timing settings, omit `--trace`, and set `--out "$TRACE_RUN/trace_off"`.
Compare `control_loop_period_ms` in the two `result.json` files. The target
period is derived from the configured control rate. Reported periods are
sampled execution-loop intervals on the host.

## 4. Compare asynchronous action execution

From the repository root, use the same checkpoint, catalog, and output root
as in section 3. The command uses the archived episode's scheduling settings
for comparison.

```bash
MUJOCO_GL=egl python scripts/eval_policy_bus_table.py \
  --checkpoint "$CHECKPOINT" --catalog "$CATALOG" --episodes 467:468 \
  --device cuda --inference-mode async --max-steps 1200 --n-action-steps 16 \
  --lookahead-steps 2 --blend-steps 4 --trace --out "$TRACE_RUN/async"
python scripts/view_deployment_trace.py --run "$TRACE_RUN/async/episode_0467/timeline"
```

After the first chunk is ready, async mode uses the wall-clock period from
`--fps`. A single background request prepares the next chunk while the
controller advances physics. The automatic prefetch lead uses the startup
latency until background measurements are available. It then budgets the
rolling P95 from observation capture to chunk readiness plus one control
period. Use `--prefetch-lead-steps` to supply a measured budget explicitly.

`--n-action-steps` caps the execution window. The runner fits it within each
returned chunk after accounting for elapsed control steps, the extra
`--lookahead-steps` offset, and the `--blend-steps` overlap reservation. At a
handoff, sigmoid weights combine predictions for the same control step.
If the next chunk arrives late, the runner uses the valid tail for up to
the estimated or configured lead budget. It ends the rollout with
`action_buffer_exhausted` when the budget or horizon runs out.

In the viewer, read **Background requests with commands**, **Command gap
P95 / max**, **Missed control ticks**, and **Buffer underruns**. Command gaps
use executor consumption timestamps. Select a chunk to see its observation
and activation steps, first prediction index, effective execution window,
and handoff command gap. Select a blended step to check both source indices
and weights.

Each `result.json` also records tail execution, observed prefetch leads,
execution windows, and returned chunk lengths. Each run saves its own
`rollout.mp4` and raw events alongside the placement result.

[Extension development guide](deployment-trace-development.md)
