English | [简体中文](deployment-trace-viewer.zh-CN.md)

Use this guide to deploy a Bus Table checkpoint, record video and a live
timeline, and check how predicted steps become executed commands.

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

Run from the checkout root in the Python 3.10 environment with the `sim` and
`lerobot` extras and FFmpeg with `libx264`. Supply the full
`pretrained_model/` directory and a scene catalog. The example uses the
archived SmolVLA checkpoint and held-out episode 467. Set the two paths and
episode range for your local archive. Use `--asset-root` and `--robot-xml` for
relocated scene assets. If the dataset path recorded in `train_config.json`
has moved, set `--training-collection` to that dataset's `collection.json`.
[Environment setup](setup.md) · [Simulation assets](simulation.md)

```bash
CHECKPOINT="../litearm-flash-aloha/data/runs/bus_table_smolvla_20261127.5IBSp3/train/checkpoints/040000/pretrained_model"
CATALOG="data/bus_table_mujoco_balanced_20261129.F6UDulIG/cumulative_lerobot_v3/meta/bus_table_episodes.jsonl"
MUJOCO_GL=egl python scripts/deploy_bus_table.py \
  --checkpoint "$CHECKPOINT" --catalog "$CATALOG" --episodes 467:468 \
  --device cuda --max-steps 1200 --n-action-steps 16 \
  --lookahead-steps 2 --blend-steps 4
```

By default, the command selects the first episode of the `test` split,
runs asynchronous inference, and starts the viewer before the first prediction.
Open the printed `Trace viewer` URL during the rollout. When the run finishes,
the same viewer can replay the saved events. Press Ctrl+C after the replay
prompt to stop the viewer. During a
rollout, Ctrl+C interrupts execution and closes the trace. Treat the captured
files in that case as a partial run.

| Option | Operation |
| --- | --- |
| `--episodes 467:468` | Selects ID 467 from the supplied catalog. The end of the range is exclusive. Episode IDs come from that catalog. |
| `--start-positions PATH` | Reads an archived `initial_positions.csv` in place of a catalog. For the reference training archive, `--episodes 0:1` selects the episode with scene seed 219. |
| `--out PATH` | Creates a fresh directory at the given path. When omitted, deployment creates a unique `data/simulation/bus_table_deploy_*` directory. |
| `--view-port PORT` | Sets a specific local port. The default chooses a free port and prints the actual address. |
| `--no-view` | Records video and events, writes the summary, and exits after the rollout. Use it with `--limit` to run a batch from the selected split. |
| `--inference-mode sync` | Runs the synchronous baseline with the same recording and viewer options. |

When running on a remote Linux host, forward a local port to the loopback
port printed on that host. For example, set `DEPLOY_HOST` to the SSH target
and `VIEW_PORT` to the remote viewer port. Then open
`http://127.0.0.1:8766` on your workstation.

```bash
ssh -N -L "8766:127.0.0.1:$VIEW_PORT" "$DEPLOY_HOST"
```

### Check the saved files

Use the path printed after `Run directory`. The command prints
`Video saved` after the MP4 is finalized and `Run summary` after writing the
run summary.

| File | Read it for |
| --- | --- |
| `summary.json` | Episode selection, completion status, and total placement outcomes. |
| `episode_0467/rollout.mp4` | Front view on the left and wrist view on the right. The default frames are `1280 × 480` at 30 FPS, one frame per recorded control step. |
| `episode_0467/result.json` | Checkpoint and scene digests, control timing, inference latency, and per-object results. |
| `episode_0467/trace.npz` | State, selected prediction, applied command, and simulated feedback arrays. |
| `episode_0467/timeline/` | The `run.json` manifest, `events.jsonl` events, and `status.json` recording status for replay. |
| `episode_0467/encoder.log` | FFmpeg diagnostics when video encoding fails. |

For episode 467, set `RUN_DIR` to the printed directory and run the checks
below from a second terminal. Compare the decoded frame count with `steps`
in `result.json` and check `complete` and `events_dropped` in
`timeline/status.json`. Use section 1 to replay that directory later.

```bash
EPISODE_DIR="$RUN_DIR/episode_0467"
ffprobe -v error -count_frames -select_streams v:0 \
  -show_entries stream=width,height,avg_frame_rate,nb_read_frames \
  -of json "$EPISODE_DIR/rollout.mp4"
python -m json.tool "$EPISODE_DIR/timeline/status.json"
```

### Diagnose startup and replay

| Symptom | Check |
| --- | --- |
| A missing scene file or checkpoint | Check `--asset-root`, `--robot-xml`, and that `--checkpoint` points to the full `pretrained_model/` directory. |
| A task, unit, or camera mismatch | Check the checkpoint's training `collection.json` and the scene's camera sizes. Use `--training-collection` when the archived path has moved. |
| The chosen viewer port is occupied | Use a different `--view-port` or let deployment select a free port. |
| A recording is missing or incomplete | Read the terminal's stop reason, `encoder.log`, and `timeline/status.json`. Check that FFmpeg exposes `libx264`. |
| A finished rollout needs to be opened again | Use the standalone viewer from section 1 with the episode's `timeline/` directory. |

## 4. Compare asynchronous action execution

From the repository root, use the checkpoint and catalog from section 3.
The batch evaluator runs to completion. Add `--view` when you want to inspect
a single episode live. The following comparison uses the same scene and step settings in
both modes, with a fresh output directory for each run.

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

To measure trace-writing overhead, repeat either command with the same
inputs and scheduling options, omit `--trace`, and use a fresh `--out`.
Compare `control_loop_period_ms` and `command_period_ms` in the two results.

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
