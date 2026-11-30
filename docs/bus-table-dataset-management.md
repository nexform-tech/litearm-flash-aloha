English | [简体中文](bus-table-dataset-management.zh-CN.md)

Use this guide to inventory, review, and extend the LiteArm MuJoCo Bus Table
demonstrations. It gives collection operators a reproducible way to see which
layouts were tried, what each accepted episode contains, and which
position-and-orientation combinations should be collected next.

## 1. Read the current release

The local merged release is
`data/bus_table_mujoco_merged_20261129.sZoGHXE4/`. It contains the three
compatible sets of successful demonstrations.

| Release quantity | Verified value |
| --- | --- |
| Native LeRobot v3.0 data | 220 episodes, 147,397 frames, 30 FPS, 640 × 480 front and wrist |
| Training | 179 episodes, 120,218 frames, episode range `0:179` |
| Spatial holdout | 41 episodes, 27,179 frames, episode range `179:220` |
| Successful demonstrations by source | 120 reference, 4 pilot, 96 bulk |
| Historical candidate outcomes | 1,200 distinct seeds, 220 accepted, 713 planning-budget stops, 267 other rejections, 0 pending |
| Seed and layout identity | 220 unique seeds and 220 unique layout IDs in the merged release |

The original candidate plan has finished. Start the next collection from fresh
candidates. A planning-budget stop records a search limit under that run's
settings. It leaves the physical feasibility of the layout undetermined.

### Orientation findings

The table uses the initial state of each of the 220 accepted episodes. The
front angle comes from projecting an asset reference direction through the
recorded front camera. The last column uses each episode's last settled sample.

| Item | Configured initial world yaw | Observed initial world yaw | Initial front orientation | Settled world yaw |
| --- | ---: | ---: | ---: | ---: |
| Spoon | −97° to −67° | −97.0° to −67.0° | −22.3° to +6.9° along its long axis | −9.5° to +2.2° |
| Deep plate | −44° to −16° | −44.0° to −16.5° | −72.8° to −44.2° along its two ears | −2.0° to +0.9° |
| Bowl | −38° to +22° | −38.0° to +21.9° | Nearly circular top view | −0.1° to +1.8° |
| Mug | −126° to −96° | −126.0° to −96.0° | −83.4° to −51.8° toward the handle | −94.8° to −88.4° |

- 174 of 220 spoons lie within 15° of horizontal in the front image. All 220
  plate ear axes run from upper right to lower left.
- All four objects occupy all 16 bins of the per-object XY grid across the
  release. The spoon occupies 38 of the 48 XY-and-yaw bins seen in attempted
  layouts. The plate occupies all 32 of its attempted bins within a narrow yaw
  interval. Inspect the bin counts before choosing the next layouts.
- The 41 held-out demonstrations exercise spatial cell `11`. Their yaw
  ranges remain close to the training ranges. Define a separate direction
  holdout to measure performance on new orientations.
- The controller's nominal basket release yaws are 0° for the plate, bowl,
  and spoon, and −90° for the mug. The measured final ranges describe the
  result of these release targets and simulated settling.

Open `inventory/orientation_examples.png` to inspect first frames from the
extremes of the spoon and plate angle ranges. Its lines are projections
superimposed on decoded `front` frames.

### Coordinates and evidence

- World position uses metres. Raw orientation uses the MuJoCo `wxyz`
  quaternion, with roll, pitch, and yaw in degrees from a Z-Y-X decomposition.
  Use the quaternion when comparing full 3D poses.
- Image coordinates start at the upper-left pixel, with positive X to the
  right and positive Y down. An axis uses `[-90°, 90°)`, with 0° horizontal.
  A heading uses `[-180°, 180°)` and keeps the direction of the spoon
  handle or the mug handle. Use the shortest covering arc for angles near
  the wrap boundary.
- The projected long axis joins two points on local X for the spoon and
  plate. The mug heading goes from the rim center toward local −Y, where its
  handle is modeled. Keep world yaw for the nearly round bowl and use
  `null` for its image direction.
- Projected centers, depth, and in-frame flags come from the camera and
  simulated pose at the selected sample. Use the decoded videos or a
  separately produced mask to assess occlusion and visible grasp features.

## 2. Find and query episode features

| Artifact in the run | Use |
| --- | --- |
| `lerobot_v3/` | Native data, the scene snapshot in `meta/bus_table_scene.json`, the per-episode catalog in `meta/bus_table_episodes.jsonl`, and the source catalog in `meta/bus_table_sources.json`. Traces stay under `worker*/traces` and are referenced by the catalog. |
| `inventory/inventory_manifest.json` | Inventory schema revision, scene and sampler IDs, input checksums, state/action units, counts and duplicate diagnostics |
| `inventory/episodes.jsonl` | One record for each episode, with provenance, seed, layout ID, split, merged frame ranges, video offsets, control, planner, phases, and motion |
| `inventory/episode_objects.parquet` | One record for each object in each episode, with four measured poses and camera projections, grasp rank, lift, and basket coordinates |
| `inventory/attempts.parquet` | Candidate identity, layout, run, split, outcome, stage, failure reason, planning budget, runtime, and accepted episode link |
| `inventory/coverage.json` | Per-object and per-split orientation marginals, XY and XY × yaw coverage, attempted/accepted counts, grasp-order counts, and motion ranges |
| `inventory/orientation_examples.png` | Example first-frame projections for the spoon and plate |
| `inventory/inputs/<source run>/` | Independent snapshots of each source collection manifest and layout plan |

The per-episode `split` in `meta/bus_table_episodes.jsonl` is authoritative. A
held-out spatial cell can interleave with training episodes across worker
shards, so the finalizer writes `{"all": "0:N"}` to `meta/info.json` when the
splits are not contiguous and native `train` and `test` spans when every split
forms one continuous block. The collector records observation-before-action:
`observation.state` is the state before the pending `action` is applied, matching
the cube collector and `sample_trajectory`.

The four object pose samples are `initial`, `close_end`, `open_start`,
and `settled_sample`. Their frame numbers are local to the episode.
`close_phase_frames`, `open_phase_frames`, and
`dataset_frame_range` are half-open intervals. `open_start` identifies
the first observed opening frame. For the 96 detailed bulk recordings,
`source_placement` also preserves the actual release pose captured by
the controller and its final recorded settling pose.

The episode record preserves grasp order and its evidence source, trajectory
phases, path length, sampled speeds, per-axis state/action ranges and RMS
differences, and pad forces in N ordered right then left. The seven arm axes
use rad and the gripper uses simulated slide travel in m. The sampled speeds
describe the 30 Hz trace. The controller checks its own commands at the
simulation step, which is 1 ms in this release.

Planner fields preserve the available route rank, valid route count, IK
prefix count, physical preview count, planning CPU time, budget,
per-object approach and carry curves, wrist flip, selected placement,
and event records. The 124 earlier episodes carry their trace-derived order
and poses. Planner and event values absent in the source remain `null`.

From the repository root, activate the existing Python 3.10 environment with
the `sim` and `lerobot` extras and run the following commands.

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

Use a fresh output directory on each rebuild. The tool uses the archived
scene snapshot and source manifests. When asset or robot paths have moved,
provide `--asset-root` and `--robot-xml`. For an isolated collection with
an archived config outside its native dataset, provide `--config`. After
relocation, pass one `--source-collection` flag per snapshot under
`inventory/inputs/` in the original order from the inventory manifest.
Keep each snapshot's adjacent `layout_plan.json`. The existing inventory
tables can be read directly.

## 3. Track versions, outcomes, and coverage

1. Give each released dataset a permanent release ID and retain its native
   directory, manifest, validation report, inventory, and pose evidence.
   Publish revisions into fresh directories. Keep the current release pointer
   in the training configuration.
2. Record one version for scene and observation settings and one for the
   sampler. The inventory's `scene_id` includes physical settings,
   camera setup, robot and tableware fingerprints, scene builder, FPS, and
   resolution. `sampler_id` adds spawn and initial-orientation settings.
   Record controller/planner revision and budgets per run. Build separate
   inventory snapshots for successive sampler experiments so each summary has
   a known orientation contract.
3. Track each candidate with its seed, sampler version, `layout_id`, and
   source plan. The layout ID hashes the scene and four reset XY/yaw poses
   after normalization to 1 μm and 0.000001°. Use the ledger to compare both
   seed and layout before launch. Keep successful layouts unique. Record a
   deliberate retry as a new attempt linked to its original outcome.
4. Track `pending`, `running`, `physics_passed`, `encoding`, and
   `accepted` during a run. Keep `fast_failed` and `rejected` outcomes
   with the stage, failure reason, and planning budget. Mark native acceptance
   after all four objects settle in the basket and both videos and vectors
   pass read-back. Preserve the real holdout split when aggregating shards.
5. Compare attempted and accepted counts for each target yaw bin, XY × yaw
   cell, order, and placement. Use directed 360° bins for asymmetric
   orientations. Use the image's 180° axis for the plate ears and the spoon's
   long-axis appearance. The current report uses a 4 × 4 XY grid and
   15° yaw bins. Review empty observed cells alongside feasible attempted
   cells. The diagnostic for near-duplicate layouts compares all four object
   centers within 5 mm and all four yaws within 3°. Review flagged layouts
   and any training/holdout group overlap.
6. Assign an experiment's related layouts a stable group ID before running
   an angle sweep on similar setups. Keep all variants of a group in one
   split. Keep the original cells `00`, `01`, and `10` for training and
   `11` for spatial holdout when comparing against this release. Record
   a distinct held-out angle group for direction generalization.

## 4. Plan the next orientation pilot

The next pilot is planned. Its first target is to add visibly steep or vertical
spoons, then add plate ears along the opposite diagonal and near horizontal.
Vary one object's initial yaw range at a time. Keep the placement contract for
the initial comparison. Start with layouts that pass the existing table edge
and object clearance checks. For each target angle and participating spatial
region, report attempted, accepted, and budget-stop counts. Review at least
two successful examples in a selected angle bin before scaling that bin.
Treat this as a pilot target. A bin with zero successes needs geometry,
grasp, and IK review before increasing its budget or allocation.

This example creates a proposed spoon band at world yaw −145° ±5°, then
filters the plan against the existing inventory. Verify the projected angles
in decoded or preview frames before treating it as a new coverage bin.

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

After reviewing the proposed layouts, collect a bounded pilot with the
existing collector and create its inventory. The inventory uses the
per-episode split recorded in `collection.json`; the native metadata may use a
single `all` span when the held-out cell interleaves across shards.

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

Review the signed front-angle range, decoded grasp visibility, grasp order,
and measured placements in the pilot. Check that successful samples add
observations to the intended bins and that the existing splits and layout IDs
remain disjoint. Use per-bin acceptance and failure evidence to allocate the
larger batch. An XY-controlled angle sweep on identical object centers is a
separate sampler experiment. The current sampler can change XY when the yaw
range changes because it redraws placements after rotated-footprint checks.

## 5. Validate each new release

- Rebuild the inventory. It checks each native state and action row against
  its trace, local timestamps and frame indices, layout identity, and
  disjoint spatial cells. Check that the manifest counts match both the
  release manifest and the attempt ledger.
- Record one decoded frame count and maximum timestamp error per camera.
  From the repository root, run the following check against the final native
  root with the active `lerobot` environment.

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

- Compare the before/after accepted counts in each target XY-and-yaw cell,
  the per-bin success and timeout counts, and both split totals. Use the
  recorded split's episode range when constructing a training dataset.
  Keep the old release available when switching to the new one.

[Scene and collection commands](simulation.md) ·
[Grasp, routing, and placement](bus-table-control.md) ·
[Planner failure evidence](bus-table-planner-lessons.md)
