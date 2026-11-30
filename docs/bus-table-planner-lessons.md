English | [简体中文](bus-table-planner-lessons.zh-CN.md)

This document records why the MuJoCo bus-table collector rejected 260 of 380
planned episodes and what two improvement attempts did. It is for engineers who
tune the scripted route planner or plan a new collection run. It gives the
measured failure modes, the branch-continuity root cause, the discarded
experiments, and the next options; it does not claim that a new planner is
ready.

## 1. Scope and evidence

The base run is the 120-episode LeRobot v3 dataset in
`data/bus_table_lerobot_v3_20261127/lerobot_v3`, recorded on 2026-11-27 from an
evenly spread 1,200-seed plan. The plan, the accepted and rejected attempts, the
accepted start distribution, and the failure analysis are local generated data;
they are not tracked in Git.

| Evidence | Path |
| --- | --- |
| Accepted and rejected attempts, layouts, splits | `data/bus_table_lerobot_v3_20261127/collection.json` |
| Failure counts, acceptance by workspace radius, seed 2515 probe | `data/bus_table_lerobot_v3_20261127/failure_analysis.json` |
| Accepted start scatter, coverage counts, CSV | `data/bus_table_lerobot_v3_20261127/initial_positions/` |
| Planned start scatter and coverage | `data/bus_table_lerobot_v3_20261127/layout_plan/` |
| Retry summaries from both improvement attempts | `data/bus_table_planner_experiments_20261127/experiment_summary.json` |

Use the LeRobot 0.4.4 environment for the collector and the retries. From the
checkout root, a single retry without video is:

```bash
python scripts/run_bus_table_pilot.py --seed 2515 --out /tmp/bus-table-2515
```

The pilot writes `summary.json`, `trace.json`, and the scene XML. Check
`success`, `order`, `route_search`, `simulation_time_s`, and the failure string.

## 2. Collection outcome

The plan was spread over the shared spawn region, not filtered for route
feasibility. The collector accepted 120 of 380 planned seeds.

| Metric | Value |
| --- | --- |
| Planned attempts | 380 |
| Accepted episodes | 120 |
| Rejected attempts | 260 |
| Acceptance rate | 31.6% |
| Accepted frames | 80,799 at 30 Hz |
| Rejected with an IK-prefix budget exit | 203 |
| Rejected with a physics-replay budget exit | 37 |
| Rejected without a validated route | 20 |

A budget exit means the planner stopped searching, not that the layout is
provably infeasible. A larger budget or a different route may still fail, but
the current result does not prove impossibility.

## 3. Failure modes

| Failure | Count | Share |
| --- | --- | --- |
| Transit IK, no reachable curve | 192 | 73.8% |
| Finger pad hits the table during descent | 40 | 15.4% |
| Finger pad hits the basket wall during transit or extraction | 18 | 6.9% |
| Carried object hits the table or another object | 3 | 1.2% |
| IK failure in carry | 3 | 1.2% |
| Finger pad hits the table during closure | 2 | 0.8% |
| Finger pad hits the mug wall during extraction | 2 | 0.8% |

### 3.1 Transit IK is a branch-continuity limit

The transit IK failures name the mug 72 times, the bowl 56, the plate 34, and
the spoon 30. In 128 of 191 cases the failing object is the farthest of the four
from the arm base; in another 46 it is the second farthest. By distance from the
basket, 88 are the farthest and 72 the second farthest. The nearest-grasp order
leaves the far object until last, so its transit starts from the release pose
inside the basket.

The planner requires each waypoint to change no arm joint by more than 0.40 rad
from the previous solution ([bus_table.py:98](../src/occlusion_masking/control/bus_table.py#L98)).
When that check fails, it tries four seeds along the redundant direction at
±0.20 and ±0.38 rad ([bus_table.py:78](../src/occlusion_masking/control/bus_table.py#L78)).
The route search stops after 48 IK prefixes or 12 physics replays
([bus_table.py:340](../src/occlusion_masking/control/bus_table.py#L340),
[bus_table.py:375](../src/occlusion_masking/control/bus_table.py#L375)).

A probe on seed 2515 measured the binding constraint. The bowl is at
`(0.416, -0.176) m`, the farthest object at 0.452 m from the base. The failing
target is `(0.385, -0.114, 0.323) m`, top-down, with yaw -129.7 degrees. The
bowl grasp yaw is 19.8 degrees, so the target is an intermediate transit
orientation about 150 degrees away. The probe logged 9,283 IK calls and 2,860
rejections by the 0.40 rad gate. From 40 random joint configurations, only 11
solved the pose, and the smallest joint change was 1.05 rad; a yaw sweep found a
minimum of 0.55 rad. An unconstrained joint sweep reaches 0.669 m, so the pose
is reachable, but not within the planner's continuity gate. The local seed and
its four perturbations cannot switch to the required IK branch.

Acceptance falls as the farthest object moves out:

| Farthest object radius from the base | Attempts | Accepted | Rate |
| --- | --- | --- | --- |
| 0 to 0.38 m | 5 | 5 | 100% |
| 0.38 to 0.42 m | 51 | 23 | 45.1% |
| 0.42 to 0.45 m | 126 | 44 | 34.9% |
| 0.45 to 0.47 m | 95 | 34 | 35.8% |
| 0.47 to 0.49 m | 66 | 12 | 18.2% |
| 0.49 to 0.52 m | 37 | 2 | 5.4% |

The shared spawn region reaches 0.512 m at the far corner. The uniform plan
places 27% of its attempts above 0.47 m, and those attempts produce 14 of the
120 accepted episodes.

### 3.2 Table and basket contacts are clearance limits

The 40 descent contacts and 2 closure contacts are finger-pad-to-table
collisions with 15 to 84 N. The spoon grasp places the pad center 18.5 mm above
the table ([bus_table_scene.json:87](../configs/bus_table_scene.json#L87)); the
pad half-height is 15.8 mm, leaving about 2.7 mm. A tilted approach or a small
overshoot contacts the table. The plate and bowl have more room, but the same
mechanism applies near the table edge.

The 18 basket-wall and 2 mug-wall contacts happen during empty-tool transit or
extraction. The force range is 2 to 75 N. The planner checks the object
footprint inside the basket and the jaw opening, but not the tool path over the
70 mm rim. A release point near the near wall can make the extraction curve
brush the wall.

The 3 carried-object contacts are the same class: the loaded path does not keep
enough clearance for a tall object or for the spoon lying on the table.

### 3.3 What the failure means

The dominant failure is not an unreachable target. It is a large change of arm
configuration at an intermediate transit orientation. Route-level travel
distance, object order, and basket slot do not measure that intermediate
orientation. Adding more waypoints or relaxing the joint-step gate does not
remove the branch change.

## 4. Dataset distribution impact

The plan is even: every object's 4 x 4 center grid receives 72 to 78 planned
starts. The accepted set is not even, because the far corner fails more often.
Every 4 x 4 bin still contains at least one accepted episode, but the counts
range from 1 to 18 per object. The spatial split is 96 train and 24 test by the
quadrant of the mean object center.

Use `initial_positions_overview.png`, `initial_positions_coverage.png`, and
`initial_positions.csv` to inspect the accepted distribution. For training,
either down-weight the far corner or restrict the spawn region; do not assume
the accepted set matches the planned histogram.

## 5. Attempt 1: soft gate and densification

The first attempt kept the same translation and rotation curve and changed the
waypoint solver:

- a strict 0.40 rad step for ordinary waypoints;
- a soft gate up to 1.20 rad when the joint-chord interpolation stayed within
  12 mm and 8 degrees of the planned SE(3) segment;
- transit curves retried 15, 25, and 40 samples;
- null-space seeds at ±0.15, ±0.30, ±0.50, and ±0.75 rad;
- each segment duration extended by 1.5 times the per-joint speed and
  acceleration requirement.

Results from the retry summaries:

| Seed | Original cost | Soft-gate cost | Result |
| --- | --- | --- | --- |
| 219 | 22.66 s simulation | 24.86 s simulation | Success, 9.7% slower |
| 17333 | 76.7 s wall | 293.2 s wall | Still fails |
| 13083 | 83.2 s wall | 427.1 s wall | Still fails |
| 551 | 78.3 s wall | 88.9 s wall | Still fails |
| 5410 | 84.4 s wall | 263.4 s wall | Still fails |
| 19457 | 92.1 s wall | 159.7 s wall | Still fails |
| 2515 | 123.8 s wall | stopped after about 11 min | Still searching |

The attempt was discarded and reverted. Denser waypoints repeat the same branch
problem, the 12 mm/8 degree gate rejects the reconfiguration that is actually
needed, and the search cost grows by 2 to 5 times without a single rescue.

**Do not** treat waypoint density or a looser joint-step gate as a fix for a
branch change. It increases search time and does not change which IK branch the
arm needs.

## 6. Attempt 2: continuity-aware route selection

The second attempt kept the motion curves untouched and changed only the route
search:

- the first pass used the original travel-only ranking and the original 48 IK
  and 12 physics budgets;
- only after those budgets were spent, a second pass ranked the remaining
  combinations with a tool-reorientation cost of 0.10 m per radian, plus
  0.20 m per radian beyond a quarter turn;
- the second pass could choose a farther grasp or a different basket slot;
- no far-corner-first rule, no multi-section rim search, and no new reliance on
  the existing flipped-wrist branch were added.

Results:

| Seed | Original cost | Two-pass cost | Result |
| --- | --- | --- | --- |
| 219 | 22.66 s simulation | 22.66 s simulation | Success, same order and route |
| 2515 | 123.8 s wall | 144.4 s wall | Still fails |
| 17333 | 76.7 s wall | 69.4 s wall | Still fails |
| 13083 | 83.2 s wall | 90.8 s wall | Still fails |
| 551 | 78.3 s wall | 82.8 s wall | Still fails |
| 19457 | 92.1 s wall | 97.4 s wall | Still fails |

The second pass was reached on several seeds (for example 64 IK prefixes on
2515 and 69 on 13083), but every seed still failed at the same transit or
contact point. The attempt was reverted. The endpoint orientation cost cannot
see the mid-transit yaw: the failing object's sweep is intrinsic to its grasp
orientation, so a different order or basket slot does not remove it.

**Do not** use the angle between a release pose and a grasp pose as a proxy for
transit feasibility. Check an intermediate rotation or the actual transit IK,
or change the motion at the branch level.

## 7. Next options

These options are unverified. They follow from the measured root cause, not
from a completed run.

1. **Transit-feasibility-aware route ranking.** Sample the actual transit curve
   at intermediate fractions and run a cheap IK check on those poses. Rank
   routes by the result. This sees the intermediate yaw that the endpoint cost
   misses. It is likely more expensive than the current ranking; measure the
   added wall time.
2. **Branch-aware null-space path planning.** Keep the TCP on the same smooth
   SE(3) curve and use the 7-DOF redundancy to move the arm toward the required
   IK branch over many waypoints. A differential IK controller with a posture
   task is the natural fit. This is the most direct fix for the branch problem,
   but it replaces the current absolute-joint waypoint executor.
3. **Grasp-branch choice.** The existing flipped-wrist branch and multiple rim
   sections change the required sweep directly. The second attempt did not add
   a search over them; it kept the existing motion planner unchanged. If they
   become acceptable, test them before investing in option 2.

Keep translation and rotation on one continuous curve. Do not split them into a
vertical lift, a stationary turn, and a second approach; the stop-and-turn
motion looks stiff and was rejected during review.

## 8. Validation checklist

Use this checklist before starting a batch:

- Pick one known-good seed (219) and a small set of failed seeds. The retries
  above used six; do not start with the full plan.
- Run without video first, so wall time reflects planning and physics only.
- Compare success, object order, `route_search` (IK prefixes, physics replays,
  selected rank), simulation time, and the exact failure point.
- Compare simulation time, not wall time, across runs with and without video.
- Record every rejected seed, its layout, and its wall time. Do not drop failed
  attempts from the record.
- For a dataset run, use the workflow in [the simulation guide](simulation.md#6-collect-a-lerobot-v3-bus-table-dataset):
  plan, collect, then aggregate and verify.

**Do not** compare wall times from a video run with wall times from a no-video
run. Encoding and rendering dominate the difference.

## 9. References

- [Pilot controller](../src/occlusion_masking/control/bus_table.py)
- [Route geometry](../src/occlusion_masking/control/bus_table_route.py)
- [Scene configuration](../configs/bus_table_scene.json)
- [Simulation guide](simulation.md)
- [Dataset collection section](simulation.md#6-collect-a-lerobot-v3-bus-table-dataset)
- Base collection, failure analysis, and experiment summaries are local
  generated data under `data/` and are not tracked in Git:
  `data/bus_table_lerobot_v3_20261127/collection.json`,
  `data/bus_table_lerobot_v3_20261127/failure_analysis.json`, and
  `data/bus_table_planner_experiments_20261127/experiment_summary.json`.
