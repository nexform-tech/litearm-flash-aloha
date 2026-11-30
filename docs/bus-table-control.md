English | [简体中文](bus-table-control.zh-CN.md)

This guide explains how the MuJoCo BUS TABLE controller plans and executes four
pick-and-place motions. It is for engineers tuning scripted grasping or
preparing VLA collection. It traces the changes from fixed waypoints to
continuous transfers and shows how to verify the order, basket placements, and
contact checks.

## 1. Replace the fixed transfer waypoint

The first controller lifted the payload 40 mm from the grasp TCP, routed it
through the fixed world XY point `(0.275, -0.137) m`, and lowered it from above
the basket. That point provided clearance over the table and other items. The
controller used the fixed order plate, spoon, bowl, mug and returned to the
starting arm pose after each placement. This is the baseline in commit
`1819179`.

The first arc revision used the raised pickup and basket endpoints to construct
a parabola. For progress `u` from 0 to 1, add `4 * h * u * (1 - u)` to the
linearly interpolated height, with `h` in meters. This removed the fixed
transfer point. The revision ordered pickups by the XY distance from each
object center to the arm base and chained a separate empty-tool arc from the
basket to the next object. Its basket sites were still fixed per item. The
local `data/bus_table_arcs.0VJEoqr8/final_seed_219/summary.json` records this
version in `carry_arc`, `transit_arc`, and `distance_from_base_m`.

A parabola between the contact poses begins lateral travel as it lifts. That
can drag the item before it clears the table or catch an inner finger on the
rim during extraction. A two-point curve is usable when the swept path has
clearance and consecutive tool poses admit continuous IK solutions. The
current controller blends lift and descent into the curve so that the
fingers can enter and leave the grasp vertically while the arm turns smoothly
through the transfer. [Curve implementation](../src/occlusion_masking/control/bus_table_route.py#L50)

## 2. Plan the entire episode before the first pickup

The pilot and LeRobot collector use the same `BusTablePilot`. After scene
reset the controller holds the initial command for 0.35 s of simulation and
reads the settled object poses. Each object's `<object>_grasp` site gives the
midpoint of the pads. Its local +Y is the jaw axis and local +Z is the insertion
direction. After `mj_forward`, read `p_site = site.xpos` and
`R_site = site.xmat.reshape(3, 3)`. For the current MJCF, compute the IK
target with `p_tcp = p_site - 0.096735 * R_site[:, 2]`, in meters. The
`<object>_release` site supplies the same convention and defines the reference
orientation and height for the basket candidates.

| Item | Grasp and approximate approach jaw gap | Clearance above grasp TCP | Release height above basket floor |
| --- | --- | ---: | ---: |
| D00637 deep dish (`plate`) | Pinch one rim section, 28 mm | 30 mm | 16 mm |
| Bowl | Pinch one rim section, 28 mm | 40 mm | 24 mm |
| Mug | Pinch one rim section, 26 mm | 41 mm | 23 mm |
| Spoon | Pinch the middle of the handle, 32 mm | 33 mm | 26 mm |

The release height is the vertical gap between the basket floor and the
bottom of the item in the nominal held pose. `gripper_opening_m` and
`approach_slide_m` are each finger's inward travel from fully open.

`plan_episode()` selects a sequence of grasp and release poses, solves the
approach and carry waypoints, and plays the complete sequence in a copy of the
settled MuJoCo state. Once a route passes, the controller uses that order and
those waypoints for the recording. Each carry begins at the grasp TCP and ends
at the release TCP. After opening, the next empty-tool curve starts at that
release pose and joins extraction to the next approach. After the last release,
the controller extracts vertically and checks basket support and settling.
[Target poses](../src/occlusion_masking/control/bus_table_route.py#L72) ·
[Pilot planner and executor](../src/occlusion_masking/control/bus_table.py#L319) ·
[Collection entry point](../src/occlusion_masking/collection/bus_table.py#L426)

## 3. Extend the layout and share the spawn region

The outward adjustment moved the fixed basket center from `(0.303, 0.132) m`
to `(0.318, 0.132) m`. It increased the nominal world X of the dish, bowl,
mug, and spoon by 19, 26, 17, and 30 mm respectively. It first used per-item
jitter around those centers. The current sampler gives all four items the
same continuous center region, X from 0.185 to 0.429 m and Y from −0.280 to
−0.055 m. The sampler also varies each item's yaw within its configured range.
The `pos_xy` values serve as the nominal poses when spawn randomization is
disabled. [Scene configuration](../configs/bus_table_scene.json)

For each seed, the sampler draws the larger footprints first and checks
the rotated footprints against items already placed. The table-edge margin
is 18 mm and the gap between items is at least 22 mm. Each item gets up to 32
draws per layout and the configured whole-layout limit is 256 attempts.
All items start face up and stay on the pickup side. All 1,024 layouts in
the geometry check passed the clearance constraints. In 354 layouts, multiple
object centers fell in the same quadrant. Each object appeared in all four
quadrants. Collection acceptance also requires a validated motion.
[Layout sampler](../src/occlusion_masking/simulation/bus_table.py#L69) ·
[Regression tests](../tests/test_bus_table.py)

## 4. Choose the next grasp and basket placement together

`rank_routes()` uses the Euclidean distance in 3D from the current TCP to
each remaining grasp TCP. The first choice starts from the settled reset TCP.
Every later choice starts from the previous release TCP. During the physics
preview, the controller recomputes these distances from the TCP measured
immediately after opening and rejects a route when the measured nearest choice
differs. In seed 219, after placing the spoon, the measured distances
to the mug, bowl, and dish grasp TCPs were 0.235, 0.291, and 0.318 m.

`basket_candidates()` samples a 5 × 5 XY grid within each item's feasible
basket-local rectangle and adds its configured reference center when it fits.
The release height and the payload yaw come from the configuration. Candidate
checks account for the basket walls, the jaws at release, the estimated
settling shift, and earlier placements. Moving the current release XY can
change both the carry distance and the next closest grasp.

The search compares complete compatible combinations under that nearest-grasp
rule. Its score sums the sampled lengths of the nominal curves for the first
approach, all carries, and all empty-tool transfers, then adds the final
vertical extraction. It tries combinations in score order and reuses shared
IK prefixes. A prefix is the sequence of placements up to a given pickup.
It accepts the first combination that passes IK and physics preview. The
search budget is 48 newly evaluated IK prefixes and 12 full-route physics
previews. Exhausting the search records a rejected attempt. The shortest-route
result applies to the discrete candidates and nominal TCP path lengths under
this rule. The curve parameters used by IK may differ from the ranking
parameters. Measure executed travel from
`trace.json` when comparing actual motion.
[Candidate generation and scoring](../src/occlusion_masking/control/bus_table_route.py#L83) ·
[Search and preview](../src/occlusion_masking/control/bus_table.py#L319)

## 5. Blend the curve and retime joint commands

`transfer_curve()` uses a quintic blend with zero first and second derivatives
at both ends. The expression below gives the normalized curve parameter
`t` and the resulting TCP position. The clear heights `zs` and `ze` come from
the lift, basket rim, and approach clearance rules. All positions and
`rise_m` are in meters.

```text
t in [0, 1]
c = clip(x, 0, 1)
S(x) = 6*c^5 - 15*c^4 + 10*c^3
u = S((t - 0.14) / 0.72)
xy = (1 - u) * start_xy + u * end_xy
z = (1 - u) * zs + u * ze + 4 * rise_m * u * (1 - u)
    - (zs - start_z) * (1 - S(t / 0.34))
    - (ze - end_z) * S((t - 0.66) / 0.34)
```

XY stays at the endpoint near pickup and placement. The lift and descent
overlap the start and end of horizontal travel, so the direction can change
continuously in 3D. The curve joins are twice continuously differentiable
(`C2`) in `t`. The normalized parameter controls shape. Timing is assigned
after IK. The curve keeps the short straight projection in XY and bends in
the vertical plane. Rotation follows quaternion interpolation through the
transfer.

The controller estimates arc length from 129 samples and places 15 IK
waypoints at approximately equal arc-length intervals, excluding the start.
It seeds each solve from the previous joint solution. It tries small
perturbations along the arm's redundant direction when needed and caps the
change between adjacent waypoints at 0.40 rad per arm joint. It can also try
earlier or later empty-tool rotation, alternate arc heights, and a half-turn
of the wrist that swaps the fingers at the same rim section.

`sample_joint_path()` shares the joint velocity at adjoining knots when the
slopes are compatible; the continuous quintic reference has zero acceleration
at every knot. It retimes
the arm reference to 2.05 rad/s and 8.0 rad/s² per joint. It retimes the
gripper slide to 0.16 m/s and 1.1 m/s². In the recorded model, the controller
updates every 1 ms. Arm tracking uses MuJoCo bias compensation and PD with the
commanded velocity in the derivative term. Arm actuator commands are clipped
to `[-60, 60]` in model actuator units. The speed and acceleration limits apply
to the joint reference. Tracking and contact behavior are assessed in the
physics replay.
[Curve and sampling](../src/occlusion_masking/control/bus_table_route.py#L45) ·
[IK and tracking](../src/occlusion_masking/control/bus_table.py) ·
[Joint retimer](../src/occlusion_masking/control/trajectory.py#L60)

## 6. Gate pickup, release, and settling

| Check | Pass condition |
| --- | --- |
| Pickup | The source pose stays within 3 mm and 3° of the planned pose at the start of the pickup. Both pads exert at least 0.8 N for 24 ms before lifting. For vessels, the pads straddle the same rim section and the inner tip sits at least 5 mm below the rim. |
| Carry | The controller checks unexpected arm contacts and contacts involving the payload during the `carry` phase. Both pads must register contact at the end of the carry before release. |
| Release | Both pads stay below the 0.10 N contact threshold for 24 ms before extraction. |
| Completion | Each item has basket-floor support and its local +Z axis points above horizontal. Pose drift stays below 0.5 mm and 1° over 120 ms. |

For rim grasps, the controller adds bounded holding effort at the end of
closure and during transport. Contact and settling gates retain the short
holds needed to confirm grasp and release. The reported forces and timings
are measurements for this MuJoCo model. Physical friction, tracking, and
contact thresholds require hardware validation. [Contact and settling checks](../src/occlusion_masking/control/bus_table.py)

## 7. Reproduce and inspect the three pilots

Activate the MuJoCo environment, prepare the asset cache, and run from the
repository root. The command records the front camera at 60 FPS and creates a
fresh output directory. [Scene and asset setup](simulation.md#5-reset-and-run-a-bus-table-pilot)

```bash
mkdir -p data
BUS_CONTROL_RUN=$(mktemp -d "$PWD/data/bus_table_control.XXXXXXXX")
(
  set -e
  for BUS_SEED in 219 27 45; do
    python scripts/run_bus_table_pilot.py \
      --seed "$BUS_SEED" --camera front --fps 60 --video \
      --out "$BUS_CONTROL_RUN/seed_${BUS_SEED}"
  done
)
```

In each output directory, `pilot_front.mp4` shows the motion. Use
`summary.json` to check `success`, `order`, and `route_search`, including
the selected rank and score `ranked_distance_m`. Each entry in `plan`
records the planned item center at release in `basket_xy_m`, the estimated
resting center in `resting_xy_estimate_m`, and the grasp and release TCPs
in world coordinates. Read the preview starting TCP in
`verified_nearest_from_tcp_m` and the distances from that point in
`verified_grasp_distances_m`. `events` records grasp and release checks.
`trace.json` gives the phase, measured TCP position, pad forces, and joint
command at each sampled frame.

The review copies and `verification.json` are in the local output directory
`data/bus_table_routes.rsyDYGmQ/review/`. Each video shows four items placed
and settled on the basket floor. The lengths below are the ranking scores.

| Seed | Review video | Order | Video duration | Reference TCP length |
| --- | --- | --- | ---: | ---: |
| 219 (pilot default) | `bus_table_seed_219_60fps.mp4` | Spoon → mug → dish → bowl | 22.67 s | 2.918 m |
| 27 | `bus_table_seed_27_60fps.mp4` | Bowl → mug → dish → spoon | 22.60 s | 3.064 m |
| 45 | `bus_table_seed_45_60fps.mp4` | Spoon → bowl → dish → mug | 22.70 s | 3.102 m |

For example, the mug's planned release center is `(0.082, -0.039) m` in seed
219, `(-0.082, -0.039) m` in seed 27, and `(0.082, 0.066) m` in seed 45,
in the basket frame. Five of the 12 pilot layouts passed the complete motion
checks. A separate 380-attempt collection accepted 120 episodes. The batch
review documents the mid-transit IK and clearance limits that affect usable
layout coverage. [Planner failure analysis](bus-table-planner-lessons.md) ·
[Batch collection workflow](simulation.md#6-collect-a-lerobot-v3-bus-table-dataset)
