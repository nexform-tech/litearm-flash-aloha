"""Plan bus-table layouts and record LeRobot v3 demonstrations in MuJoCo.

The layout planner balances each object's center and yaw bins over a large
seed pool, using feature distance only to break ties, so every prefix of the
plan covers the spawn region. The collector records the MuJoCo ``front`` and
``wrist`` cameras plus the eight-dimensional arm state and absolute joint
command. The gripper entry is the simulated slide joint in metres; the seven
arm entries are radians.
"""
from __future__ import annotations

import json
import runpy
import signal
import time
from pathlib import Path

import mujoco
import numpy as np

from ..control.bus_table import ITEMS, BusTablePilot, PilotError
from ..simulation.bus_table import (
    build_scene_xml,
    footprint_half_extents,
    load_manifest,
    reset_scene,
    rotate_xy,
    sample_layout,
)
from ..simulation.visibility import capture_option

TASK = "Clear the plate, bowl, mug, and spoon from the table into the basket."
STATE_UNITS = ["rad"] * 7 + ["m"]
ACTION_UNITS = ["rad_absolute"] * 7 + ["m_absolute"]


class EpisodeTimeout(RuntimeError):
    """Stop a seed whose route search or rollout exceeds its wall-clock budget."""


def _timeout_handler(signum, frame):
    raise EpisodeTimeout("episode exceeded the planning/execution timeout")


OBJECT_COLORS_BGR = {
    "plate": (60, 90, 140),
    "bowl": (176, 191, 115),
    "mug": (87, 135, 191),
    "spoon": (117, 168, 232),
}


def load_sizes(config: dict, asset_root: Path) -> dict[str, list[float]]:
    """Scaled asset dimensions, including the fixed basket footprint."""
    sizes = {
        name: np.multiply(load_manifest(asset_root, name)["size"], spec.get("scale_xyz", (1, 1, 1))).tolist()
        for name, spec in config["objects"].items()
    }
    sizes["basket"] = np.multiply(
        load_manifest(asset_root, "basket")["size"], config["basket"].get("scale_xyz", (1, 1, 1))
    ).tolist()
    return sizes


def layout_feature(config: dict, layout: dict) -> np.ndarray:
    """Normalized centers and yaws used to spread the plan over the spawn region."""
    bounds = np.asarray(config["spawn"]["center_bounds_xy_m"], dtype=float)
    span = bounds[:, 1] - bounds[:, 0]
    values = []
    for name in sorted(config["objects"]):
        spec, pose = config["objects"][name], layout[name]
        values.append((pose.pos_xy_m[0] - bounds[0, 0]) / span[0])
        values.append((pose.pos_xy_m[1] - bounds[1, 0]) / span[1])
        low = spec["yaw_deg"] - spec["yaw_jitter_deg"]
        high = spec["yaw_deg"] + spec["yaw_jitter_deg"]
        values.append((pose.yaw_deg - low) / (high - low))
    return np.asarray(values, dtype=float)


def spatial_cell(config: dict, layout: dict) -> tuple[int, int]:
    """Quadrant of the mean object center inside the shared spawn region."""
    bounds = np.asarray(config["spawn"]["center_bounds_xy_m"], dtype=float)
    centers = np.asarray([layout[name].pos_xy_m for name in config["objects"]], dtype=float)
    return tuple(int(value) for value in centers.mean(axis=0) >= bounds.mean(axis=1))


def select_layout_plan(config: dict, sizes_m: dict, pool_size: int, count: int,
                       preferred_seeds: tuple[int, ...] = ()) -> dict:
    """Choose a diverse prefix-ordered set of seeds with greedy farthest points."""
    if pool_size < count or count < 1:
        raise ValueError("the layout pool must hold at least the requested plan size")
    seeds, layouts, features = [], [], []
    for seed in range(pool_size):
        try:
            layout = sample_layout(config, sizes_m, seed)
        except ValueError:
            continue
        seeds.append(seed)
        layouts.append(layout)
        features.append(layout_feature(config, layout))
    matrix = np.asarray(features)
    if matrix.shape[0] < count:
        raise ValueError(f"only {matrix.shape[0]} valid layouts in a pool of {pool_size}")

    index_of = {seed: index for index, seed in enumerate(seeds)}
    # Per-object center/yaw bins keep the marginal coverage even; the feature
    # distance only breaks ties once the bins are balanced.
    object_count = len(config["objects"])
    binned = np.clip((matrix.reshape(len(seeds), object_count, 3)
                      * np.array([4.0, 4.0, 3.0])).astype(int),
                     [0, 0, 0], [3, 3, 2])
    per_object = 4 * 4 * 3
    flat = ((binned[:, :, 0] * 4 + binned[:, :, 1]) * 3 + binned[:, :, 2]
            + (np.arange(object_count) * per_object)[None, :])
    counts = np.zeros(object_count * per_object, dtype=int)
    available = np.ones(len(seeds), dtype=bool)
    distances = np.full(len(seeds), np.inf)
    chosen = []
    chosen_indices = []

    def choose(index: int) -> None:
        available[index] = False
        chosen.append(seeds[index])
        chosen_indices.append(index)
        np.add.at(counts, flat[index], 1)
        distances[:] = np.minimum(distances, np.linalg.norm(matrix - matrix[index], axis=1))

    for seed in preferred_seeds:
        index = index_of.get(seed)
        if index is not None and available[index]:
            choose(index)
    if not chosen:
        distances = np.linalg.norm(matrix - matrix.mean(axis=0), axis=1)
    span = max(1.0, float(np.max(distances[np.isfinite(distances)]))) if np.isfinite(distances).any() else 1.0
    while len(chosen) < count:
        loads = counts[flat].sum(axis=1)
        normalized = np.where(available, distances / span, -1.0)
        score = np.where(available, -loads + 0.35 * normalized, -np.inf)
        index = int(np.argmax(score))
        if not available[index]:
            raise ValueError("the layout pool is smaller than the requested plan")
        choose(index)

    episodes = []
    selected_layouts = []
    for plan_index, seed in enumerate(chosen):
        layout = layouts[index_of[seed]]
        selected_layouts.append(layout)
        cell = spatial_cell(config, layout)
        episodes.append({
            "plan_index": plan_index,
            "seed": seed,
            "cell": list(cell),
            "split": "test" if cell == (1, 1) else "train",
            "layout": {
                name: {"pos_xy_m": list(pose.pos_xy_m), "yaw_deg": pose.yaw_deg}
                for name, pose in layout.items()
            },
        })
    return {"pool_size": pool_size, "episodes": episodes, "layouts": selected_layouts}


def merge_shard_summaries(summaries: list[dict]) -> tuple[list[dict], list[dict]]:
    """Combine worker summaries and reindex accepted episodes across shards."""
    accepted, rejected = [], []
    for summary in summaries:
        for episode in summary["accepted"]:
            accepted.append({**episode, "dataset_episode": len(accepted)})
        rejected.extend(summary["rejected"])
    return accepted, rejected


def contiguous_splits(rows: list[dict]) -> dict[str, str] | None:
    """Return native split spans when every split is one contiguous block.

    A held-out cell can interleave with training episodes across shards. The
    native ``splits`` field only accepts ``start:end`` spans, so callers fall
    back to a single ``all`` span and treat the episode catalog as authoritative.
    """
    spans = {}
    start = 0
    for index in range(1, len(rows) + 1):
        if index == len(rows) or rows[index]["split"] != rows[start]["split"]:
            split = rows[start]["split"]
            if split in spans:
                return None
            spans[split] = f"{start}:{index}"
            start = index
    return spans


def write_dataset_metadata(meta_dir: Path, config: dict, accepted: list[dict],
                           sources: list[dict]) -> dict[str, str]:
    """Write the scene snapshot, the episode catalog, and the source catalog."""
    meta_dir.mkdir(parents=True, exist_ok=True)
    scene = meta_dir / "bus_table_scene.json"
    scene.write_text(json.dumps(config, indent=2) + "\n")
    catalog = meta_dir / "bus_table_episodes.jsonl"
    catalog.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in accepted))
    source_file = meta_dir / "bus_table_sources.json"
    source_file.write_text(json.dumps(sources, indent=2) + "\n")
    return {"scene": str(scene), "catalog": str(catalog), "sources": str(source_file)}


def _mapping(config: dict, sizes_m: dict):
    table = config["table"]
    center = np.asarray(table["center_xy"], dtype=float)
    half = np.asarray(table["half_size_xy"], dtype=float)
    low, high = center - half, center + half
    basket = config["basket"]
    basket_half = footprint_half_extents(sizes_m["basket"], basket["yaw_deg"])

    def to_pixel(point, width, height, margin):
        x = margin + (point[0] - low[0]) / (high[0] - low[0]) * (width - 2 * margin)
        y = height - margin - (point[1] - low[1]) / (high[1] - low[1]) * (height - 2 * margin)
        return int(round(x)), int(round(y))

    return low, high, basket_half, to_pixel


def _polygon(cv2, point, half, yaw_deg, to_pixel, width, height, margin):
    rotation = rotate_xy(yaw_deg)
    corners = [
        to_pixel(point + rotation @ (half * np.array([sx, sy])), width, height, margin)
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
    ]
    return np.asarray(corners, dtype=np.int32)


def write_layout_overview(path: Path, config: dict, sizes_m: dict, layouts: list[dict],
                          title: str) -> None:
    """Draw a per-object top-down scatter of every planned starting center."""
    import cv2

    panel_w, panel_h, margin, top = 620, 520, 34, 64
    canvas = np.full((2 * panel_h + top, 2 * panel_w, 3), 245, dtype=np.uint8)
    low, high, basket_half, to_pixel = _mapping(config, sizes_m)
    bounds = np.asarray(config["spawn"]["center_bounds_xy_m"], dtype=float)
    basket = np.asarray(config["basket"]["pos_xy"])
    cv2.putText(canvas, title, (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2, cv2.LINE_AA)
    for index, name in enumerate(sorted(config["objects"])):
        row, col = divmod(index, 2)
        x0, y0 = col * panel_w, top + row * panel_h
        panel = canvas[y0:y0 + panel_h, x0:x0 + panel_w]
        cv2.rectangle(panel, (0, 0), (panel_w - 1, panel_h - 1), (180, 180, 180), 1)
        table_poly = _polygon(cv2, np.asarray(config["table"]["center_xy"]),
                              np.asarray(config["table"]["half_size_xy"]), 0.0,
                              to_pixel, panel_w, panel_h, margin)
        cv2.polylines(panel, [table_poly], True, (120, 120, 120), 2, cv2.LINE_AA)
        basket_poly = _polygon(cv2, basket, basket_half, config["basket"]["yaw_deg"],
                               to_pixel, panel_w, panel_h, margin)
        cv2.polylines(panel, [basket_poly], True, (90, 90, 90), 1, cv2.LINE_AA)
        spawn_poly = np.asarray([
            to_pixel(point, panel_w, panel_h, margin)
            for point in ((bounds[0, 0], bounds[1, 0]), (bounds[0, 1], bounds[1, 0]),
                          (bounds[0, 1], bounds[1, 1]), (bounds[0, 0], bounds[1, 1]))
        ], dtype=np.int32)
        cv2.polylines(panel, [spawn_poly], True, (205, 160, 90), 1, cv2.LINE_AA)
        overlay = panel.copy()
        color = OBJECT_COLORS_BGR[name]
        for draw_index, layout in enumerate(layouts):
            pose = layout[name]
            center = np.asarray(pose["pos_xy_m"], dtype=float)
            pixel = to_pixel(center, panel_w, panel_h, margin)
            cv2.circle(overlay, pixel, 2, color, -1, cv2.LINE_AA)
            if draw_index % 4 == 0:
                tick = center + rotate_xy(pose["yaw_deg"]) @ [0.022, 0.0]
                cv2.line(overlay, pixel, to_pixel(tick, panel_w, panel_h, margin), color, 1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.55, panel, 0.45, 0, panel)
        cv2.putText(panel, f"{name}  n={len(layouts)}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (30, 30, 30), 2, cv2.LINE_AA)
        cv2.putText(panel, "x>", (panel_w - 40, panel_h - 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (90, 90, 90), 1, cv2.LINE_AA)
        cv2.putText(panel, "y^", (10, panel_h - 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (90, 90, 90), 1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"failed to write {path}")


def write_coverage_overview(path: Path, config: dict, layouts: list[dict], bins: int = 4) -> dict:
    """Draw per-object occupancy counts over the shared spawn region."""
    import cv2

    bounds = np.asarray(config["spawn"]["center_bounds_xy_m"], dtype=float)
    panel, top = 620, 64
    canvas = np.full((2 * panel + top, 2 * panel, 3), 245, dtype=np.uint8)
    cv2.putText(canvas, "Planned center coverage (counts per bin)", (16, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2, cv2.LINE_AA)
    stats = {}
    for index, name in enumerate(sorted(config["objects"])):
        row, col = divmod(index, 2)
        x0, y0 = col * panel, top + row * panel
        counts, _, _ = np.histogram2d(
            [layout[name]["pos_xy_m"][0] for layout in layouts],
            [layout[name]["pos_xy_m"][1] for layout in layouts],
            bins=bins, range=bounds,
        )
        stats[name] = {"occupied_bins": int(np.count_nonzero(counts)), "counts": counts.astype(int).tolist()}
        peak = max(1.0, counts.max())
        cell_w, cell_h = panel // bins, panel // bins
        for bx in range(bins):
            for by in range(bins):
                value = counts[bx, by]
                shade = int(245 - 170 * value / peak)
                x1, y1 = x0 + bx * cell_w, y0 + (bins - 1 - by) * cell_h
                cv2.rectangle(canvas, (x1, y1), (x1 + cell_w, y1 + cell_h),
                              (shade, shade, 255 if value else 235), -1)
                cv2.rectangle(canvas, (x1, y1), (x1 + cell_w, y1 + cell_h), (160, 160, 160), 1)
                cv2.putText(canvas, str(int(value)), (x1 + 10, y1 + 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(canvas, f"{name}  bins={stats[name]['occupied_bins']}/{bins * bins}",
                    (x0 + 10, y0 + panel - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (30, 30, 30), 2, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"failed to write {path}")
    return stats


def write_layout_plan(config: dict, sizes_m: dict, asset_root: Path, out: Path,
                      pool_size: int, count: int) -> dict:
    """Build the plan, the overview images, and a summary in one directory."""
    plan = select_layout_plan(config, sizes_m, pool_size, count, preferred_seeds=(219, 2, 8, 9))
    layouts = plan.pop("layouts")
    episodes = plan["episodes"]
    document = {
        "evidence_kind": "bus_table_layout_plan",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": "configs/bus_table_scene.json",
        "asset_root": str(asset_root),
        "pool_size": pool_size,
        "selected_count": len(episodes),
        "selection": "balanced per-object center/yaw bins with feature-distance tie-break",
        "preferred_seeds": [219, 2, 8, 9],
        "bounds_xy_m": config["spawn"]["center_bounds_xy_m"],
        "divide_y_m": config["spawn"]["divide_y_m"],
        "table": config["table"],
        "basket": {"pos_xy": config["basket"]["pos_xy"],
                   "half_extents_m": footprint_half_extents(sizes_m["basket"], config["basket"]["yaw_deg"]).tolist()},
        "sizes_m": sizes_m,
        "episodes": episodes,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "layout_plan.json").write_text(json.dumps(document, indent=2) + "\n")
    overview_layouts = [
        {name: {"pos_xy_m": list(pose.pos_xy_m), "yaw_deg": pose.yaw_deg} for name, pose in layout.items()}
        for layout in layouts
    ]
    write_layout_overview(out / "layout_overview.png", config, sizes_m, overview_layouts,
                          "Planned starting centers")
    coverage = write_coverage_overview(out / "layout_coverage.png", config, overview_layouts)
    summary = {
        "generated": document["generated"],
        "pool_size": pool_size,
        "selected_count": len(episodes),
        "split_counts": {split: sum(row["split"] == split for row in episodes)
                         for split in ("train", "test")},
        "cell_counts": {
            f"{cell[0]}{cell[1]}": sum(tuple(row["cell"]) == cell for row in episodes)
            for cell in ((0, 0), (0, 1), (1, 0), (1, 1))
        },
        "coverage": coverage,
        "seeds": [row["seed"] for row in episodes],
    }
    (out / "layout_plan_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _features(contract_path: Path, width: int, height: int) -> tuple[dict, tuple[str, ...]]:
    contract = runpy.run_path(str(contract_path))
    names = tuple(contract["ACTION_NAMES"])
    image = {"dtype": "video", "shape": (height, width, 3), "names": ["height", "width", "channels"]}
    state = {"dtype": "float32", "shape": (len(names),), "names": list(names)}
    return {
        "observation.state": dict(state),
        "action": dict(state),
        **{f"observation.images.{name}": dict(image) for name in contract["CAMERA_NAMES"]},
    }, names


def collect(args) -> dict:
    """Record a slice of the layout plan into one LeRobot v3 dataset."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.utils import write_info

    config = json.loads(args.config.read_text())
    asset_root = args.asset_root.resolve()
    sizes_m = load_sizes(config, asset_root)
    plan = json.loads(args.plan.read_text())
    selected = plan["episodes"][args.worker_index::args.workers]
    if args.limit is not None:
        selected = selected[:args.limit]
    if not selected:
        raise SystemExit("this worker has no planned episodes")
    kinematics_type = runpy.run_path(str(args.kinematics))["Kinematics"]
    cameras = [name for name in ("front", "wrist") if name in config["cameras"]]
    if set(cameras) != {"front", "wrist"}:
        raise SystemExit("the bus-table config must define front and wrist cameras")
    features, names = _features(args.reference_contract, args.width, args.height)
    if tuple(names) != ("joint1.pos", "joint2.pos", "joint3.pos", "joint4.pos", "joint5.pos",
                        "joint6.pos", "joint7.pos", "gripper.pos"):
        raise SystemExit(f"unexpected state names: {names}")
    dataset_root = args.out / "lerobot_v3"
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "attempts.jsonl").write_text("")
    writer = LeRobotDataset.create(
        args.repo_id, args.fps, features, root=dataset_root,
        robot_type="litearm_grip_camera", vcodec="h264", streaming_encoding=True,
        encoder_threads=args.encoder_threads,
    )
    traces = args.out / "traces"
    traces.mkdir(exist_ok=True)
    accepted, rejected = [], []
    option = capture_option(operator=False)
    deadline = args.deadline
    signal.signal(signal.SIGALRM, _timeout_handler)
    for episode, planned in enumerate(selected):
        if time.time() >= deadline:
            print(f"stop before episode {episode}: deadline reached", flush=True)
            break
        seed = planned["seed"]
        started = time.monotonic()
        failure = None
        layout = None
        trace = {"time": [], "state": [], "action": [], "phase": [], "object": [],
                 "tcp": [], "force": [], "qpos": []}
        next_frame = 0
        renderer = None
        pilot = None
        plan_picks = []
        signal.alarm(int(args.episode_timeout_s))
        try:
            xml, assets = build_scene_xml(config, asset_root, args.robot_xml, seed=seed)
            model = mujoco.MjModel.from_xml_string(xml)
            model.vis.global_.offwidth = max(args.width, model.vis.global_.offwidth)
            model.vis.global_.offheight = max(args.height, model.vis.global_.offheight)
            data = mujoco.MjData(model)
            reset_scene(model, data, config, assets["layout"])
            layout = {name: {"pos_xy_m": list(pose.pos_xy_m), "yaw_deg": pose.yaw_deg}
                      for name, pose in assets["layout"].items()}
            for name in ITEMS:
                planned_layout = planned["layout"][name]
                if (np.linalg.norm(np.asarray(layout[name]["pos_xy_m"]) - planned_layout["pos_xy_m"]) > 1e-6
                        or abs(layout[name]["yaw_deg"] - planned_layout["yaw_deg"]) > 1e-6):
                    raise ValueError(f"seed {seed} no longer matches the planned layout for {name}")
            renderer = mujoco.Renderer(model, args.height, args.width)

            def observe(phase, body_id, data, command, forces):
                nonlocal next_frame
                if data.time + 1e-9 < next_frame / args.fps:
                    return
                images = {}
                for camera in cameras:
                    renderer.update_scene(data, camera=camera, scene_option=option)
                    images[f"observation.images.{camera}"] = renderer.render()
                state = np.r_[data.qpos[:7], data.qpos[7]].astype(np.float32)
                action = np.asarray(command, dtype=np.float32)
                writer.add_frame({
                    **images, "observation.state": state, "action": action, "task": TASK,
                })
                trace["time"].append(float(data.time))
                trace["state"].append(state)
                trace["action"].append(action)
                trace["phase"].append(phase)
                trace["object"].append("" if body_id is None else model.body(int(body_id)).name)
                trace["tcp"].append(data.site("tcp").xpos.copy())
                trace["force"].append(np.asarray(forces, dtype=float))
                trace["qpos"].append(data.qpos.copy())
                next_frame += 1

            kin = kinematics_type(model, mujoco.MjData(model), ee_site_name="tcp", n_joints=7)
            pilot = BusTablePilot(model, data, config, kin, observe)
            observe("reset", None, data, pilot.command, pilot.forces)
            pilot.prepare()
            plan_picks = pilot.plan_episode(ITEMS, sizes_m)
            for pick in plan_picks:
                pilot.pick(pick)
            pilot.finish(plan_picks, timeout_s=1.8)
        except (PilotError, EpisodeTimeout, ValueError, KeyError, OSError) as error:
            failure = str(error)
        finally:
            signal.alarm(0)
            if renderer is not None:
                renderer.close()

        elapsed = time.monotonic() - started
        row = {
            "episode": episode, "seed": seed, "split": planned["split"], "cell": planned["cell"],
            "plan_index": planned["plan_index"], "layout": layout,
            "success": failure is None, "failure": failure,
            "simulation_time_s": float(trace["time"][-1]) if trace["time"] else 0.0,
            "frames": len(trace["time"]), "wall_time_s": elapsed,
            "order": [pick.name for pick in plan_picks],
            "events": [] if pilot is None else list(pilot.events),
        }
        if failure is None:
            writer.save_episode()
            name = traces / f"episode_{episode:04d}.npz"
            np.savez_compressed(
                name, time=np.asarray(trace["time"], dtype=np.float32),
                state=np.asarray(trace["state"], dtype=np.float32),
                action=np.asarray(trace["action"], dtype=np.float32),
                phase=np.asarray(trace["phase"]), object=np.asarray(trace["object"], dtype=str),
                tcp=np.asarray(trace["tcp"]), force=np.asarray(trace["force"]),
                qpos=np.asarray(trace["qpos"]), order=np.asarray(row["order"], dtype=str),
                events=json.dumps(row["events"]), layout=json.dumps(layout),
                seed=seed, split=planned["split"],
            )
            row["trace"] = str(name)
            accepted.append(row)
            print(f"accepted {len(accepted):04d} plan={planned['plan_index']:04d} seed={seed} "
                  f"frames={row['frames']} sim={row['simulation_time_s']:.2f}s wall={elapsed:.1f}s", flush=True)
        else:
            if writer.episode_buffer is not None:
                writer.clear_episode_buffer()
            rejected.append(row)
            print(f"rejected plan={planned['plan_index']:04d} seed={seed} wall={elapsed:.1f}s: {failure}",
                  flush=True)
        with (args.out / "attempts.jsonl").open("a") as handle:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
        summary = {
            "repo_id": args.repo_id, "worker_index": args.worker_index, "workers": args.workers,
            "seed_source": plan["generated"], "fps": args.fps,
            "image_size_wh": [args.width, args.height], "task": TASK,
            "state_names": list(names), "state_units": STATE_UNITS, "action_units": ACTION_UNITS,
            "cameras": cameras, "camera_specs": {name: config["cameras"][name] for name in cameras},
            "accepted": accepted, "rejected": rejected,
            "total_frames": writer.meta.total_frames, "total_episodes": writer.meta.total_episodes,
        }
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    writer.finalize()
    write_info(writer.meta.info, dataset_root)
    summary = {
        "repo_id": args.repo_id, "worker_index": args.worker_index, "workers": args.workers,
        "seed_source": plan["generated"], "fps": args.fps,
        "image_size_wh": [args.width, args.height], "task": TASK,
        "state_names": list(names), "state_units": STATE_UNITS, "action_units": ACTION_UNITS,
        "cameras": cameras, "camera_specs": {name: config["cameras"][name] for name in cameras},
        "accepted": accepted, "rejected": rejected,
        "total_frames": writer.meta.total_frames, "total_episodes": writer.meta.total_episodes,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
