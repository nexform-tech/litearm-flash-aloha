#!/usr/bin/env python3
"""Build a read-only episode, pose, and coverage inventory for Bus Table data."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys

os.environ.setdefault("MUJOCO_GL", "disable")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from occlusion_masking.simulation.bus_table import build_scene_xml  # noqa: E402

CAMERAS = ("front", "wrist")
WORLD_BINS = np.arange(-180, 181, 15)
AXIS_BINS = np.arange(-90, 91, 15)
STATUS_LABELS = {"physics_passed": "accepted", "fast_failed": "fast_failed",
                 "rejected": "rejected", "error": "error"}
OBSERVATIONS = ("initial", "close_end", "open_start", "settled_sample")


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def canonical_hash(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def file_hash(path):
    checksum = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def tree_hash(root):
    root = root.resolve()
    return canonical_hash({str(path.relative_to(root)): file_hash(path)
                           for path in root.rglob("*") if path.is_file()})


def wrap(angle, period=360):
    return (angle + period / 2) % period - period / 2


def layout_id(scene_id, layout):
    normalized = {}
    for name, pose in layout.items():
        x, y = (round(value, 6) + 0.0 for value in pose["pos_xy_m"])
        yaw = round(wrap(pose["yaw_deg"]), 6) + 0.0
        normalized[name] = [x, y, -180.0 if yaw == 180.0 else yaw]
    return canonical_hash([scene_id, normalized])


def get_trace(dataset, run, row):
    path = Path(row["trace"])
    for candidate in (dataset / path, run / path):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"missing trace for episode {row['dataset_episode']}: {path}")


def pose_data(data, model, qpos, item, spec, size, image_wh):
    body = data.body(item)
    rotation = body.xmat.reshape(3, 3)
    xyz = qpos[:3]
    yaw = math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))
    roll = math.degrees(math.atan2(rotation[2, 1], rotation[2, 2]))
    pitch = math.degrees(math.atan2(-rotation[2, 0], math.hypot(rotation[0, 0], rotation[1, 0])))
    # The mesh X extent spans the spoon and the two plate ears. The mug handle lies on -Y.
    height = size[2] * (0.8 if item == "plate" else 0.5)
    center = [0., 0., height]
    local = [center]
    if item in ("spoon", "plate"):
        local.extend(([-0.44 * size[0], 0, height], [0.44 * size[0], 0, height]))
    elif item == "mug":
        center[:2] = spec["grasp"]["rim"]["center_xy_m"]
        local.extend((center, [center[0], -0.43 * size[1], height]))
    points = np.asarray(local) @ rotation.T + xyz
    width, pixel_height = image_wh
    cameras = {}
    for name in CAMERAS:
        cam_id = model.camera(name).id
        camera_rotation = data.cam_xmat[cam_id].reshape(3, 3)
        translated = (points - data.cam_xpos[cam_id]) @ camera_rotation
        depth = -translated[:, 2]
        focal = pixel_height / (2 * math.tan(math.radians(model.cam_fovy[cam_id] / 2)))
        uv = None
        if (depth > 0.0).all():
            uv = translated[:, :2] * np.array([focal, -focal]) / depth[:, None]
            uv += np.array([width / 2, pixel_height / 2])
        in_frame = uv is not None and 0 <= uv[0, 0] < width and 0 <= uv[0, 1] < pixel_height
        axis, heading, segment = None, None, None
        if uv is not None and len(uv) == 3 and np.linalg.norm(uv[2] - uv[1]) > 1e-6:
            dx, dy = uv[2] - uv[1]
            angle = math.degrees(math.atan2(dy, dx))
            axis = float(wrap(angle, 180)) if item in ("spoon", "plate") else None
            heading = float(wrap(angle)) if item in ("spoon", "mug") else None
            segment = uv[1:].tolist()
        cameras[name] = {
            "center_uv_px": uv[0].tolist() if uv is not None else None,
            "center_depth_m": float(depth[0]), "center_in_frame": bool(in_frame),
            "axis_deg": axis, "heading_deg": heading, "segment_uv_px": segment,
        }
    return {"xyz_world_m": xyz.tolist(), "quat_world_wxyz": qpos[3:].tolist(),
            "rpy_world_deg": [roll, pitch, yaw], "cameras": cameras}


def phase_runs(phases, time, fps):
    changes = np.r_[0, np.flatnonzero(phases[1:] != phases[:-1]) + 1, len(phases)]
    return [{"phase": str(phases[start]), "frames": [int(start), int(stop)],
             "first_sample_s": float(time[start]), "sample_count_duration_s": float((stop - start) / fps)}
            for start, stop in zip(changes[:-1], changes[1:], strict=True)]


def stats(values):
    array = np.asarray(values, dtype=float)
    if not array.size:
        return None
    p05, median, p95 = np.quantile(array, [0.05, 0.5, 0.95])
    return {"count": len(array), "min": float(array.min()), "p05": float(p05),
            "median": float(median), "p95": float(p95), "max": float(array.max())}


def angular_stats(values, edges):
    if not values:
        return None
    period = edges[-1] - edges[0]
    values = np.asarray(wrap(np.asarray(values), period), dtype=float)
    angles = np.sort(values)
    gaps = np.diff(np.r_[angles, angles[0] + period])
    direction = np.exp(2j * np.pi * values / period).mean()
    resultant = float(abs(direction))
    circular_mean = float(wrap(np.angle(direction) * period / (2 * np.pi), period)) if resultant > 1e-9 else None
    return {**stats(values), "period_deg": int(period), "shortest_covering_arc_deg": float(period - gaps.max()),
            "circular_mean_deg": circular_mean, "resultant_length": resultant,
            "bin_edges_deg": edges.tolist(), "bin_counts": np.histogram(values, bins=edges)[0].tolist()}


def frame_metrics(trace, time):
    state, action = trace["state"], trace["action"]
    force = trace["force"]
    displacement = np.diff(trace["tcp"], axis=0)
    steps = np.diff(time)
    distance = np.linalg.norm(displacement, axis=1)
    return {
        "tcp_path_m": float(distance.sum()), "tcp_max_sampled_speed_m_s": float((distance / steps).max()),
        "state_min": state.min(axis=0).tolist(), "state_max": state.max(axis=0).tolist(),
        "action_min": action.min(axis=0).tolist(), "action_max": action.max(axis=0).tolist(),
        "max_sampled_state_rate": np.max(np.abs(np.diff(state, axis=0) / steps[:, None]), axis=0).tolist(),
        "state_action_rms_difference": np.sqrt(np.mean(np.square(state - action), axis=0)).tolist(),
        "pad_force_peak_n_right_left": force.max(axis=0).tolist(),
        "sample_interval_s": stats(steps),
    }


def analyze_episode(row, native, frames, trace_path, context):
    model, data, config, sizes, image_wh, fps = context
    count = native["length"]
    assert count == row["frames"] and row["dataset_episode"] == native["episode_index"]
    with np.load(trace_path, allow_pickle=False) as trace:
        qpos, time, phases = trace["qpos"], trace["time"].astype(float), trace["phase"]
        assert len(time) == count == len(qpos) and qpos.shape[1] == model.nq
        assert np.all(np.isfinite(qpos)) and np.all(np.diff(time) > 0)
        for key, key_in_trace in (("observation.state", "state"), ("action", "action")):
            vectors = frames[key].combine_chunks().flatten().to_numpy().reshape(count, 8)
            np.testing.assert_array_equal(vectors, trace[key_in_trace])
        np.testing.assert_array_equal(frames["episode_index"].to_numpy(), np.full(count, row["dataset_episode"]))
        np.testing.assert_array_equal(frames["frame_index"].to_numpy(), np.arange(count))
        np.testing.assert_array_equal(frames["timestamp"].to_numpy(), (np.arange(count) / fps).astype(np.float32))
        assert int(trace["seed"]) == row["seed"]
        time_error = float(np.max(np.abs(time - np.arange(count) / fps)))
        assert time_error <= model.opt.timestep + 5e-6
        segments = phase_runs(phases, time, fps)
        closed = [segment for segment in segments if segment["phase"] == "close"]
        opened = [segment for segment in segments if segment["phase"] == "open"]
        assert len(closed) == len(opened) == len(config["objects"]) == 4 and phases[-1] == "settle"
        names = sorted(config["objects"])
        addresses = {name: int(model.joint(f"{name}_free").qposadr[0]) for name in names}
        heights = qpos[:, np.array(list(addresses.values())) + 2]
        objects = []
        for rank, (close, opening) in enumerate(zip(closed, opened, strict=True), 1):
            start, stop = close["frames"]
            release = opening["frames"][0]
            assert start < stop <= release
            change = heights[start:release + 1].max(axis=0) - heights[start]
            name = names[int(change.argmax())]
            highest, runner_up = np.sort(change)[-2:][::-1]
            assert highest >= 0.020 and highest - runner_up >= 0.020
            address = addresses[name]
            phases_of_interest = (0, stop - 1, release, count - 1)
            observations = {}
            for observation, frame in zip(OBSERVATIONS, phases_of_interest, strict=True):
                data.qpos[:] = qpos[frame]
                mujoco.mj_fwdPosition(model, data)
                observations[observation] = {
                    "frame": frame, "sim_time_s": float(time[frame]),
                    **pose_data(data, model, qpos[frame, address:address + 7], name,
                                config["objects"][name], sizes[name], image_wh),
                }
            initial, settled = observations["initial"], observations["settled_sample"]
            expected = row["layout"][name]
            np.testing.assert_allclose(initial["xyz_world_m"][:2], expected["pos_xy_m"], atol=1e-6, rtol=0)
            assert abs(wrap(initial["rpy_world_deg"][2] - expected["yaw_deg"])) < 1e-6
            basket = data.body("basket")
            xyz_basket = (np.asarray(settled["xyz_world_m"]) - basket.xpos) @ basket.xmat.reshape(3, 3)
            objects.append({
                "object": name, "grasp_rank": rank, **observations,
                "lift_height_m": float(highest), "lift_separation_from_next_item_m": float(highest - runner_up),
                "close_phase_frames": close["frames"], "open_phase_frames": opening["frames"],
                "carry_pad_peak_n_right_left": trace["force"][start:release + 1].max(axis=0).tolist(),
                "settled_sample_xyz_basket_m": xyz_basket.tolist(),
                "yaw_change_initial_to_settled_deg": float(wrap(settled["rpy_world_deg"][2] -
                                                                initial["rpy_world_deg"][2])),
                "source_placement": row.get("placements", {}).get(name),
            })
        order = [item["object"] for item in objects]
        assert len(set(order)) == 4 and order == row.get("order", order)
        composed = frame_metrics(trace, time)
    return {
        "episode_index": row["dataset_episode"], "seed": row["seed"], "split": row["split"],
        "status": "accepted", "tasks": native["tasks"],
        "spatial_cell": row["cell"], "source_run": row["source_run"],
        "source_dataset": row.get("source_dataset"),
        "source_dataset_episode": row.get("source_dataset_episode", row["dataset_episode"]),
        "plan_index": row.get("plan_index"), "trace": row["trace"], "trace_sha256": file_hash(trace_path),
        "frames": count, "dataset_frame_range": [native["dataset_from_index"], native["dataset_to_index"]],
        "duration_s": count / fps, "simulation_time_s": row.get("simulation_time_s"),
        "max_sample_clock_error_s": time_error, "max_initial_object_radius_m": max(
            math.hypot(*value["pos_xy_m"]) for value in row["layout"].values()
        ),
        "grasp_order": order, "order_source": row.get("order_source", "inferred_from_lift_in_source_trace"),
        "placement_source": row.get("placement_source", "last_settle_sample_in_source_trace"),
        "control_mode": row.get("control_mode", "scripted_mujoco"),
        "planner": {key: row.get(key) for key in ("route_search", "plan", "planning_cpu_s",
                                                 "planning_budget_cpu_s", "risk_tier",
                                                 "carry_knot_joint_speeds_rad_s")},
        "events": row.get("events"), "motion": composed, "phases": segments,
        "objects": objects,
    }


def read_inputs(run, source_paths):
    path = run / "merge_manifest.json"
    dataset = run / "lerobot_v3"
    if source_paths is None and path.exists():
        source_paths = [Path(row["path"]) for row in read_json(path)["source_collections"]]
    if source_paths is None:
        source_paths = [run / "collection.json"]
    sources = {}
    for source in source_paths:
        source = source.resolve()
        collection = read_json(source)
        # Archived collections and plans can travel together in a named source directory.
        local_plan = source.parent / "layout_plan.json"
        plan = local_plan if local_plan.is_file() else source.parent / collection["plan"]
        if source.parent.name in sources:
            raise ValueError(f"duplicate source run name: {source.parent.name}")
        sources[source.parent.name] = (source, collection, plan, read_json(plan))
    catalog = dataset / "meta/bus_table_episodes.jsonl"
    if catalog.is_file():
        rows = [json.loads(line) for line in catalog.read_text().splitlines()]
    else:
        source_run = next(iter(sources))
        rows = [{**row, "source_run": source_run} for row in sources[source_run][1]["accepted"]]
    return dataset, list(sources.values()), sorted(rows, key=lambda row: row["dataset_episode"])


def attempt_ledger(sources, scene_id, episodes):
    accepted = {(row["source_run"], row["seed"]): row["episode_index"] for row in episodes}
    candidates, done = {}, set()
    attempts = []
    for path, collection, _, plan in sources:
        source_run = path.parent.name
        for planned in plan["episodes"]:
            seed = planned["seed"]
            previous = candidates.setdefault(seed, planned)
            if layout_id(scene_id, previous["layout"]) != layout_id(scene_id, planned["layout"]):
                raise ValueError(f"seed {seed} maps to multiple layouts across the input plans")
        for key in ("accepted", "rejected"):
            for row in collection[key]:
                seed = row["seed"]
                planned = candidates[seed]
                actual = row.get("layout") or planned["layout"]
                geometry = layout_id(scene_id, actual)
                assert geometry == layout_id(scene_id, planned["layout"])
                status = "accepted" if key == "accepted" else STATUS_LABELS.get(row.get("status"), "rejected")
                episode_index = accepted.get((source_run, seed))
                assert (status == "accepted") == (episode_index is not None)
                attempts.append({
                    "seed": seed, "layout_id": geometry, "source_run": source_run,
                    "source_collection": str(path), "plan_index": row["plan_index"], "split": row["split"],
                    "spatial_cell": row["cell"], "status": status, "episode_index": episode_index,
                    "failure": row.get("failure"), "stage": row.get("stage"), "layout": actual,
                    "physics_wall_s": row.get("physics_wall_s", row.get("wall_time_s")),
                    "planning_cpu_s": row.get("planning_cpu_s"),
                    "planning_budget_cpu_s": row.get("planning_budget_cpu_s"),
                    "ik_prefixes_checked": (row.get("route_search") or {}).get("ik_prefixes_checked"),
                    "physics_routes_checked": (row.get("route_search") or {}).get("physics_routes_checked"),
                })
                done.add(seed)
    for seed, planned in candidates.items():
        if seed not in done:
            attempts.append({
                "seed": seed, "layout_id": layout_id(scene_id, planned["layout"]), "source_run": None,
                "source_collection": None, "plan_index": planned["plan_index"], "split": planned["split"],
                "spatial_cell": planned["cell"], "status": "pending", "episode_index": None, "failure": None,
                "stage": None, "layout": planned["layout"], "physics_wall_s": None, "planning_cpu_s": None,
                "planning_budget_cpu_s": None, "ik_prefixes_checked": None, "physics_routes_checked": None,
            })
    assert sum(row["status"] == "accepted" for row in attempts) == len(accepted)
    return sorted(attempts, key=lambda row: (row["seed"], row["source_run"] or "")), len(candidates)


def flatten_objects(episodes):
    rows = []
    for episode in episodes:
        for item in episode["objects"]:
            row = {key: episode[key] for key in ("episode_index", "seed", "split", "source_run",
                                                  "spatial_cell", "layout_id")}
            row.update({key: item[key] for key in ("object", "grasp_rank", "lift_height_m",
                                                   "yaw_change_initial_to_settled_deg",
                                                   "settled_sample_xyz_basket_m")})
            for phase in OBSERVATIONS:
                pose = item[phase]
                row[f"{phase}_frame"] = pose["frame"]
                for suffix, value in zip(("roll", "pitch", "yaw"), pose["rpy_world_deg"], strict=True):
                    row[f"{phase}_{suffix}_world_deg"] = value
                for suffix, value in zip(("x", "y", "z"), pose["xyz_world_m"], strict=True):
                    row[f"{phase}_{suffix}_world_m"] = value
                row[f"{phase}_quat_world_wxyz"] = pose["quat_world_wxyz"]
                for camera in CAMERAS:
                    camera_view = pose["cameras"][camera]
                    for key in ("axis_deg", "heading_deg", "center_uv_px", "center_depth_m", "center_in_frame"):
                        row[f"{phase}_{camera}_{key}"] = camera_view[key]
            rows.append(row)
    return rows


def coverage(episodes, objects, attempts, config):
    out = {}
    for group in ("all", "train", "test"):
        chosen = [row for row in episodes if group == "all" or row["split"] == group]
        candidates = [row for row in attempts if (group == "all" or row["split"] == group)
                      and row["status"] != "pending"]
        items = {}
        for name, spec in config["objects"].items():
            selected = [row for row in objects if row["object"] == name and (group == "all" or row["split"] == group)]
            yaws = [row["initial_yaw_world_deg"] for row in selected]
            ax = [row["initial_front_axis_deg"] for row in selected if row["initial_front_axis_deg"] is not None]
            heading = [row["initial_front_heading_deg"] for row in selected
                       if row["initial_front_heading_deg"] is not None]
            x_bounds, y_bounds = config["spawn"]["center_bounds_xy_m"]
            edges_x, edges_y = np.linspace(*x_bounds, 5), np.linspace(*y_bounds, 5)
            grid = np.histogram2d([row["initial_x_world_m"] for row in selected],
                                 [row["initial_y_world_m"] for row in selected],
                                 bins=(edges_x, edges_y))[0]
            attempted_yaws = [wrap(row["layout"][name]["yaw_deg"]) for row in candidates]
            accepted_yaws = [wrap(row["layout"][name]["yaw_deg"])
                             for row in candidates if row["status"] == "accepted"]
            accepted_xyz = [row["settled_sample_xyz_basket_m"] for row in selected]
            attempts_per_bin = np.histogram(attempted_yaws, bins=WORLD_BINS)[0]
            accepts_per_bin = np.histogram(accepted_yaws, bins=WORLD_BINS)[0]
            candidate_coordinates = np.asarray([[
                *row["layout"][name]["pos_xy_m"], yaw,
            ] for row, yaw in zip(candidates, attempted_yaws, strict=True)]).reshape(-1, 3)
            accepted_coordinates = np.asarray([[
                row["initial_x_world_m"], row["initial_y_world_m"], wrap(row["initial_yaw_world_deg"]),
            ] for row in selected]).reshape(-1, 3)
            grid_attempts = np.histogramdd(candidate_coordinates, bins=(edges_x, edges_y, WORLD_BINS))[0]
            grid_accepts = np.histogramdd(accepted_coordinates, bins=(edges_x, edges_y, WORLD_BINS))[0]
            items[name] = {
                "configured_initial_yaw_world_deg": [spec["yaw_deg"] - spec["yaw_jitter_deg"],
                                                       spec["yaw_deg"] + spec["yaw_jitter_deg"]],
                "initial_yaw_world_deg": angular_stats(yaws, WORLD_BINS),
                "initial_front_axis_deg": angular_stats(ax, AXIS_BINS),
                "initial_front_heading_deg": angular_stats(heading, WORLD_BINS),
                "initial_front_axis_abs_le_15_count": sum(abs(angle) <= 15 for angle in ax) if ax else None,
                "initial_xy_4x4": {"x_edges_m": edges_x.tolist(), "y_edges_m": edges_y.tolist(),
                                   "counts_x_then_y": grid.astype(int).tolist(),
                                   "occupied_bins": int(np.count_nonzero(grid))},
                "yaw_attempt_and_accept_counts": {
                    "edges_deg": WORLD_BINS.tolist(), "attempted": attempts_per_bin.tolist(),
                    "accepted": accepts_per_bin.tolist(),
                    "acceptance_rate": [int(good) / int(total) if total else None
                                        for good, total in zip(accepts_per_bin, attempts_per_bin, strict=True)],
                },
                "initial_xy_yaw_counts": {
                    "x_edges_m": edges_x.tolist(), "y_edges_m": edges_y.tolist(), "yaw_edges_deg": WORLD_BINS.tolist(),
                    "attempted_x_y_yaw": grid_attempts.astype(int).tolist(),
                    "accepted_x_y_yaw": grid_accepts.astype(int).tolist(),
                    "attempted_nonempty_cells": int(np.count_nonzero(grid_attempts)),
                    "accepted_nonempty_cells": int(np.count_nonzero(grid_accepts)),
                },
                "settled_yaw_world_deg": angular_stats([row["settled_sample_yaw_world_deg"] for row in selected],
                                                       WORLD_BINS),
                "settled_basket_xyz_m": [stats([coord[i] for coord in accepted_xyz]) for i in range(3)],
                "close_end_wrist_center_in_frame": sum(row["close_end_wrist_center_in_frame"] for row in selected),
            }
        out[group] = {
            "episodes": len(chosen), "frames": sum(row["frames"] for row in chosen),
            "attempt_status_counts": dict(Counter(row["status"] for row in candidates)),
            "accepted_spatial_cells": dict(Counter("".join(map(str, row["spatial_cell"])) for row in chosen)),
            "grasp_order_counts": dict(Counter(",".join(row["grasp_order"]) for row in chosen)),
            "duration_s": stats([row["duration_s"] for row in chosen]),
            "tcp_path_m": stats([row["motion"]["tcp_path_m"] for row in chosen]),
            "items": items,
        }
    return out


def near_layout_pairs(catalog):
    names = sorted(catalog[0]["layout"])
    coordinates = np.array([[row["layout"][name]["pos_xy_m"] for name in names] for row in catalog])
    yaws = np.array([[row["layout"][name]["yaw_deg"] for name in names] for row in catalog])
    # Compare one reset against the matrix at a time so memory grows with episode count.
    pairs = []
    for a in range(len(catalog) - 1):
        maximum_distance = np.linalg.norm(coordinates[a + 1:] - coordinates[a], axis=2).max(axis=1)
        maximum_rotation = np.abs(wrap(yaws[a + 1:] - yaws[a])).max(axis=1)
        for offset in np.flatnonzero((maximum_distance <= .005) & (maximum_rotation <= 3)):
            pairs.append([a, a + 1 + int(offset)])
    return pairs


def media_offset(info, native, camera):
    key = f"observation.images.{camera}"
    prefix = f"videos/{key}"
    return {
        "path": info["video_path"].format(video_key=key, chunk_index=native[f"{prefix}/chunk_index"],
                                          file_index=native[f"{prefix}/file_index"]),
        "from_s": native[f"{prefix}/from_timestamp"], "to_s": native[f"{prefix}/to_timestamp"],
    }


def write_orientation_examples(path, dataset, episodes):
    import av
    import cv2

    panels = []
    for name in ("spoon", "plate"):
        options = [(episode, item) for episode in episodes for item in episode["objects"]
                   if item["object"] == name and item["initial"]["cameras"]["front"]["axis_deg"] is not None]
        if not options:
            continue
        options.sort(key=lambda pick: pick[1]["initial"]["cameras"]["front"]["axis_deg"])
        row = []
        for episode, item in (options[0], options[-1]):
            view = item["initial"]["cameras"]["front"]
            video = episode["media"]["front"]
            with av.open(str(dataset / video["path"])) as container:
                stream = container.streams.video[0]
                container.seek(round(video["from_s"] / float(stream.time_base)), stream=stream)
                for frame in container.decode(video=0):
                    if abs(frame.time - video["from_s"]) <= 0.001:
                        image = frame.to_ndarray(format="bgr24")
                        break
                    if frame.time > video["from_s"] + 0.001:
                        raise ValueError(f"missing first RGB frame for episode {episode['episode_index']}")
                else:
                    raise ValueError(f"missing first RGB frame for episode {episode['episode_index']}")
            a, b = np.rint(view["segment_uv_px"]).astype(int)
            cv2.line(image, a, b, (27, 30, 34), 5, cv2.LINE_AA)
            cv2.line(image, a, b, (90, 215, 250), 2, cv2.LINE_AA)
            for point in (a, b):
                cv2.circle(image, point, 4, (90, 215, 250), -1, cv2.LINE_AA)
            image = cv2.copyMakeBorder(image, 48, 0, 0, 0, cv2.BORDER_CONSTANT, value=(37, 34, 32))
            text = (f"{name.title()}  ep {episode['episode_index']}  |  "
                    f"yaw {item['initial']['rpy_world_deg'][2]:+.1f} deg  |  axis {view['axis_deg']:+.1f} deg")
            cv2.putText(image, text, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (237, 235, 228), 1, cv2.LINE_AA)
            row.append(image)
        panels.append(np.hstack(row))
    if panels and not cv2.imwrite(str(path), np.vstack(panels)):
        raise OSError(f"could not write {path}")


def build(args):
    run = args.run.resolve()
    dataset, sources, rows = read_inputs(run, args.source_collection)
    info = read_json(dataset / "meta/info.json")
    native_rows = sorted(pq.read_table(dataset / "meta/episodes").to_pylist(), key=lambda row: row["episode_index"])
    frames = pq.read_table(dataset / "data", columns=[
        "index", "episode_index", "frame_index", "timestamp", "observation.state", "action",
    ])
    assert len(rows) == len(native_rows) == info["total_episodes"]
    assert sum(row["length"] for row in native_rows) == info["total_frames"]
    np.testing.assert_array_equal(frames["index"].to_numpy(), np.arange(info["total_frames"]))
    plan = sources[-1][3]
    config_path = args.config or dataset / "meta/bus_table_scene.json"
    if not config_path.is_file() and args.config is None:
        config_path = Path(plan["config"])
    config = read_json(config_path)
    asset_root = args.asset_root or Path(plan["asset_root"])
    robot_xml = args.robot_xml or Path(plan.get("robot_xml",
                             ROOT.parent / "litearm-vla-sim/isaac_usd/mjcf/litearm7_gripper.xml"))
    image = info["features"]["observation.images.front"]["shape"]
    image_wh = [image[1], image[0]]
    for camera in CAMERAS:
        assert info["features"][f"observation.images.{camera}"]["shape"] == image
    scene_objects = {name: {key: value for key, value in spec.items()
                            if key not in ("pos_xy", "xy_jitter_m", "yaw_deg", "yaw_jitter_deg")}
                     for name, spec in config["objects"].items()}
    archive_manifest = run / "merge_manifest.json"
    if archive_manifest.is_file():
        observed_cameras = read_json(archive_manifest)["camera_specs"]
        assert all(config["cameras"][name] == value for name, value in observed_cameras.items())
    if "config_sha256" in plan:
        assert file_hash(config_path) == plan["config_sha256"]
    asset_hashes = {name: tree_hash(asset_root / name) for name in (*config["objects"], "basket")}
    scene_spec = {"table": config["table"], "robot": config["robot"], "basket": config["basket"],
                  "objects": scene_objects, "cameras": config["cameras"], "asset_hashes": asset_hashes,
                  "robot_xml_sha256": file_hash(robot_xml), "robot_meshes_sha256": tree_hash(robot_xml.parent / "meshes"),
                  "scene_builder_sha256": file_hash(ROOT / "src/occlusion_masking/simulation/bus_table.py"),
                  "fps": info["fps"], "image_wh": image_wh}
    scene_id = canonical_hash(scene_spec)
    sampler_id = canonical_hash([scene_id, config["spawn"], {
        name: [spec["pos_xy"], spec["yaw_deg"], spec["yaw_jitter_deg"]] for name, spec in config["objects"].items()
    }])
    xml, layout_data = build_scene_xml(config, asset_root, robot_xml, seed=rows[0]["seed"])
    model = mujoco.MjModel.from_xml_string(xml)
    assert all(source[3]["sizes_m"] == layout_data["sizes_m"] for source in sources)
    context = (model, mujoco.MjData(model), config, layout_data["sizes_m"], image_wh, info["fps"])
    episodes = []
    for index, (record, native) in enumerate(zip(rows, native_rows, strict=True)):
        sampled = frames.slice(native["dataset_from_index"], native["length"])
        episode = analyze_episode(record, native, sampled, get_trace(dataset, run, record), context)
        assert index == episode["episode_index"]
        episode.update({"layout_id": layout_id(scene_id, record["layout"]), "sampler_id": sampler_id,
                        "media": {camera: media_offset(info, native, camera) for camera in CAMERAS}})
        episodes.append(episode)
    assert len({row["layout_id"] for row in episodes}) == len(episodes)
    train_cells = {tuple(row["spatial_cell"]) for row in episodes if row["split"] == "train"}
    test_cells = {tuple(row["spatial_cell"]) for row in episodes if row["split"] == "test"}
    assert not (train_cells & test_cells)
    attempted, candidate_count = attempt_ledger(sources, scene_id, episodes)
    for row in attempted:
        row["sampler_id"] = sampler_id
    objects = flatten_objects(episodes)
    summary = coverage(episodes, objects, attempted, config)
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "episodes.jsonl").open("w") as handle:
        for row in episodes:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
    pq.write_table(pa.Table.from_pylist(objects), args.out / "episode_objects.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(attempted), args.out / "attempts.parquet", compression="zstd")
    write_json(args.out / "coverage.json", summary)
    if not args.skip_examples:
        write_orientation_examples(args.out / "orientation_examples.png", dataset, episodes)
    sources_saved = []
    for source, _, plan_file, _ in sources:
        snapshot = args.out / "inputs" / source.parent.name
        snapshot.mkdir(parents=True)
        shutil.copy2(source, snapshot / "collection.json")
        shutil.copy2(plan_file, snapshot / "layout_plan.json")
        sources_saved.append({"path": str(source), "sha256": file_hash(source),
                              "snapshot": str(snapshot.relative_to(args.out)),
                              "layout_plan_sha256": file_hash(plan_file)})
    manifest = {
        "inventory_schema_version": 1, "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": os.path.relpath(dataset, args.out), "dataset_info_sha256": file_hash(dataset / "meta/info.json"),
        "scene_snapshot_sha256": file_hash(config_path), "scene_id": scene_id, "sampler_id": sampler_id,
        "scene_spec": scene_spec, "state_names": info["features"]["observation.state"]["names"],
        "action_names": info["features"]["action"]["names"], "physics_timestep_s": model.opt.timestep,
        "state_units": sources[0][1]["state_units"], "action_units": sources[0][1]["action_units"],
        "episodes": len(episodes), "frames": info["total_frames"], "object_rows": len(objects),
        "native_frames_match_traces": True,
        "plan_seed_count": candidate_count, "attempt_rows_including_pending": len(attempted),
        "attempt_status_counts": dict(Counter(row["status"] for row in attempted)),
        "input_collections": sources_saved,
        "spatial_holdout_cells": [list(cell) for cell in sorted(test_cells)],
        "near_layout_diagnostic": {"all_object_centers_max_distance_m": .005,
                                   "all_object_yaws_max_difference_deg": 3,
                                   "pairs_episode_index": near_layout_pairs(rows)},
        "available_planner_detail_episodes": sum(row["planner"]["route_search"] is not None for row in episodes),
        "inventory_files": sorted(path.name for path in args.out.iterdir()),
    }
    write_json(args.out / "inventory_manifest.json", manifest)
    print(f"{len(episodes)} episodes, {len(objects)} object rows, {len(attempted)} attempts in {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="finalized collection or merged run")
    parser.add_argument("--out", type=Path, required=True, help="fresh inventory directory")
    parser.add_argument("--asset-root", type=Path, help="override archived asset root")
    parser.add_argument("--robot-xml", type=Path, help="override archived robot XML")
    parser.add_argument("--config", type=Path, help="override the archived scene snapshot")
    parser.add_argument("--source-collection", type=Path, action="append",
                        help="supply each archived collection in original order, with its adjacent layout_plan.json")
    parser.add_argument("--skip-examples", action="store_true", help="skip the RGB orientation evidence image")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a fresh directory")
    if args.out.resolve().is_relative_to((args.run / "lerobot_v3").resolve()):
        parser.error("--out must be outside the native dataset")
    build(args)


if __name__ == "__main__":
    main()
