"""Write Flash ALOHA calibration files for the LiteArm renders.

The calibration follows flash-aloha's ``calibration/masking`` layout:

* ``<camera>_intrinsics.npy`` -- pickled dict with ``camera_matrix`` at the
  calibrated image size;
* ``<wrist>_ee_to_camera.npy`` -- 4x4 pose of the wrist camera in its arm's
  end-effector frame;
* ``head_to_robot_base.npz`` -- ``average_transform``, the arm base in the
  overhead camera frame.

Inputs are the paired renders written by ``render_occlusion_matrix.py``: the
metadata holds intrinsics, each manifest holds per-frame joint states and the
USD world camera transforms.  The LiteArm MJCF supplies forward kinematics.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml


def quat_wxyz_to_matrix(q):
    w, x, y, z = np.asarray(q, dtype=np.float64)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def T_from_pose(position, quaternion_wxyz):
    T = np.eye(4)
    T[:3, :3] = quat_wxyz_to_matrix(quaternion_wxyz)
    T[:3, 3] = np.asarray(position, dtype=np.float64).reshape(3)
    return T


def cv_camera_rotation(R_usd):
    """USD camera axes (+X right, +Y up, -Z forward) to OpenCV (+X right, +Y down, +Z forward)."""
    return np.stack([R_usd[:, 0], -R_usd[:, 1], -R_usd[:, 2]], axis=1)


def load_model(model_path):
    import mujoco
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    return mujoco, model, data


def body_pose(mujoco, model, data, qpos, body):
    data.qpos[:7] = np.asarray(qpos, dtype=np.float64)[:7]
    if model.nq >= 9:
        data.qpos[7:9] = 0.0
    mujoco.mj_kinematics(model, data)
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
    T = np.eye(4)
    T[:3, :3] = data.xmat[body_id].reshape(3, 3)
    T[:3, 3] = data.xpos[body_id]
    return T


def rotation_error_deg(a, b):
    c = (np.trace(a[:3, :3].T @ b[:3, :3]) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--overhead", default="flash_overhead")
    parser.add_argument("--wrist", default="flash_wrist")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--reference", default="cal_rear")
    args = parser.parse_args()

    metadata = json.loads((args.render / "render_metadata.json").read_text())
    shape = tuple(metadata["resolution_hw"])  # height, width
    width, height = shape[1], shape[0]
    case_dirs = sorted(path for path in args.render.iterdir()
                       if (path / "manifest.json").is_file())
    reference = args.render / args.reference
    manifest = json.loads((reference / "manifest.json").read_text())
    frame = next(row for row in manifest["frames"] if row.get("joints_rad"))
    calibrations = {}

    overhead_K = np.asarray(metadata["cameras"][args.overhead]["intrinsics"])
    wrist_K = np.asarray(metadata["cameras"][args.wrist]["intrinsics"])
    overhead_usd = np.asarray(frame["cameras"][args.overhead]["T_world_camera_usd"])
    wrist_usd = np.asarray(frame["cameras"][args.wrist]["T_world_camera_usd"])
    overhead_world = np.eye(4)
    overhead_world[:3, :3] = cv_camera_rotation(overhead_usd[:3, :3])
    overhead_world[:3, 3] = overhead_usd[:3, 3]
    wrist_world = np.eye(4)
    wrist_world[:3, :3] = cv_camera_rotation(wrist_usd[:3, :3])
    wrist_world[:3, 3] = wrist_usd[:3, 3]

    # The arm base is the world origin in this USD asset; keep the recorded
    # end-effector pose so the camera extrinsic matches the rendered pixels.
    ee_world = T_from_pose(frame["gripper_xyz_m"], frame["gripper_quat_wxyz"])
    T_cam_base = np.linalg.inv(overhead_world)
    T_ee_camera = np.linalg.inv(ee_world) @ wrist_world

    # Verify forward kinematics and the fixed extrinsics over every frame.
    mujoco, model, data = load_model(args.model)
    fk_pos_err, fk_rot_err, cam_pos_err, cam_rot_err = [], [], [], []
    for case in case_dirs:
        scene = json.loads((case / "manifest.json").read_text())
        for row in scene["frames"]:
            if not row.get("joints_rad") or args.wrist not in row["cameras"]:
                continue
            fk = body_pose(mujoco, model, data, row["joints_rad"], "grip_base_link")
            recorded = T_from_pose(row["gripper_xyz_m"], row["gripper_quat_wxyz"])
            fk_pos_err.append(float(np.linalg.norm(fk[:3, 3] - recorded[:3, 3])))
            fk_rot_err.append(rotation_error_deg(fk, recorded))
            actual = np.asarray(row["cameras"][args.wrist]["T_world_camera_usd"])
            actual_cv = np.eye(4)
            actual_cv[:3, :3] = cv_camera_rotation(actual[:3, :3])
            actual_cv[:3, 3] = actual[:3, 3]
            predicted = recorded @ T_ee_camera
            cam_pos_err.append(float(np.linalg.norm(predicted[:3, 3] - actual_cv[:3, 3])))
            cam_rot_err.append(rotation_error_deg(predicted, actual_cv))

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "calibration").mkdir(exist_ok=True)
    np.save(args.out / "calibration" / "flash_overhead_intrinsics.npy",
            {"camera_matrix": overhead_K, "dist_coeffs": np.zeros(5)})
    np.save(args.out / "calibration" / f"{args.wrist}_intrinsics.npy",
            {"camera_matrix": wrist_K, "dist_coeffs": np.zeros(5)})
    np.save(args.out / "calibration" / f"{args.wrist}_ee_to_camera.npy", T_ee_camera)
    np.savez(args.out / "calibration" / "flash_overhead_base.npz",
             average_transform=T_cam_base)
    calibrations["calibration"] = {
        "image_size": [width, height],
        "model": str(args.model.resolve()),
        "links": {"base": "base_link", "wrist": "Link6",
                  "end_effector": "grip_base_link"},
        "joints_per_arm": 7,
        "overhead_camera": {
            "name": args.overhead,
            "intrinsics": "calibration/flash_overhead_intrinsics.npy",
        },
        "arms": {"self": {
            "wrist_camera": args.wrist,
            "intrinsics": f"calibration/{args.wrist}_intrinsics.npy",
            "camera_on_end_effector": f"calibration/{args.wrist}_ee_to_camera.npy",
            "base_in_overhead": "calibration/flash_overhead_base.npz",
        }},
    }
    report = {
        "render": str(args.render.resolve()),
        "reference": str(reference.resolve()),
        "reference_frame": int(frame["frame"]),
        "overhead_camera": args.overhead,
        "wrist_camera": args.wrist,
        "image_size_wh": [width, height],
        "frames_checked": len(cam_pos_err),
        "fk_vs_recorded_translation_max_m": max(fk_pos_err) if fk_pos_err else None,
        "fk_vs_recorded_rotation_max_deg": max(fk_rot_err) if fk_rot_err else None,
        "wrist_camera_pose_translation_max_m": max(cam_pos_err) if cam_pos_err else None,
        "wrist_camera_pose_rotation_max_deg": max(cam_rot_err) if cam_rot_err else None,
        "T_cam_base": T_cam_base.tolist(),
        "T_ee_camera": T_ee_camera.tolist(),
    }
    (args.out / "calibration_report.json").write_text(
        json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items()
                      if k not in ("T_cam_base", "T_ee_camera")}, indent=2))


if __name__ == "__main__":
    main()
