"""Render a paired LiteArm/LiteGrip camera and workspace sweep in Isaac Sim."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from .build_dataset import (
    BASE, GRIP, GRIP_CLOSED, OBJECT, ROBOT, ROOT, SIM_ROOT, USD, WRIST, CameraSensor,
    RtxCamera, add_external_camera, app, app_utils, camera_intrinsics, label,
    hide_tcp_guides, local_look_at, prims, rep, stage_utils, usd_world,
)
import numpy as np
from .operator_proxy import OperatorProxy, _box, _cylinder, _set_pose, bind, make_material
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics


GEOMETRY = '/litearm7_pick_place/Geometry'
ROLLOUT_FAMILIES = {
    'act': 'act_front_10k_smooth08_grip_unseen5',
    'smolvla': 'smolvla_front_async_unseen5',
}
CLASSES = {name: index for index, name in enumerate((
    'BACKGROUND', 'UNLABELLED', 'gripper', 'object', 'plate', 'table', 'floor',
    'robot', 'operator_body', 'operator_arm', 'operator_hand', 'props',
))}
LIGHTING = {
    'neutral': (900, 300, (1.0, 0.97, 0.94), (-0.55, 0.30, -0.78)),
    'dim': (210, 110, (0.94, 0.96, 1.0), (-0.55, 0.30, -0.78)),
    'backlit': (1100, 115, (1.0, 0.96, 0.87), (0.78, -0.30, -0.42)),
    'cold': (990, 290, (0.74, 0.87, 1.0), (-0.22, -0.68, -0.72)),
    'warm': (870, 230, (1.0, 0.77, 0.58), (-0.42, 0.66, -0.62)),
}
FRONT_FILL = {'position_m': (0.82, -0.16, 0.95), 'target_m': (0.31, 0.05, 0.18),
              'width': 0.40, 'height': 0.26, 'intensity': 2200.0}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def source_for(rollouts_root, key):
    family, number = key.split('/')
    return rollouts_root / ROLLOUT_FAMILIES[family] / f'unseen_{number}'


def phase_samples(sequence, count):
    grip, obj = sequence['observation_gripper'], sequence['object_pos']
    close = int(np.flatnonzero(grip <= 0.75)[0])
    lift = int(np.flatnonzero(obj[:, 2] - obj[0, 2] > 0.018)[0])
    reopened = np.flatnonzero((np.arange(len(grip)) > lift + 10) & (grip >= 0.85))
    release = int(reopened[0]) if len(reopened) else len(grip) - 10
    place_begin = max(lift + count, release - 15)
    windows = {
        'approach': (max(0, close - 70), close - 9),
        'grasp': (close - 8, lift - 1),
        'carry': (lift, place_begin - 1),
        'place': (place_begin, min(release + 24, len(grip) - 1)),
    }
    picked = {}
    for phase, (lo, hi) in windows.items():
        if hi - lo + 1 < count or lo < 0:
            raise ValueError(f'{phase} window [{lo}, {hi}] cannot supply {count} states')
        for index in np.linspace(lo, hi, count).round().astype(int):
            picked[int(index)] = phase
    landmarks = {'first_closed': close, 'first_lifted': lift, 'release_reference': release,
                 'release_observed': bool(len(reopened)), 'windows_inclusive': windows}
    return picked, landmarks


def setup_cameras(stage, camera_config, shape):
    sensors, paths, metadata = {}, {}, {}
    for name, spec in camera_config.items():
        if 'asset' in spec:
            path = {'base': BASE, 'wrist': WRIST}[spec['asset']]
        elif spec['mount'] == 'world':
            path = f'/World/MatrixCamera_{name}'
            add_external_camera(stage, path, spec['position'], spec['target'], spec['focal_mm'])
        else:
            path = f'{GRIP}/MatrixCamera_{name}'
            camera = UsdGeom.Camera.Define(stage, path)
            orientation = local_look_at(spec['position'], spec['target'], spec['up'])
            _set_pose(UsdGeom.Xformable(camera), translate=spec['position'], orient=orientation)
            camera.CreateFocalLengthAttr().Set(spec['focal_mm'])
            camera.CreateHorizontalApertureAttr().Set(20.955)
            camera.CreateVerticalApertureAttr().Set(15.71625)
            camera.CreateClippingRangeAttr().Set(Gf.Vec2f(0.008, 100.0))
        prim = stage.GetPrimAtPath(path)
        UsdGeom.Camera(prim).CreateExposureAttr().Set(spec['exposure'])
        sensor = CameraSensor(RtxCamera(path), resolution=shape,
                              annotators=['rgb', 'semantic_segmentation'])
        intrinsics, fovy = camera_intrinsics(prim, shape[1], shape[0])
        metadata[name] = dict(spec, path=path, intrinsics=intrinsics.tolist(),
                              fovy_deg=float(np.degrees(fovy)))
        sensors[name], paths[name] = sensor, prim
    return sensors, paths, metadata


def setup_operator(stage, name, pose, outfit):
    operator = OperatorProxy(stage, root_path=f'/World/MatrixOperator_{name}',
                             shoulder=pose['shoulder'], torso_centre=pose['torso'],
                             head_centre=pose['head'], arm_lengths=tuple(pose['arm_lengths']),
                             body_yaw_deg=pose['body_yaw'], grip_yaw_deg=pose['grip_yaw'])
    for material, color in ((operator.shirt, outfit['shirt']), (operator.skin, outfit['skin'])):
        shader = stage.GetPrimAtPath(f'{material.GetPath()}/Shader')
        shader.GetAttribute('inputs:diffuseColor').Set(Gf.Vec3f(*color))
    glove = None
    if 'glove' in outfit:
        glove = make_material(stage, f'{operator.root_path}/Glove', outfit['glove'], 0.72)
    for path in operator.leaf_paths:
        part = path.removeprefix(operator.root_path + '/').split('/')[0]
        if part == 'hand':
            semantics = 'operator_hand'
            if glove is not None:
                bind(stage.GetPrimAtPath(path), glove)
        elif part in ('upper_arm', 'forearm', 'elbow', 'shoulder', 'sleeve'):
            semantics = 'operator_arm'
            if outfit.get('long_sleeve'):
                bind(stage.GetPrimAtPath(path), operator.shirt)
        else:
            semantics = 'operator_body'
        label(path, semantics)
    operator.set_visible(False)
    return operator


def setup_workspace(stage):
    for prim in stage.Traverse():
        if prim.GetTypeName().endswith('Light'):
            intensity = UsdLux.LightAPI(prim).GetIntensityAttr()
            if intensity:
                intensity.Set(0.0)
    key = UsdLux.DistantLight.Define(stage, '/World/MatrixKey')
    light_rotation = UsdGeom.Xformable(key).AddOrientOp()
    key.CreateAngleAttr().Set(8.0)
    fill = UsdLux.DomeLight.Define(stage, '/World/MatrixFill')
    panel = UsdLux.RectLight.Define(stage, '/World/MatrixFrontFill')
    panel.CreateWidthAttr().Set(FRONT_FILL['width'])
    panel.CreateHeightAttr().Set(FRONT_FILL['height'])
    q_panel = local_look_at(FRONT_FILL['position_m'], FRONT_FILL['target_m'])
    _set_pose(UsdGeom.Xformable(panel), translate=FRONT_FILL['position_m'], orient=q_panel)
    surfaces = {name: make_material(stage, f'/World/MatrixSurface_{name}', color, roughness)
                for name, color, roughness in (
                    ('gray', (0.32, 0.34, 0.37), 0.62), ('sand', (0.48, 0.35, 0.24), 0.80),
                    ('dark', (0.075, 0.087, 0.092), 0.42))}
    colors = {'blue_round': ((0.045, 0.29, 0.58), 0.46, 0.0),
              'metal_round': ((0.52, 0.55, 0.59), 0.22, 0.85)}
    targets = {'orange_block': UsdGeom.Imageable(stage.GetPrimAtPath(f'{OBJECT}/object_geom'))}
    for name, (color, roughness, metallic) in colors.items():
        path = f'{OBJECT}/matrix_{name}'
        material = make_material(stage, f'/World/MatrixTarget_{name}', color, roughness, metallic)
        target = _cylinder(stage, path, (0, 0, -0.02), (0, 0, 0.02), 0.020, material)
        label(path, 'object')
        targets[name] = UsdGeom.Imageable(target)
    object_prim = stage.GetPrimAtPath(OBJECT)
    rigid = UsdPhysics.RigidBodyAPI(object_prim)
    if rigid:
        rigid.GetRigidBodyEnabledAttr().Set(False)
    for prim in Usd.PrimRange(object_prim):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)
    label(f'{OBJECT}/object_geom', 'object')
    for name in ('plate', 'table', 'floor'):
        label(f'{GEOMETRY}/{name}', name)
    gripper_path = Sdf.Path(GRIP)
    for prim in Usd.PrimRange(stage.GetPrimAtPath(ROBOT)):
        path = prim.GetPath()
        if path != gripper_path and gripper_path.HasPrefix(path):
            continue
        label(path, 'gripper' if path.HasPrefix(gripper_path) else 'robot')

    navy = make_material(stage, '/World/MatrixPropNavy', (0.047, 0.10, 0.16), 0.5)
    sage = make_material(stage, '/World/MatrixPropSage', (0.12, 0.29, 0.23), 0.68)
    amber = make_material(stage, '/World/MatrixPropAmber', (0.95, 0.55, 0.15), 0.5)
    steel = make_material(stage, '/World/MatrixPropSteel', (0.57, 0.61, 0.65), 0.28, 0.8)
    props = {name: UsdGeom.Xform.Define(stage, f'/World/MatrixProps_{name}')
             for name in ('tools', 'mat', 'lookalike', 'tray_wall')}
    for group, specs in {
        'tools': [('toolbox', (0.47, -0.15, 0.172), (0.11, 0.12, 0.064), navy),
                  ('spacer', (0.16, 0.17, 0.17), (0.06, 0.06, 0.06), sage),
                  ('gage', (0.46, 0.158, 0.149), (0.095, 0.029, 0.018), steel)],
        'mat': [('bench_mat', (0.345, -0.025, 0.141), (0.34, 0.39, 0.002), sage),
                ('bench_case', (0.47, -0.18, 0.171), (0.11, 0.075, 0.062), navy)],
        'lookalike': [('decoy_near', (0.401, -0.05, 0.16), (0.04, 0.04, 0.04), amber),
                      ('decoy_far', (0.21, -0.155, 0.16), (0.04, 0.04, 0.04), amber),
                      ('parts_bin', (0.48, 0.157, 0.167), (0.09, 0.10, 0.054), navy)],
        'tray_wall': [('outer_rim', (0.0, 0.062, 0.027), (0.14, 0.013, 0.054), navy),
                      ('camera_side_rim', (0.071, 0.0, 0.019), (0.013, 0.129, 0.038), navy),
                      ('short_rim', (-0.071, 0.04, 0.020), (0.012, 0.055, 0.040), navy)],
    }.items():
        for name, pos, size, material in specs:
            path = f'{props[group].GetPath()}/{name}'
            _box(stage, path, pos, size, material)
            label(path, 'props')
    return key, light_rotation, fill, panel, surfaces, targets, props


def apply_workspace(stage, workspace, condition, plate):
    key, rotation, fill, panel, surfaces, targets, props = workspace
    strength, ambient, color, direction = LIGHTING[condition['lighting']]
    key.GetIntensityAttr().Set(strength)
    key.GetColorAttr().Set(Gf.Vec3f(*color))
    q = local_look_at((0.0, 0.0, 0.0), direction)
    rotation.Set(Gf.Quatf(float(q[0]), Gf.Vec3f(*map(float, q[1:]))))
    fill.GetIntensityAttr().Set(ambient)
    panel.GetIntensityAttr().Set(FRONT_FILL['intensity'] if condition.get('front_fill') else 0.0)
    bind(stage.GetPrimAtPath(f'{GEOMETRY}/table'), surfaces[condition['surface']])
    for name, target in targets.items():
        if name == condition['target']:
            target.MakeVisible()
        else:
            target.MakeInvisible()
    for name, group in props.items():
        imageable = UsdGeom.Imageable(group)
        if name == condition['props']:
            imageable.MakeVisible()
        else:
            imageable.MakeInvisible()
    _set_pose(UsdGeom.Xformable(props['tray_wall']), translate=(plate[0], plate[1], 0.148))
    _set_pose(UsdGeom.Xformable(stage.GetPrimAtPath(f'{GEOMETRY}/plate')), translate=plate)


def read_cameras(sensors, shape, names):
    capture = {}
    for name in names:
        sensor = sensors[name]
        rgb, _ = sensor.get_data('rgb')
        segments, info = sensor.get_data('semantic_segmentation')
        if rgb is None or segments is None:
            raise RuntimeError(f'No camera payload for {name}')
        rgb = rgb.numpy().reshape((*shape, 3))
        segments = segments.numpy().reshape(shape)
        ids = {int(key): CLASSES[entry['class']] for key, entry in info['idToLabels'].items()}
        mapped = np.full(shape, 255, dtype=np.uint8)
        for old, new in ids.items():
            mapped[segments == old] = new
        if np.any(mapped == 255):
            raise RuntimeError(f'Unknown labels in {name}')
        capture[name] = (rgb, mapped)
    return capture


def render_case(stage, cfg, case, shape, out, sensors, paths, workspace, operator, art, rigid,
                smoke, seq_path):
    meta = json.loads((seq_path / 'meta.json').read_text())
    with np.load(seq_path / 'rollout.npz', allow_pickle=False) as stored:
        seq = {name: stored[name] for name in ('observation_q', 'observation_gripper', 'object_pos')}
    picked, landmarks = phase_samples(seq, cfg['states_per_phase'])
    repair_views = case.get('repair_views', [])
    if repair_views:
        center = landmarks['first_closed']
        start = center - cfg['repair_window_frames'] // 2
        repair_frames = set(range(start, start + cfg['repair_window_frames']))
    else:
        repair_frames = set()
    if smoke:
        picked = {landmarks['first_closed']: 'grasp'}
        repair_frames = set()
    plate = meta['scene']['plate_pos']
    condition = cfg['conditions'][case['condition']]
    apply_workspace(stage, workspace, condition, plate)
    summary = dict(case, effective_condition=condition, landmarks=landmarks,
                   source=str(seq_path), source_success=meta['success'],
                   rollout_sha256=sha256((seq_path / 'rollout.npz').read_bytes()).hexdigest(), frames=[])
    obj = UsdGeom.Xformable(stage.GetPrimAtPath(OBJECT))
    views = tuple(sensors)
    humanoid_codes = [CLASSES[name] for name in ('operator_body', 'operator_arm', 'operator_hand')]
    for index in sorted(set(picked) | repair_frames):
        names = views if index in picked else tuple(repair_views)
        q = seq['observation_q'][index].astype(np.float64)
        grip = float(seq['observation_gripper'][index])
        grip_joint = GRIP_CLOSED * (1 - grip)
        desired = np.r_[q, grip_joint, grip_joint]
        app_utils.play(commit=True)
        _set_pose(obj, translate=seq['object_pos'][index])
        art.set_dof_positions(desired)
        art.set_dof_velocities(np.zeros_like(desired))
        app.update()
        app_utils.pause(commit=True)
        pos, quat = rigid.get_world_poses()
        pos, quat = pos.numpy()[0], quat.numpy()[0]
        actual = art.get_dof_positions().numpy()[0]
        opening = float(np.clip(1 - actual[7:9].mean() / GRIP_CLOSED, 0.0, 1.0))
        distance = operator.set_gripper_pose(pos, quat, opening)
        folder = out / f'frame_{index:04d}'
        folder.mkdir()
        record = {'frame': index, 'phase': picked.get(index), 'repair_window': index in repair_frames,
                  'joints_rad': q.tolist(), 'gripper_opening_normalized': grip,
                  'object_xyz_m': seq['object_pos'][index].tolist(), 'plate_xyz_m': plate,
                  'gripper_xyz_m': pos.tolist(), 'gripper_quat_wxyz': quat.tolist(),
                  'source_joint_max_error_rad': float(np.max(np.abs(q - actual[:7]))),
                  'shoulder_to_wrist_m': distance,
                  'reachable_arm_proxy': abs(operator.arm_lengths[0] - operator.arm_lengths[1]) <= distance <= sum(operator.arm_lengths),
                  'cameras': {}}
        captured = {}
        for tag in ('operator', 'clean'):
            operator.set_visible(tag == 'operator')
            app.update()
            app.update()
            rep.orchestrator.step(delta_time=0.0)
            captured[tag] = read_cameras(sensors, shape, names)
            for name, (rgb, semantic) in captured[tag].items():
                Image.fromarray(rgb).save(folder / f'{name}_{tag}.png', compress_level=2)
                Image.fromarray(semantic).save(folder / f'{name}_{tag}_labels.png', compress_level=2)
        q_after = art.get_dof_positions().numpy()[0]
        record['paired_joint_max_delta'] = float(np.max(np.abs(q_after - actual)))
        for name in names:
            on, off = captured['operator'][name][1], captured['clean'][name][1]
            human = np.isin(on, humanoid_codes)
            if np.isin(off, humanoid_codes).any():
                raise RuntimeError(f'Human remained visible in {folder} {name}')
            record['cameras'][name] = {
                'T_world_camera_usd': usd_world(paths[name]).tolist(),
                'operator_pixels': int(human.sum()),
                'semantic_delta_outside_operator': int(((on != off) & ~human).sum()),
            }
        summary['frames'].append(record)
        print(f'{case["id"]}/{index:04d} views={len(names)} reachable={record["reachable_arm_proxy"]}', flush=True)
    write_json(out / 'manifest.json', summary)
    print(f'finished {case["id"]} states={len(summary["frames"])}', flush=True)
    return {'case': case['id'], 'states': len(summary['frames']),
            'pairs': sum(len(frame['cameras']) for frame in summary['frames'])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/flash_aloha_repro.json')
    parser.add_argument('--usd', type=Path, default=USD, help='LiteArm pick-and-place USD scene')
    parser.add_argument('--rollouts-root', type=Path, default=SIM_ROOT / 'data/policy_eval',
                        help='root of the ACT and SmolVLA rollout archives')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cases', nargs='+')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    available = {case['id']: case for case in cfg['cases']}
    chosen = args.cases if args.cases else list(available)
    if len(set(chosen)) != len(chosen) or not all(name in available for name in chosen):
        parser.error('Case IDs must be known and unique')
    usd = args.usd.expanduser().resolve()
    if not usd.is_file():
        parser.error(f'USD scene does not exist: {usd}')
    sources = {name: source_for(args.rollouts_root.expanduser().resolve(), available[name]['rollout'])
               for name in chosen}
    for source in sources.values():
        for filename in ('meta.json', 'rollout.npz'):
            if not (source / filename).is_file():
                parser.error(f'rollout input does not exist: {source / filename}')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / 'config.json', cfg)
    start = perf_counter()
    ok, stage = stage_utils.open_stage(str(usd))
    if not ok:
        raise RuntimeError(f'Cannot open {usd}')
    stage.SetEditTarget(stage.GetSessionLayer())
    hide_tcp_guides(stage)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(10000)
    app_utils.play(commit=True)
    for _ in range(60):
        app.update()
    shape = tuple(cfg['resolution_hw'])
    workspace = setup_workspace(stage)
    sensors, paths, metadata = setup_cameras(stage, cfg['cameras'], shape)
    rep.orchestrator.set_capture_on_play(False)
    operators = {}
    for name in chosen:
        case = available[name]
        combination = (case['pose'], case['outfit'])
        if combination not in operators:
            pose, outfit = combination
            operators[combination] = setup_operator(stage, f'{pose}_{outfit}', cfg['poses'][pose], cfg['outfits'][outfit])
    art = prims.Articulation(ROBOT)
    rigid = prims.RigidPrim(GRIP)
    for _ in range(40):
        app.update()
    write_json(out / 'render_metadata.json', {'asset': str(usd), 'asset_sha256': sha256(usd.read_bytes()).hexdigest(),
                                              'cameras': metadata, 'class_codes': CLASSES, 'lighting': LIGHTING,
                                              'front_fill': FRONT_FILL,
                                              'resolution_hw': shape, 'selected_cases': chosen, 'smoke': args.smoke})
    completed = []
    for name in chosen:
        case = available[name]
        case_path = out / name
        case_path.mkdir()
        operator = operators[(case['pose'], case['outfit'])]
        completed.append(render_case(stage, cfg, case, shape, case_path, sensors, paths, workspace,
                                     operator, art, rigid, args.smoke, sources[name]))
    write_json(out / 'completion.json', {'cases': completed, 'seconds': perf_counter() - start})


if __name__ == '__main__':
    try:
        main()
    finally:
        app.close()
