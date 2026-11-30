#!/usr/bin/env python3
"""Convert SimReady USD assets into MuJoCo OBJ meshes and manifests.

The source layout mirrors the Hugging Face dataset: ``--source-root`` contains
the asset-root directories (``D00937``, ``plate``, ``kitchenware_mug_c01``, and
so on). Each asset is opened at ``source-root / config["assets"][name]["path"]``.
Visual meshes are exported to OBJ, recentered so the bottom sits at world z=0,
with source collision parts or a generated convex hull for movable objects.

The output is consumed by ``scripts/preview_bus_table_scene.py``:

    <out>/<asset>/visual/*.obj
    <out>/<asset>/collision/hull.obj
    <out>/<asset>/manifest.json
    <out>/conversion.json

Run this in an asset tool environment, not the MuJoCo runtime:

    python -m pip install usd-core trimesh scipy
    python scripts/convert_simready_usd.py \\
      --source-root /path/to/downloaded/assets --out /path/to/converted

Source datasets, revisions, paths, and licenses are read from
``configs/bus_table_scene.json`` and copied into each manifest.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

try:
    import trimesh
    from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
    _CONVERSION_IMPORT_ERROR = None
except ModuleNotFoundError as error:  # pragma: no cover - environment guidance
    trimesh = None
    Usd = UsdGeom = UsdPhysics = UsdShade = None
    _CONVERSION_IMPORT_ERROR = error

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/bus_table_scene.json"
TEXTURE_PLACEHOLDER = (1.0, 1.0, 1.0)


def require_conversion_dependencies() -> None:
    """Fail at use time so tests can import the transform helper without USD."""
    if _CONVERSION_IMPORT_ERROR is not None:
        raise SystemExit(
            "the asset conversion environment is missing a dependency: "
            f"{_CONVERSION_IMPORT_ERROR.name}. Install usd-core, trimesh, and "
            "scipy in a separate environment, then rerun this script."
        )


def world_points(points, transform) -> np.ndarray:
    """Apply a USD local-to-world transform to ``(N, 3)`` points.

    ``Gf.Matrix4d`` uses the row-vector convention: the translation lives in
    the last row, so a homogeneous point transforms as ``p_h @ transform``.
    """
    points = np.asarray(points, dtype=float)
    transform = np.asarray(transform, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must be an (N, 3) array")
    if transform.shape != (4, 4):
        raise ValueError("transform must be a 4 x 4 matrix")
    return (np.c_[points, np.ones(len(points))] @ transform)[:, :3]


def safe_name(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")
    return value or "mesh"


def material_color(stage, prim, fallback) -> list[float]:
    """Return the bound material's constant color, or ``fallback``."""
    try:
        binding = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if not binding or not binding[0]:
            return list(fallback)
        material = binding[0].GetPrim()
        for child in material.GetChildren():
            if not child.IsA(UsdShade.Shader):
                continue
            shader = UsdShade.Shader(child)
            for name in ("diffuseColor", "diffuse_color_constant", "base_color", "baseColor"):
                input_ = shader.GetInput(name)
                if input_ is None:
                    continue
                value = input_.Get()
                if value is not None and len(value) >= 3:
                    return [float(channel) for channel in value[:3]]
    except Exception:
        pass
    return list(fallback)


def collect_meshes(stage, fallback_color, *, collision_parts: bool = False) -> list[dict]:
    """Collect visuals or the asset's enabled collision meshes."""
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    records = []
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        path = str(prim.GetPath())
        name = prim.GetName().lower()
        collision = prim.HasAPI(UsdPhysics.CollisionAPI)
        if collision_parts:
            if not collision or not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
                continue
        elif "/Colliders/" in path or any(token in name for token in ("collider", "collision", "proxy")):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get() or [], dtype=float)
        counts = mesh.GetFaceVertexCountsAttr().Get() or []
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [], dtype=int)
        if not len(points) or not len(counts) or not len(indices):
            continue
        transform = np.asarray(cache.GetLocalToWorldTransform(prim), dtype=float)
        world = world_points(points, transform)
        triangles = []
        offset = 0
        for count in counts:
            count = int(count)
            if count >= 3:
                for index in range(1, count - 1):
                    triangles.append((indices[offset], indices[offset + index], indices[offset + index + 1]))
            offset += count
        triangles = np.asarray(triangles, dtype=int)
        if not len(triangles):
            continue
        records.append({
            "prim": path,
            "points": world,
            "triangles": triangles,
            "color": material_color(stage, prim, fallback_color),
        })
    return records


def write_obj(path: Path, points: np.ndarray, triangles: np.ndarray) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for point in points:
            handle.write(f"v {point[0]:.6f} {point[1]:.6f} {point[2]:.6f}\n")
        for triangle in triangles:
            handle.write(f"f {triangle[0] + 1} {triangle[1] + 1} {triangle[2] + 1}\n")


def export_asset(name: str, spec: dict, source_root: Path, out_root: Path, *, collision_parts: bool = False) -> dict:
    require_conversion_dependencies()
    usd_path = source_root / spec["path"]
    if not usd_path.is_file():
        raise SystemExit(
            f"missing USD for {name}: {usd_path}\n"
            f"source: https://huggingface.co/datasets/{spec['dataset']} "
            f"at revision {spec['revision']} ({spec['path']})"
        )
    stage = Usd.Stage.Open(str(usd_path))
    if not stage:
        raise SystemExit(f"failed to open USD for {name}: {usd_path}")

    records = collect_meshes(stage, TEXTURE_PLACEHOLDER)
    if not records:
        raise SystemExit(f"no visual meshes found in {usd_path}")

    parts = collect_meshes(stage, TEXTURE_PLACEHOLDER, collision_parts=True) if collision_parts else []
    if collision_parts and not parts:
        raise SystemExit(f"no enabled collision parts found in {usd_path}")
    all_points = np.concatenate([record["points"] for record in [*records, *parts]], axis=0)
    low, high = all_points.min(axis=0), all_points.max(axis=0)
    shift = np.array([
        -(low[0] + high[0]) / 2.0,
        -(low[1] + high[1]) / 2.0,
        -low[2],
    ])

    asset_dir = out_root / name
    (asset_dir / "visual").mkdir(parents=True, exist_ok=True)
    (asset_dir / "collision").mkdir(parents=True, exist_ok=True)

    visual = []
    all_triangles = []
    for index, record in enumerate(records):
        points = record["points"] + shift
        triangles = record["triangles"]
        filename = f"{index:02d}_{safe_name(record['prim'].rsplit('/', 1)[-1])}.obj"
        write_obj(asset_dir / "visual" / filename, points, triangles)
        visual.append({
            "file": f"visual/{filename}",
            "prim": record["prim"],
            "color": record["color"],
            "points": int(len(points)),
            "faces": int(len(triangles)),
        })
        if name != "basket" and not collision_parts:
            all_triangles.append(points[triangles])

    collision = None
    if collision_parts:
        exported = []
        for index, record in enumerate(parts):
            filename = f"collision/{index:02d}.obj"
            write_obj(asset_dir / filename, record["points"] + shift, record["triangles"])
            exported.append({"file": filename, "prim": record["prim"]})
        collision = {"parts": exported}
    elif name != "basket":
        merged = np.concatenate(all_triangles, axis=0)
        hull = trimesh.Trimesh(
            vertices=merged.reshape(-1, 3),
            faces=np.arange(len(merged) * 3).reshape(-1, 3),
            process=True,
        ).convex_hull
        hull.export(asset_dir / "collision" / "hull.obj")
        collision = {
            "file": "collision/hull.obj",
            "vertices": int(len(hull.vertices)),
            "faces": int(len(hull.faces)),
            "volume": float(hull.volume),
        }

    manifest = {
        "name": name,
        "usd": spec["path"],
        "source": {key: spec[key] for key in ("dataset", "revision", "path", "license") if key in spec},
        "shift": shift.tolist(),
        "size": (high - low).tolist(),
        "visual": visual,
        "collision": collision,
    }
    (asset_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    require_conversion_dependencies()
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--assets", nargs="+", help="asset names; default: every configured asset")
    parser.add_argument("--force", action="store_true", help="overwrite an existing conversion.json")
    args = parser.parse_args()
    args.config = args.config.resolve()
    args.source_root = args.source_root.resolve()
    args.out = args.out.resolve()

    if not args.source_root.is_dir():
        raise SystemExit(f"source root is not a directory: {args.source_root}")
    if (args.out / "conversion.json").exists() and not args.force:
        raise SystemExit("output already contains conversion.json; choose a fresh --out or pass --force")

    config = json.loads(args.config.read_text())
    assets = config.get("assets", {})
    names = args.assets or (list(config["objects"]) + ["basket"])
    missing = [name for name in names if name not in assets]
    if missing:
        raise SystemExit(f"asset names are not in {args.config}: {', '.join(missing)}")

    args.out.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in names:
        print(f"converting {name}: {assets[name]['path']}")
        collision_parts = config["objects"].get(name, {}).get("collision") == "asset"
        results[name] = export_asset(name, assets[name], args.source_root, args.out, collision_parts=collision_parts)

    record = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": str(args.config),
        "source_root": str(args.source_root),
        "out": str(args.out),
        "tools": {
            "usd": ".".join(str(part) for part in Usd.GetVersion()),
            "trimesh": trimesh.__version__,
            "numpy": np.__version__,
        },
        "assets": {
            name: {
                "source": manifest["source"],
                "size": manifest["size"],
                "visual": len(manifest["visual"]),
                "collision": manifest["collision"],
            }
            for name, manifest in results.items()
        },
    }
    (args.out / "conversion.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
