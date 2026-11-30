import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("mujoco")

import occlusion_masking.control.bus_table as control_bus_table
from occlusion_masking.collection.bus_table import (
    contiguous_splits,
    layout_feature,
    load_sizes,
    merge_shard_summaries,
    select_layout_plan,
    spatial_cell,
    write_coverage_overview,
    write_dataset_metadata,
    write_layout_overview,
)


CONFIG = Path(__file__).resolve().parents[1] / "configs/bus_table_scene.json"


@pytest.fixture(scope="module")
def config():
    return json.loads(CONFIG.read_text())


@pytest.fixture(scope="module")
def sizes(config, tmp_path_factory):
    """Build the same manifest layout as the converted asset cache."""
    root = tmp_path_factory.mktemp("assets")
    dimensions = {
        "plate": (0.254398, 0.178178, 0.108397),
        "bowl": (0.152310, 0.152326, 0.073979),
        "mug": (0.096881, 0.144512, 0.121900),
        "spoon": (0.282193, 0.072026, 0.027999),
        "basket": (0.414504, 0.323403, 0.149373),
    }
    for name, size in dimensions.items():
        folder = root / name
        folder.mkdir()
        (folder / "manifest.json").write_text(json.dumps({"size": list(size)}))
    return load_sizes(config, root)


def test_plan_spreads_each_object_over_the_shared_bounds(config, sizes):
    plan = select_layout_plan(config, sizes, pool_size=2000, count=200, preferred_seeds=(219, 2))
    episodes = plan["episodes"]
    assert [row["seed"] for row in episodes[:2]] == [219, 2]
    assert len({row["seed"] for row in episodes}) == len(episodes)
    assert all(set(row["layout"]) == set(config["objects"]) for row in episodes)
    bounds = np.asarray(config["spawn"]["center_bounds_xy_m"])
    for name in config["objects"]:
        counts, _, _ = np.histogram2d(
            [row["layout"][name]["pos_xy_m"][0] for row in episodes],
            [row["layout"][name]["pos_xy_m"][1] for row in episodes],
            bins=4, range=bounds,
        )
        assert np.count_nonzero(counts) == 16
        # The 4 x 4 projection of the balanced (center, yaw) bins stays within
        # one standard deviation of the per-bin mean at this plan size.
        assert counts.max() - counts.min() <= 8
    cells = {tuple(row["cell"]) for row in episodes}
    assert cells == {(0, 0), (0, 1), (1, 0), (1, 1)}
    assert {row["split"] for row in episodes} == {"train", "test"}


def test_feature_and_cell_match_the_layout(config, sizes):
    plan = select_layout_plan(config, sizes, pool_size=400, count=20)
    row = plan["episodes"][0]
    layout = {
        name: SimpleNamespace(pos_xy_m=tuple(values["pos_xy_m"]), yaw_deg=values["yaw_deg"])
        for name, values in row["layout"].items()
    }
    feature = layout_feature(config, layout)
    assert feature.shape == (3 * len(config["objects"]),)
    assert np.all((feature >= 0.0) & (feature <= 1.0))
    assert list(spatial_cell(config, layout)) == row["cell"]


def test_overviews_are_written(config, sizes, tmp_path):
    plan = select_layout_plan(config, sizes, pool_size=400, count=20)
    layouts = [row["layout"] for row in plan["episodes"]]
    write_layout_overview(tmp_path / "overview.png", config, sizes, layouts, "test")
    stats = write_coverage_overview(tmp_path / "coverage.png", config, layouts)
    assert (tmp_path / "overview.png").stat().st_size > 1000
    assert (tmp_path / "coverage.png").stat().st_size > 1000
    assert set(stats) == set(config["objects"])
    assert all(item["occupied_bins"] <= 16 for item in stats.values())


def test_two_shard_summaries_preserve_plan_order_and_reindex_episodes():
    first = {
        "worker_index": 0,
        "accepted": [{"seed": 3, "split": "train", "order": ["plate", "bowl"]}],
        "rejected": [{"seed": 4, "split": "train"}],
    }
    second = {
        "worker_index": 1,
        "accepted": [{"seed": 5, "split": "test", "order": ["mug", "spoon"]}],
        "rejected": [],
    }
    accepted, rejected = merge_shard_summaries([first, second])
    assert [row["dataset_episode"] for row in accepted] == [0, 1]
    assert [row["seed"] for row in accepted] == [3, 5]
    assert [row["order"] for row in accepted] == [["plate", "bowl"], ["mug", "spoon"]]
    assert rejected == [{"seed": 4, "split": "train"}]


def test_finalizer_metadata_writes_catalog_scene_and_sources(tmp_path):
    accepted = [{"dataset_episode": 0, "seed": 3, "split": "train",
                 "order": ["plate"], "events": []}]
    sources = [{"worker_index": 0, "repo_id": "local/w0", "accepted": 1, "rejected": 0}]
    config = {"objects": {}, "spawn": {}}
    paths = write_dataset_metadata(tmp_path / "meta", config, accepted, sources)
    assert json.loads((tmp_path / "meta" / "bus_table_scene.json").read_text()) == config
    assert [json.loads(line) for line in Path(paths["catalog"]).read_text().splitlines()] == accepted
    assert json.loads(Path(paths["sources"]).read_text()) == sources


def test_contiguous_splits_require_unbroken_blocks():
    assert contiguous_splits([{"split": "train"}, {"split": "train"}, {"split": "test"}]) == {
        "train": "0:2", "test": "2:3",
    }
    assert contiguous_splits([{"split": "train"}, {"split": "test"}, {"split": "train"}]) is None
    assert contiguous_splits([]) == {}


def test_bus_table_records_the_observation_before_stepping(monkeypatch):
    stepped = [False]
    seen = []
    data = SimpleNamespace(
        qfrc_bias=np.zeros(7), qpos=np.zeros(8), qvel=np.zeros(8), ctrl=np.zeros(8),
        contact=[], time=0.0,
    )
    pilot = object.__new__(control_bus_table.BusTablePilot)
    pilot.model, pilot.data, pilot.rate_hz = object(), data, 1000.0
    pilot.command = np.zeros(8)
    pilot.pads, pilot.rim_bodies, pilot.arm_geoms = [], set(), set()
    pilot.floor, pilot.geom_names = -1, {}
    pilot.contact_force = np.zeros(6)
    pilot.forces = np.zeros(2)
    pilot.contact_points, pilot.supported = [], set()
    pilot.loaded_steps = pilot.clear_steps = 0

    def observe(phase, body_id, data, command, forces):
        seen.append((data.qpos.copy(), data.time, command.copy(), stepped[0]))

    def fake_step(model, data):
        stepped[0] = True
        data.qpos[:] = 9.0
        data.time += 0.001

    pilot.observe = observe
    monkeypatch.setattr(control_bus_table.mujoco, "mj_step", fake_step)
    command = np.r_[np.ones(7), 0.01]
    pilot._step(command, "hover")
    assert len(seen) == 1
    qpos, time, recorded, was_stepped = seen[0]
    assert not was_stepped
    np.testing.assert_allclose(qpos, np.zeros(8))
    assert time == 0.0
    np.testing.assert_allclose(recorded, command)
