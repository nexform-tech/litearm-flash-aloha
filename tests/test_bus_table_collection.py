import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cv2")

from occlusion_masking.collection.bus_table import (
    layout_feature,
    load_sizes,
    select_layout_plan,
    spatial_cell,
    write_coverage_overview,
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
