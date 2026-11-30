import csv

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("mujoco")

from occlusion_masking.inference.bus_table import ITEMS, read_start_positions, select_episodes, settled


def write_positions(path, episodes):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dataset_episode", "seed", "split", "cell", "object", "x_m", "y_m", "yaw_deg"])
        for episode, seed, split, cell in episodes:
            for index, name in enumerate(ITEMS):
                writer.writerow([episode, seed, split, cell, name, 0.3 + index * 0.01, -0.1, 5.0 + index])


def test_read_start_positions_groups_one_record_per_episode(tmp_path):
    path = tmp_path / "positions.csv"
    write_positions(path, [(0, 219, "train", "01"), (2, 16014, "test", "11")])

    episodes = read_start_positions(path)

    assert sorted(episodes) == [0, 2]
    assert episodes[2]["seed"] == 16014 and episodes[2]["split"] == "test"
    assert set(episodes[0]["layout"]) == set(ITEMS)
    assert episodes[0]["layout"]["plate"]["pos_xy_m"] == [0.3, -0.1]


def test_read_start_positions_rejects_a_missing_item(tmp_path):
    path = tmp_path / "positions.csv"
    write_positions(path, [(0, 219, "train", "01")])
    lines = path.read_text().splitlines()
    path.write_text("\n".join(line for line in lines if ",mug," not in line) + "\n")

    with pytest.raises(ValueError, match="one spawn pose per item"):
        read_start_positions(path)


def test_select_episodes_accepts_splits_ranges_and_limits(tmp_path):
    path = tmp_path / "positions.csv"
    write_positions(path, [(0, 1, "train", "01"), (2, 2, "test", "11"), (3, 3, "test", "11"),
                           (5, 4, "train", "00")])
    episodes = read_start_positions(path)

    assert [row["episode"] for row in select_episodes(episodes, "test", None)] == [2, 3]
    assert [row["episode"] for row in select_episodes(episodes, "train", 1)] == [0]
    assert [row["episode"] for row in select_episodes(episodes, "all", None)] == [0, 2, 3, 5]
    assert [row["episode"] for row in select_episodes(episodes, "2:5", None)] == [2, 3]
    with pytest.raises(ValueError, match="matches no collected episode"):
        select_episodes(episodes, "9:12", None)


def history(position, yaw=1.0, frames=4):
    return [{name: {"qpos": np.array([*position, yaw, 0.0, 0.0, 0.0])} for name in ITEMS}
            for _ in range(frames)]


def test_settled_requires_bounded_drift_and_orientation():
    steady = history([0.3, -0.1, 0.144])
    assert settled(steady, ITEMS, frames=4)
    assert not settled(steady[:3], ITEMS, frames=4)

    moving = steady[:3] + [history([0.302, -0.1, 0.144], frames=1)[0]]
    assert not settled(moving, ITEMS, frames=4)

    flipped = steady[:3] + [history([0.3, -0.1, 0.144], yaw=0.0, frames=1)[0]]
    assert not settled(flipped, ITEMS, frames=4)
