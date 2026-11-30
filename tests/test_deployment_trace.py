import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
import pytest

from occlusion_masking.control.action_chunks import ActionChunkScheduler, ChunkDiscard, ChunkUse
from occlusion_masking.inference.deployment_trace import EVENTS, MANIFEST, TraceRecorder
from occlusion_masking.inference.trace_viewer import TraceSource, serve_trace


def test_chunk_switch_keeps_exact_three_of_eight_steps():
    schedule = ActionChunkScheduler(execute_steps=3)
    chunk = np.arange(24).reshape(8, 3)
    assert schedule.replace("a", chunk, generation=0, request_order=0) == (True, [])
    for i in range(3):
        action = schedule.take()
        np.testing.assert_array_equal(action.target, chunk[i])
        assert action.sources == (ChunkUse("a", i, 1.0),)
    assert schedule.needs_chunk
    assert schedule.replace("b", chunk, generation=0, request_order=1) == (
        True, [ChunkDiscard("a", 3, 8, "replaced")],
    )


def test_blending_tracks_both_steps_and_resets_unused_overlap():
    schedule = ActionChunkScheduler(execute_steps=3, lookahead_steps=1, blend_steps=2)
    old = np.arange(8, dtype=float).reshape(8, 1)
    new = 10 + old
    assert schedule.replace("a", old, generation=0, request_order=0)[1] == [
        ChunkDiscard("a", 0, 1, "lookahead"),
    ]
    for _ in range(3):
        schedule.take()
    assert schedule.replace("b", new, generation=0, request_order=1)[1] == [
        ChunkDiscard("b", 0, 1, "lookahead"), ChunkDiscard("a", 6, 8, "replaced"),
    ]
    first = schedule.take()
    a, b = first.sources
    assert (a.chunk_id, a.step_index, b.chunk_id, b.step_index) == ("a", 4, "b", 1)
    assert a.weight + b.weight == pytest.approx(1)
    np.testing.assert_allclose(first.target, old[4] * a.weight + new[1] * b.weight)
    assert schedule.reset() == [ChunkDiscard("a", 5, 6, "reset"), ChunkDiscard("b", 2, 8, "reset")]
    assert schedule.replace("late", old, generation=0, request_order=2) == (
        False, [ChunkDiscard("late", 0, 8, "stale_generation")],
    )
    assert schedule.replace("ready", old, generation=1, request_order=4)[0]
    assert schedule.replace("slow", old, generation=1, request_order=3) == (
        False, [ChunkDiscard("slow", 0, 8, "superseded_response")],
    )
    assert schedule.take().sources == (ChunkUse("ready", 1, 1.0),)


def test_a_short_chunk_and_lookahead_outside_chunk():
    schedule = ActionChunkScheduler(execute_steps=8, lookahead_steps=1)
    assert schedule.replace("short", np.ones((1, 2)), generation=0, request_order=0) == (
        False, [ChunkDiscard("short", 0, 1, "lookahead_outside_chunk")],
    )
    assert schedule.replace("usable", np.ones((2, 2)), generation=0, request_order=1)[0]
    assert schedule.take().sources == (ChunkUse("usable", 1, 1.0),)
    assert schedule.needs_chunk
    with pytest.raises(RuntimeError, match="no next action"):
        schedule.take()


def test_concurrent_writer_drains_and_keeps_source_order(tmp_path):
    path = tmp_path / "timeline"
    with TraceRecorder(path, {"backend": "test"}, capacity=64) as recorder:
        def send(index):
            return recorder.record("sample", episode_id="one", value=index)

        with ThreadPoolExecutor(max_workers=4) as pool:
            assert all(pool.map(send, range(24)))
    source = TraceSource(path)
    page = source.read(0)
    assert page["status"]["complete"] and not page["more"]
    assert [row["seq"] for row in page["events"]] == list(range(1, 25))
    assert {row["data"]["value"] for row in page["events"]} == set(range(24))
    assert source.read(page["offset"])["events"] == []


def test_full_queue_counts_a_dropped_event_without_blocking(tmp_path):
    resume = Event()

    class PausedWriter(TraceRecorder):
        def _write_events(self):
            resume.wait()
            super()._write_events()

    recorder = PausedWriter(tmp_path / "timeline", {"backend": "test"}, capacity=1)
    try:
        assert recorder.record("sample", episode_id="one", value=1)
        assert not recorder.record("sample", episode_id="one", value=2)
    finally:
        resume.set()
        status = recorder.close()
    assert status["events_attempted"] == 2 and status["events_written"] == 1
    assert status["events_dropped"] == 1 and not status["complete"]


def test_incremental_reader_waits_for_complete_line_and_reports_corruption(tmp_path):
    (tmp_path / MANIFEST).write_text('{"schema_version": 1}', encoding="utf-8")
    target = tmp_path / EVENTS
    event = {"type": "feedback", "seq": 1, "t_ns": 0, "data": {"episode_id": "1"}}
    target.write_text(json.dumps(event), encoding="utf-8")
    source = TraceSource(tmp_path)
    assert source.read(0)["offset"] == 0
    with target.open("a", encoding="utf-8") as stream:
        stream.write('\n{"bad": NaN}\n')
    page = source.read(0)
    assert page["events"] == [event]
    assert page["malformed"] == 1
    assert source.read(page["offset"])["events"] == []
    with pytest.raises(ValueError, match="start of a line"):
        source.read(3)


def test_viewer_serves_live_and_completed_events_and_closes_its_port(tmp_path):
    directory = tmp_path / "timeline"
    with TraceRecorder(directory, {"backend": "test"}) as recorder:
        with serve_trace(directory) as url:
            with urlopen(url + "/api/run", timeout=2) as response:
                assert json.load(response)["backend"] == "test"
            with urlopen(url + "/api/events", timeout=2) as response:
                assert json.load(response)["status"] is None

            recorder.record("episode_started", episode_id="one")
            recorder.close()
            with urlopen(url + "/api/events", timeout=2) as response:
                page = json.load(response)
            assert page["status"]["complete"]
            assert [event["type"] for event in page["events"]] == ["episode_started"]
        with pytest.raises(URLError):
            urlopen(url + "/api/run", timeout=2)
