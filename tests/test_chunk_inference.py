import json
from threading import Event

import numpy as np
import pytest

from occlusion_masking.control.action_chunks import ActionChunkScheduler, ChunkUse
from occlusion_masking.inference.chunk_inference import ChunkInference
from occlusion_masking.inference.deployment_trace import EVENTS, TraceRecorder


def advance(inference, step, observations=None):
    if observations is None:
        observations = {"state": np.array([step], dtype=float)}
    return inference.advance(step, inference.clock(), step / 30, observations)


def read_events(path, kind):
    events = [json.loads(line) for line in (path / EVENTS).read_text().splitlines()]
    return [event["data"] for event in events if event["type"] == kind]


def test_async_execution_window_fits_the_returned_horizon():
    schedule = ActionChunkScheduler(execute_steps=20, lookahead_steps=2, blend_steps=3)
    inference = ChunkInference(lambda _: np.ones((9, 1)), schedule, fps=30,
                               asynchronous=True, prefetch_lead_steps=None, episode_id="test")
    try:
        assert advance(inference, 0).sources == (ChunkUse("chunk-0", 2, 1),)
        assert inference.execution_windows == [4]
        assert schedule.remaining_steps == 3
        assert schedule.remaining_horizon == 6
    finally:
        inference.close()


def test_prefetch_continues_old_actions_and_aligns_the_blend():
    started, release = Event(), Event()
    timeline = np.arange(16, dtype=float)[:, None]

    def predict(observations):
        if observations["state"][0] == 0:
            return timeline
        started.set()
        assert release.wait(timeout=5)
        return 100 * observations["state"][0] + timeline

    schedule = ActionChunkScheduler(execute_steps=4, lookahead_steps=1, blend_steps=2)
    inference = ChunkInference(predict, schedule, fps=30, asynchronous=True,
                               prefetch_lead_steps=2, episode_id="test")
    try:
        assert advance(inference, 0).sources == (ChunkUse("chunk-0", 1, 1),)
        assert advance(inference, 1).sources == (ChunkUse("chunk-0", 2, 1),)
        observation = {"state": np.array([2.0])}
        assert advance(inference, 2, observation).sources == (ChunkUse("chunk-0", 3, 1),)
        assert started.wait(timeout=5)
        observation["state"][:] = -1
        assert advance(inference, 3).sources == (ChunkUse("chunk-0", 4, 1),)
        release.set()
        inference._pending.result(timeout=5)

        mixed = advance(inference, 4)
        old, new = mixed.sources
        assert (old.chunk_id, old.step_index, new.chunk_id, new.step_index) == ("chunk-0", 5, "chunk-1", 3)
        assert old.weight + new.weight == pytest.approx(1)
        assert mixed.target[0] == pytest.approx(old.weight * 5 + new.weight * 203)
        assert advance(inference, 5).sources[0].weight < old.weight
        assert advance(inference, 6).sources == (ChunkUse("chunk-1", 5, 1),)
        assert inference.buffer_underruns == 0
    finally:
        release.set()
        inference.close()


@pytest.mark.parametrize(("length", "lead"), [(12, 2), (4, 8)])
def test_late_result_stops_at_tail_budget_or_horizon_and_is_discarded_on_close(tmp_path, length, lead):
    started, release = Event(), Event()
    chunk = np.arange(length, dtype=float)[:, None]

    def predict(observations):
        if observations["state"][0] == 0:
            return chunk
        started.set()
        assert release.wait(timeout=5)
        return 100 + chunk

    path = tmp_path / "timeline"
    schedule = ActionChunkScheduler(execute_steps=2, blend_steps=1)
    with TraceRecorder(path, {}) as trace:
        inference = ChunkInference(predict, schedule, fps=30, asynchronous=True,
                                   prefetch_lead_steps=lead, episode_id="test", trace=trace)
        try:
            for step in range(4):
                assert advance(inference, step).sources == (ChunkUse("chunk-0", step, 1),)
            assert started.wait(timeout=5)
            assert advance(inference, 4) is None
            assert inference.tail_steps == 2
            assert inference.buffer_underruns == 1
        finally:
            release.set()
            inference.close()

    assert [event["chunk_id"] for event in read_events(path, "chunk_activated")] == ["chunk-0"]
    assert read_events(path, "action_buffer_exhausted")[0]["control_step"] == 4
    assert {key: value for key, value in read_events(path, "chunk_discarded")[-1].items()
            if key != "episode_id"} == {"chunk_id": "chunk-1", "start": 0, "stop": length, "reason": "episode_end"}
    assert schedule.generation == 1


def test_short_and_nonfinite_results_do_not_replace_the_valid_tail(tmp_path):
    outputs = iter([np.ones((12, 1)), np.ones((2, 1)), np.array([[np.nan]]), np.ones((12, 1))])
    path = tmp_path / "timeline"
    schedule = ActionChunkScheduler(execute_steps=3, lookahead_steps=1, blend_steps=1)
    with TraceRecorder(path, {}) as trace:
        inference = ChunkInference(lambda _: next(outputs), schedule, fps=30, asynchronous=True,
                                   prefetch_lead_steps=2, episode_id="test", trace=trace)
        try:
            advance(inference, 0)
            advance(inference, 1)
            inference._pending.result(timeout=5)
            advance(inference, 2)
            assert advance(inference, 3).sources == (ChunkUse("chunk-0", 4, 1),)
            inference._pending.result(timeout=5)
            assert advance(inference, 4).sources == (ChunkUse("chunk-0", 5, 1),)
            inference._pending.result(timeout=5)
            assert advance(inference, 5).sources[-1].chunk_id == "chunk-3"
            assert inference.rejected_results == 2
            assert inference.buffer_underruns == 0
        finally:
            inference.close()
        assert trace.close()["complete"]

    discard_reasons = {event["chunk_id"]: event["reason"] for event in read_events(path, "chunk_discarded")}
    assert discard_reasons["chunk-1"] == "insufficient_horizon"
    assert "chunk-2" not in [event["chunk_id"] for event in read_events(path, "chunk_received")]
