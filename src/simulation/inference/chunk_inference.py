"""Run policy queries and hand off chunks on the control thread."""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from math import ceil
from time import monotonic_ns
from typing import Callable

import numpy as np

from shared.action_chunks import ActionChunkScheduler, ChunkDiscard, ScheduledAction
from shared.deployment_trace import TraceRecorder


@dataclass(frozen=True)
class _Request:
    order: int
    generation: int
    control_step: int
    capture_ns: int
    background: bool

    @property
    def request_id(self) -> str:
        return f"request-{self.order}"

    @property
    def chunk_id(self) -> str:
        return f"chunk-{self.order}"


@dataclass(frozen=True)
class _Result:
    request: _Request
    actions: np.ndarray | None
    inference_ms: float
    capture_to_ready_ms: float
    error: Exception | None


class ChunkInference:
    """Allow one look-ahead request while the current chunk advances."""

    def __init__(
        self,
        predict: Callable[[dict[str, np.ndarray]], np.ndarray],
        schedule: ActionChunkScheduler,
        *,
        fps: int,
        asynchronous: bool,
        prefetch_lead_steps: int | None,
        episode_id: str,
        trace: TraceRecorder | None = None,
    ):
        if fps < 1 or (prefetch_lead_steps is not None and prefetch_lead_steps < 1):
            raise ValueError("control rate and prefetch lead must be positive")
        self.predict = predict
        self.schedule = schedule
        self.asynchronous = asynchronous
        self.episode_id = episode_id
        self.trace = trace
        self.clock = trace.now_ns if trace is not None else monotonic_ns
        self._period_ms = 1000 / fps
        self._lead_override = prefetch_lead_steps
        self._lead_steps = prefetch_lead_steps or 0
        self._recent_latency_ms: deque[float] = deque(maxlen=32)
        self._tail_remaining = 0
        self._order = 0
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chunk-inference") if asynchronous else None
        self._pending: Future[_Result] | None = None
        self._ready: _Result | None = None
        self.query_steps: list[int] = []
        self.inference_ms: list[float] = []
        self.capture_to_ready_ms: list[float] = []
        self.chunk_lengths: list[int] = []
        self.prefetch_steps: list[int] = []
        self.execution_windows: list[int] = []
        self.tail_steps = 0
        self.buffer_underruns = 0
        self.rejected_results = 0

    def _request(self, step: int, capture_ns: int, sim_time_s: float, *, background: bool) -> _Request:
        request = _Request(self._order, self.schedule.generation, step, capture_ns, background)
        self._order += 1
        if self.trace is not None:
            self.trace.record("observation", t_ns=capture_ns, episode_id=self.episode_id,
                              observation_id=f"observation-{step}", control_step=step, sim_time_s=sim_time_s)
        return request

    def _predict(self, request: _Request, observations: dict[str, np.ndarray]) -> _Result:
        started_ns = self.clock()
        if self.trace is not None:
            self.trace.record("inference_started", t_ns=started_ns, episode_id=self.episode_id,
                              observation_id=f"observation-{request.control_step}", request_id=request.request_id,
                              mode="local", background=request.background)
        actions = error = None
        try:
            values = self.predict(observations)
            if values.ndim != 2 or not all(values.shape) or not np.isfinite(values).all():
                raise ValueError("policy returned an invalid action chunk")
            actions = values
        except Exception as exc:
            error = exc
        ready_ns = self.clock()
        if self.trace is not None:
            self.trace.record("inference_finished", t_ns=ready_ns, episode_id=self.episode_id,
                              request_id=request.request_id, status="ok" if error is None else "error")
            if actions is not None:
                self.trace.record("chunk_received", t_ns=ready_ns, episode_id=self.episode_id,
                                  request_id=request.request_id, chunk_id=request.chunk_id, actions=actions.tolist())
        return _Result(request, actions, (ready_ns - started_ns) / 1e6, (ready_ns - request.capture_ns) / 1e6, error)

    def _collect(self, result: _Result) -> None:
        self.query_steps.append(result.request.control_step)
        self.inference_ms.append(result.inference_ms)
        self.capture_to_ready_ms.append(result.capture_to_ready_ms)
        self.chunk_lengths.append(len(result.actions) if result.actions is not None else 0)
        if self.asynchronous and self._lead_override is None and result.error is None:
            if result.request.background:
                self._recent_latency_ms.append(result.capture_to_ready_ms)
            samples = self._recent_latency_ms or [result.capture_to_ready_ms]
            # Budget one control period of headroom beyond the measured P95.
            self._lead_steps = ceil(float(np.percentile(samples, 95)) / self._period_ms) + 1

    def _poll(self) -> None:
        if self._pending is None or not self._pending.done():
            return
        future, self._pending = self._pending, None
        if future.cancelled():
            return
        result = future.result()
        self._collect(result)
        if result.error is None:
            self._ready = result
        else:
            self.rejected_results += 1

    def _activate(self, result: _Result, step: int, sim_time_s: float) -> bool:
        if result.error is not None:
            raise result.error
        assert result.actions is not None
        request = result.request
        elapsed_steps = step - request.control_step if self.asynchronous else 0
        accepted, discards = self.schedule.replace(
            request.chunk_id, result.actions, generation=request.generation, request_order=request.order,
            elapsed_steps=elapsed_steps, reserve_steps=self.schedule.blend_steps if self.asynchronous else 0,
        )
        if self.trace is not None:
            self.trace.record_discards(self.episode_id, discards)
        if not accepted:
            self.rejected_results += 1
            return False

        self._tail_remaining = self._lead_steps
        self.execution_windows.append(self.schedule.remaining_steps)
        if self.trace is not None:
            self.trace.record("chunk_activated", episode_id=self.episode_id, chunk_id=request.chunk_id,
                              control_step=step, sim_time_s=sim_time_s, observation_step=request.control_step,
                              first_prediction_index=elapsed_steps + self.schedule.lookahead_steps,
                              window_steps=self.schedule.remaining_steps, tail_limit_steps=self._tail_remaining)
        return True

    def advance(self, step: int, capture_ns: int, sim_time_s: float,
                observations: dict[str, np.ndarray]) -> ScheduledAction | None:
        """Return the next command or end the rollout when its valid buffer is empty."""
        if self._worker is None or self._order == 0:
            if self.schedule.needs_chunk:
                request = self._request(step, capture_ns, sim_time_s, background=False)
                result = self._predict(request, observations)
                self._collect(result)
                if not self._activate(result, step, sim_time_s):
                    raise ValueError("the returned action chunk does not cover the execution window and overlap")
            return self.schedule.take()

        self._poll()
        if self.schedule.needs_chunk and self._ready is not None:
            result, self._ready = self._ready, None
            self._activate(result, step, sim_time_s)

        use_tail = self.schedule.needs_chunk
        if use_tail and (self._tail_remaining == 0 or self.schedule.remaining_horizon == 0):
            self.buffer_underruns += 1
            if self.trace is not None:
                self.trace.record("action_buffer_exhausted", episode_id=self.episode_id,
                                  control_step=step, sim_time_s=sim_time_s,
                                  remaining_horizon=self.schedule.remaining_horizon)
            return None

        if self._pending is None and self._ready is None and self.schedule.remaining_steps <= self._lead_steps:
            request = self._request(step, capture_ns, sim_time_s, background=True)
            self.prefetch_steps.append(self.schedule.remaining_steps)
            snapshot = {name: value.copy() for name, value in observations.items()}
            self._pending = self._worker.submit(self._predict, request, snapshot)

        if use_tail:
            self._tail_remaining -= 1
            self.tail_steps += 1
        return self.schedule.take(allow_tail=use_tail)

    def close(self) -> None:
        """Invalidate the active plan and drain the worker before resetting the policy."""
        discards = self.schedule.reset("episode_end")
        if self._worker is not None:
            self._worker.shutdown(wait=True, cancel_futures=True)
            self._poll()
        if self._ready is not None:
            result, self._ready = self._ready, None
            assert result.actions is not None
            discards.append(ChunkDiscard(result.request.chunk_id, 0, len(result.actions), "episode_end"))
        if self.trace is not None:
            self.trace.record_discards(self.episode_id, discards)
