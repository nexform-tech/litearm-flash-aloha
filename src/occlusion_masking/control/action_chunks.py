"""Schedule finite action chunks and preserve the source of each target."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ChunkUse:
    chunk_id: str
    step_index: int
    weight: float


@dataclass(frozen=True)
class ChunkDiscard:
    chunk_id: str
    start: int
    stop: int
    reason: str


@dataclass(frozen=True)
class ScheduledAction:
    target: np.ndarray
    sources: tuple[ChunkUse, ...]


@dataclass
class _Chunk:
    chunk_id: str
    values: np.ndarray
    cursor: int


class ActionChunkScheduler:
    """Select a window from each chunk, optionally blending into a replacement.

    Callers submit responses on the control thread using the generation and request
    order captured at submission. An old response cannot replace a newer plan.
    """

    def __init__(self, execute_steps: int, lookahead_steps: int = 0, blend_steps: int = 0):
        if execute_steps < 1 or lookahead_steps < 0 or not 0 <= blend_steps <= execute_steps:
            raise ValueError("invalid action window, lookahead or blend length")
        self.execute_steps = execute_steps
        self.lookahead_steps = lookahead_steps
        self.blend_steps = blend_steps
        self.generation = 0
        self._request_order = -1
        self._active: _Chunk | None = None
        self._previous: _Chunk | None = None
        self._window_end = 0
        self._blend_remaining = 0
        self._blend_length = 0

    @property
    def needs_chunk(self) -> bool:
        return self.remaining_steps == 0

    @property
    def remaining_steps(self) -> int:
        return max(0, self._window_end - self._active.cursor) if self._active is not None else 0

    @property
    def remaining_horizon(self) -> int:
        return len(self._active.values) - self._active.cursor if self._active is not None else 0

    def replace(self, chunk_id: str, actions: np.ndarray, *, generation: int,
                request_order: int, elapsed_steps: int = 0,
                reserve_steps: int = 0) -> tuple[bool, list[ChunkDiscard]]:
        if min(elapsed_steps, reserve_steps) < 0:
            raise ValueError("elapsed and reserved steps must be nonnegative")
        values = np.asarray(actions)
        if values.ndim != 2 or not all(values.shape) or not np.isfinite(values).all():
            raise ValueError("an action chunk must contain finite [steps, channels] values")
        if generation != self.generation or request_order <= self._request_order:
            reason = "stale_generation" if generation != self.generation else "superseded_response"
            return False, [ChunkDiscard(chunk_id, 0, len(values), reason)]
        start = elapsed_steps + self.lookahead_steps
        end = min(len(values) - reserve_steps, start + self.execute_steps)
        if end <= start:
            reason = "insufficient_horizon" if elapsed_steps or reserve_steps else "lookahead_outside_chunk"
            return False, [ChunkDiscard(chunk_id, 0, len(values), reason)]
        previous = self._active
        if previous is not None and values.shape[1] != previous.values.shape[1]:
            raise ValueError("action channels changed within an episode")

        discarded = self._discard_overlap("replaced")
        if elapsed_steps:
            discarded.append(ChunkDiscard(chunk_id, 0, elapsed_steps, "expired_prediction"))
        if self.lookahead_steps:
            discarded.append(ChunkDiscard(chunk_id, elapsed_steps, start, "lookahead"))
        overlap = 0
        if previous is not None:
            overlap = min(self.blend_steps, len(previous.values) - previous.cursor, end - start)
            first_unused = previous.cursor + overlap
            if first_unused < len(previous.values):
                discarded.append(ChunkDiscard(previous.chunk_id, first_unused, len(previous.values), "replaced"))
        self._previous = previous if overlap else None
        self._blend_length = self._blend_remaining = overlap
        self._active = _Chunk(chunk_id, values, start)
        self._window_end = end
        self._request_order = request_order
        return True, discarded

    def take(self, *, allow_tail: bool = False) -> ScheduledAction:
        active = self._active
        if active is None or active.cursor >= (len(active.values) if allow_tail else self._window_end):
            raise RuntimeError("the execution window has no next action")
        index = active.cursor
        active.cursor += 1
        new_target = active.values[index]
        previous = self._previous
        if previous is None:
            return ScheduledAction(new_target, (ChunkUse(active.chunk_id, index, 1.0),))

        old_index = previous.cursor
        offset = self._blend_length - self._blend_remaining
        old_weight = 1.0 / (1.0 + math.exp(3.0 * (offset / self._blend_length - 0.5)))
        target = old_weight * previous.values[old_index] + (1.0 - old_weight) * new_target
        previous.cursor += 1
        self._blend_remaining -= 1
        if self._blend_remaining == 0:
            self._previous = None
        return ScheduledAction(target, (ChunkUse(previous.chunk_id, old_index, old_weight),
                                        ChunkUse(active.chunk_id, index, 1.0 - old_weight)))

    def _discard_overlap(self, reason: str) -> list[ChunkDiscard]:
        previous = self._previous
        self._previous = None
        remainder = self._blend_remaining
        self._blend_remaining = 0
        if previous is None or not remainder:
            return []
        return [ChunkDiscard(previous.chunk_id, previous.cursor, previous.cursor + remainder, reason)]

    def reset(self, reason: str = "reset") -> list[ChunkDiscard]:
        discarded = self._discard_overlap(reason)
        active = self._active
        if active is not None and active.cursor < len(active.values):
            discarded.append(ChunkDiscard(active.chunk_id, active.cursor, len(active.values), reason))
        self._active = None
        self._request_order = -1
        self.generation += 1
        return discarded
