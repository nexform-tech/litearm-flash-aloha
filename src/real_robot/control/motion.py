"""Run bounded motion through a single hardware owner and an independent deadline."""

from concurrent.futures import Future
from contextlib import ExitStack
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread
from time import monotonic

import numpy as np

from ..config import CHANNELS, FPS, JOINTS, Limits, positive


def checked_target(action, measured, previous, limits: Limits, travel_rad: float) -> np.ndarray:
    target = np.asarray(action, dtype=np.float64)
    if target.shape not in ((len(JOINTS),), (len(CHANNELS),)) or not np.isfinite(target).all():
        raise ValueError("expected a finite seven-joint target or eight-channel target with gripper")
    q = target[:len(JOINTS)]
    limits.check_joints(q)
    if np.any(np.abs(q - measured[:len(JOINTS)]) > limits.max_target_delta_rad) or (
        previous is not None and np.any(np.abs(q - previous[:len(JOINTS)]) > limits.max_target_delta_rad)
    ):
        raise ValueError("joint target jumps beyond max_target_delta_rad")
    if len(target) == len(CHANNELS) and not 0 <= target[-1] <= travel_rad:
        raise ValueError("gripper target is outside the verified opening range in radians")
    return target


class MotionSession:
    """Own the active adapter on a dedicated thread until first fault or stop."""

    def __init__(self, open_device, limits: Limits, *, max_seconds: float):
        self._open_device = open_device
        self._limits = limits
        self._duration = positive(max_seconds, "max_seconds")
        self._ready, self._stop = Event(), Event()
        self._lock = Lock()
        self._future_targets: Queue = Queue(maxsize=1)
        self._thread = Thread(target=self._run, name="litearm-workflow-control")
        self._observation = None
        self._error = None

    def __enter__(self):
        self._thread.start()
        try:
            if not self._ready.wait(20):
                raise TimeoutError("hardware startup did not finish in 20 seconds")
            self.observe()
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, exc_type, *_):
        self.close()
        if exc_type is None and self._error is not None:
            raise RuntimeError(str(self._error)) from self._error

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=15)
        if self._thread.is_alive():
            raise RuntimeError("hardware cleanup exceeded 15 seconds")

    def _require_running(self) -> None:
        if self._error is not None:
            raise RuntimeError(str(self._error)) from self._error
        if self._stop.is_set():
            raise RuntimeError("hardware session has stopped")

    def observe(self):
        with self._lock:
            self._require_running()
            return self._observation

    def send(self, action, *, observation_time: float):
        with self._lock:
            self._require_running()
            result = Future()
            try:
                self._future_targets.put_nowait((np.array(action, copy=True), observation_time, result))
            except Full as exc:
                raise RuntimeError("one device target is already pending") from exc
        try:
            return result.result(timeout=self._limits.command_timeout_s)
        except BaseException:
            self._stop.set()
            raise

    def _run(self) -> None:
        pending = None
        try:
            with ExitStack() as stack:
                device = stack.enter_context(self._open_device(self._stop.is_set))
                stack.callback(self._stop.set)
                try:
                    now = monotonic()
                    end, command_deadline = now + self._duration, now + self._limits.command_timeout_s
                    previous = None
                    while not self._stop.is_set():
                        tick = monotonic()
                        self._check_deadlines(tick, end, command_deadline)
                        observation = device.observe()
                        with self._lock:
                            self._observation = observation
                            self._ready.set()
                            try:
                                pending = self._future_targets.get_nowait()
                            except Empty:
                                pending = None
                        if pending is not None and not self._stop.is_set():
                            action, observed_at, result = pending
                            target = checked_target(action, observation.state, previous, self._limits, device.travel_rad)
                            now = monotonic()
                            self._check_deadlines(now, end, command_deadline)
                            if not 0 <= now - observed_at <= self._limits.command_timeout_s:
                                raise TimeoutError("the action's source observation has expired")
                            if self._stop.is_set():
                                break
                            accepted = device.send(target)
                            if accepted.shape != target.shape or not np.allclose(accepted, target, rtol=0, atol=1e-6):
                                raise RuntimeError("driver returned a different target")
                            previous = accepted
                            command_deadline = now + self._limits.command_timeout_s
                            result.set_result((accepted, observation))
                            pending = None
                        self._stop.wait(max(0.0, tick + 1 / FPS - monotonic()))
                except Exception as exc:
                    with self._lock:
                        self._error = exc
                    raise
        except Exception as exc:
            with self._lock:
                if self._error is None:
                    self._error = exc
        finally:
            self._stop.set()
            self._ready.set()
            error = self._error or RuntimeError("hardware session stopped before accepting this target")
            if pending is not None:
                pending[2].set_exception(error)
            try:
                queued = self._future_targets.get_nowait()
            except Empty:
                pass
            else:
                queued[2].set_exception(error)

    @staticmethod
    def _check_deadlines(now: float, end: float, command_deadline: float) -> None:
        if now >= end:
            raise TimeoutError("motion time budget reached")
        if now >= command_deadline:
            raise TimeoutError("control command watchdog expired")
