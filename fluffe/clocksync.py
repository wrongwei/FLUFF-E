"""
clocksync.py -- one time base for the DAQ and the arm.

The DAQ's hardware sample clock is the master clock: sample k is taken at
k / rate. The arm is driven from the PC, whose clock drifts against the DAQ's
(tens of ppm -- milliseconds per minute). To keep the two locked, the PC never
uses its own clock to decide WHAT to command, only WHEN to send it:

    DaqRecorder  drains the DAQ and tells ClockSync how many samples exist at
                 which PC time.
    ClockSync    turns any PC time into DAQ time.
    The motion loop evaluates the waveform at that DAQ time for every
    set-point, and stamps every pose read-back with it.

How the mapping is estimated. Samples reach the PC in bursts and always
late, never early: if n samples exist at PC time t, the DAQ clock reads at
least n / rate. So (n / rate - t) is a lower bound on the clock offset, tight
whenever a burst has just arrived. The offset is taken as the largest bound
seen over the last few seconds, which tracks drift and ignores late bursts.
The remaining error is the transfer latency of the best-case burst (about a
millisecond over USB), and it is constant, not accumulating.
"""

from __future__ import annotations

import threading
import time
from collections import deque

import numpy as np

from .hardware.base import Daq, DaqError
from .hardware.calibration import Calibration


class ClockSync:
    def __init__(self, rate_hz: float, window_s: float = 4.0):
        self.rate_hz = rate_hz
        self.window_s = window_s
        self._bounds = deque()          # (t_pc, n / rate - t_pc)
        self._offset = None
        self._t_first = None

    def update(self, n_total: int, t_pc: float) -> None:
        """Record that n_total samples existed at PC time t_pc."""
        self._bounds.append((t_pc, n_total / self.rate_hz - t_pc))
        while self._bounds and self._bounds[0][0] < t_pc - self.window_s:
            self._bounds.popleft()
        self._offset = max(b for _, b in self._bounds)
        if self._t_first is None:
            self._t_first = t_pc

    @property
    def ready(self) -> bool:
        """True once enough data has arrived for a trustworthy estimate."""
        return (self._t_first is not None and len(self._bounds) >= 5
                and self._bounds[-1][0] - self._t_first >= 0.3)

    def daq_time(self, t_pc: float = None) -> float:
        """DAQ time (s since sample 0) at PC time t_pc (default: now)."""
        if self._offset is None:
            raise RuntimeError("clock sync has no data yet")
        return (time.perf_counter() if t_pc is None else t_pc) + self._offset


class DaqRecorder(threading.Thread):
    """
    Background thread that drains the DAQ into memory, feeds ClockSync and
    watches the load cell. Start it, call wait_ready(), run the motion, then
    stop() and take the samples you need with block(first, count).

    Problems are never raised in the thread; they are parked in `problem`
    (a string) for the motion loop to act on.
    """

    def __init__(self, daq: Daq, calibration: Calibration,
                 overload_fraction: float = 0.9, saturation_volts: float = 9.8,
                 poll_s: float = 0.004):
        super().__init__(daemon=True, name="DaqRecorder")
        self.daq = daq
        self.cal = calibration
        self.sync = ClockSync(daq.rate_hz)
        self.overload_fraction = overload_fraction
        self.saturation_volts = saturation_volts
        self.poll_s = poll_s
        self.problem = None             # set once, by this thread
        self.n_total = 0
        self._blocks = []
        self._halt = threading.Event()
        self._reference = None          # wrench at rest, for the overload check
        self._lock = threading.Lock()

    def run(self):
        try:
            self.daq.start()
            while not self._halt.is_set():
                data, t_pc = self.daq.read()
                if len(data):
                    with self._lock:
                        self._blocks.append(data)
                        self.n_total += len(data)
                    self._watch(data)
                self.sync.update(self.n_total, t_pc)
                time.sleep(self.poll_s)
        except DaqError as e:
            self.problem = self.problem or str(e)
        except Exception as e:              # never die silently
            self.problem = self.problem or f"DAQ thread failed: {e!r}"
        finally:
            try:
                self.daq.stop()
            except Exception:
                pass

    def _watch(self, volts):
        """Flag gauge saturation or a load near the sensor's rating."""
        if self.problem:
            return
        if self.saturation_volts and np.abs(volts).max() >= self.saturation_volts:
            self.problem = (f"load-cell gauge voltage reached "
                            f"{np.abs(volts).max():.2f} V (saturated or overloaded)")
            return
        if self.overload_fraction and self._reference is not None:
            load = np.abs(self.cal.wrench(volts) - self._reference).max(axis=0)
            over = load >= self.overload_fraction * self.cal.ratings
            if over.any():
                i = int(np.argmax(load / self.cal.ratings))
                from .hardware.calibration import AXES
                self.problem = (f"load cell near its rated range: {AXES[i]} moved "
                                f"{load[i]:.2f} from rest (rating {self.cal.ratings[i]:g})")

    # ------------------------------------------------------------------
    def wait_ready(self, timeout=5.0) -> None:
        """Block until samples are flowing and the clock mapping is usable."""
        t_end = time.perf_counter() + timeout
        while not self.sync.ready:
            if self.problem:
                raise DaqError(self.problem)
            if time.perf_counter() > t_end:
                raise DaqError("no data from the DAQ")
            time.sleep(0.01)

    def set_reference(self, seconds: float = 0.2) -> None:
        """Take the mean of the most recent samples as the at-rest load."""
        n = max(1, int(seconds * self.daq.rate_hz))
        with self._lock:
            recent = np.vstack(self._blocks)[-n:] if self._blocks else None
        if recent is not None and len(recent):
            self._reference = self.cal.wrench(recent).mean(axis=0)

    def wait_for(self, n_samples: int, timeout: float = 5.0) -> bool:
        """Block until at least n_samples have been recorded."""
        t_end = time.perf_counter() + timeout
        while self.n_total < n_samples and time.perf_counter() < t_end:
            if self.problem or not self.is_alive():
                break
            time.sleep(0.005)
        return self.n_total >= n_samples

    def stop(self) -> None:
        self._halt.set()
        if self.is_alive():
            self.join(timeout=5.0)

    def block(self, first: int, count: int) -> np.ndarray:
        """Samples [first, first + count) as an array (<= count, 6) of volts."""
        with self._lock:
            blocks = list(self._blocks)
        out, start = [], 0          # copy only the blocks that overlap the range
        for b in blocks:
            lo, hi = max(first - start, 0), min(first + count - start, len(b))
            if lo < hi:
                out.append(b[lo:hi])
            start += len(b)
            if start >= first + count:
                break
        return np.vstack(out) if out else np.empty((0, self.daq.n_channels))
