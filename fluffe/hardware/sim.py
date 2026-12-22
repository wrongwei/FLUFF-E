"""
sim.py -- simulated arm, DAQ and pumps.

Selected with the GUI's "Simulate hardware" switch (or --sim). Lets a whole
series be rehearsed -- pre-check, timing, file output, stop handling --
with nothing connected, and is what the unit tests run against.

The simulated arm follows set-points with a short lag and moves along
straight lines at the commanded speed. `time_scale` speeds up the
point-to-point moves only (tests use it to avoid waiting for slow transits).
"""

from __future__ import annotations

import functools
import threading
import time

import numpy as np

from .. import kinematics as kin
from .base import Arm, ArmError, Daq, Pumps

_SERVO_LAG_S = 0.03     # first-order lag of the simulated arm in servo mode


def _locked(method):
    """The DAQ thread reads the pose while the motion thread commands it."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapper


class SimArm(Arm):
    def __init__(self, start_pose, tool, seed_joints_deg, time_scale=1.0):
        self._pose = np.array(start_pose, dtype=float)
        self._tool = tool
        self._q = np.radians(seed_joints_deg)
        self.time_scale = time_scale
        self.connected = False
        self.servo_mode = False
        self._fault = None
        self._move = None               # (t0, duration, start, target)
        self._target = self._pose.copy()
        self._t_last = time.perf_counter()
        self._lock = threading.RLock()
        # Test hooks.
        self.fault_at_servo_count = None    # inject a collision fault here
        self.servo_count = 0
        self.estopped = False
        self.log = []                       # sequence of high-level calls

    # ------------------------------------------------------------------
    def connect(self):
        self.connected = True

    def disconnect(self):
        self.connected = False

    def set_tcp_offset(self, offset):
        self.log.append(("tcp_offset", list(offset)))

    def _advance(self):
        """Bring the simulated pose up to the present moment."""
        now = time.perf_counter()
        if self._move is not None:
            t0, dur, start, target = self._move
            s = min(1.0, (now - t0) / dur)
            s = s * s * (3 - 2 * s)                 # ease in and out
            self._pose = start + s * (target - start)
            if now - t0 >= dur:
                self._move = None
        elif self.servo_mode:
            alpha = 1.0 - np.exp(-(now - self._t_last) / _SERVO_LAG_S)
            self._pose = self._pose + alpha * (self._target - self._pose)
        self._t_last = now

    @_locked
    def get_pose(self):
        self._advance()
        pose = self._pose.copy()
        pose[3:] = (pose[3:] + 180.0) % 360.0 - 180.0   # report like the xArm
        return pose

    @_locked
    def get_joints(self):
        self._q = kin.inverse(kin.pose_to_matrix(self.get_pose()), self._q, self._tool)
        return np.degrees(self._q)

    # ------------------------------------------------------------------
    def _require_healthy(self, what):
        if self._fault:
            raise ArmError(f"arm fault C{self._fault[0]}: {self._fault[1]} "
                           f"(during {what})", self._fault[0])

    @_locked
    def move_line(self, pose, speed, acc):
        self._require_healthy("move")
        if self.servo_mode:
            raise ArmError("move_line while in servo mode")
        self._advance()
        target = np.array(pose, dtype=float)
        target[3:] = kin.nearest_angles(target[3:], self._pose[3:])
        dist = max(np.linalg.norm(target[:3] - self._pose[:3]),
                   np.abs(target[3:] - self._pose[3:]).max())
        duration = max(0.05, dist / speed / self.time_scale)
        self._move = (time.perf_counter(), duration, self._pose.copy(), target)
        self.log.append(("move_line", [round(float(v), 3) for v in pose]))

    @_locked
    def is_moving(self):
        self._advance()
        return self._move is not None

    @_locked
    def halt(self):
        self._advance()
        self._move = None
        self.log.append(("halt",))

    @_locked
    def enter_servo(self):
        self._require_healthy("enter servo")
        self._advance()
        self._move = None
        self._target = self._pose.copy()
        self.servo_mode = True
        self.log.append(("enter_servo",))

    @_locked
    def exit_servo(self):
        self._advance()
        self.servo_mode = False
        self.log.append(("exit_servo",))

    @_locked
    def servo(self, pose):
        self._require_healthy("servo set-point")
        self.servo_count += 1
        if self.fault_at_servo_count and self.servo_count >= self.fault_at_servo_count:
            self.fault_at_servo_count = None
            self._advance()
            self.servo_mode = False         # a faulted arm stops where it is
            self._fault = (31, "Collision Caused Abnormal Current")
            self._require_healthy("servo set-point")
        self._advance()
        self._target = np.array(pose, dtype=float)

    # ------------------------------------------------------------------
    @_locked
    def emergency_stop(self):
        self._advance()
        self._move = None
        self.servo_mode = False
        self.estopped = True
        self.log.append(("emergency_stop",))

    def fault(self):
        return self._fault

    def clear_fault(self):
        self._fault = None
        self.log.append(("clear_fault",))
        return True

    def controller_reachable(self, pose):
        try:
            kin.inverse(kin.pose_to_matrix(pose), self._q, self._tool)
            return True
        except kin.IKError:
            return False


class SimDaq(Daq):
    """Samples appear at exactly rate_hz according to the PC clock."""

    def __init__(self, rate_hz=1000.0, calibration=None, source=None,
                 noise=0.005):
        self.rate_hz = float(rate_hz)
        self._cal = calibration
        self.source = source            # callable() -> wrench (6,), or None
        self.noise = noise
        self._t0 = None
        self._n_read = 0
        self._rng = np.random.default_rng(0)

    def connect(self):
        pass

    def close(self):
        self._t0 = None

    def start(self):
        self._t0 = time.perf_counter()
        self._n_read = 0

    def stop(self):
        self._t0 = None

    def read(self):
        t_pc = time.perf_counter()
        if self._t0 is None:
            return np.empty((0, self.n_channels)), t_pc
        n_total = int((t_pc - self._t0) * self.rate_hz)
        n = n_total - self._n_read
        self._n_read = n_total
        wrench = np.zeros(6) if self.source is None else np.asarray(self.source())
        block = np.tile(wrench, (n, 1)) + self._rng.normal(0, self.noise, (n, 6))
        volts = self._cal.volts(block) if self._cal is not None else block
        return volts, t_pc


class SimPumps(Pumps):
    def __init__(self):
        self.setting = 0
        self.history = []

    def set_setting(self, setting):
        self.setting = int(setting)
        self.history.append(self.setting)

    def get_settings(self):
        return [self.setting, self.setting]


def fake_wrench(arm: SimArm, rest_pose):
    """
    A plausible-looking load for the simulated DAQ: forces follow the arm's
    displacement from rest, moments follow its rotation. Not physics -- just
    something periodic to look at in the plots.
    """
    rest = np.array(rest_pose, dtype=float)

    def source():
        d = arm.get_pose() - rest
        d[3:] = kin.nearest_angles(d[3:], np.zeros(3))
        return np.concatenate([0.05 * d[:3], 0.01 * d[3:]])
    return source
