"""
base.py -- device interfaces.

The runner is written against these three small classes only, so real and
simulated hardware are interchangeable and a new device (another arm, another
DAQ) needs just one new subclass.

Units: mm, degrees, seconds, volts. Poses are TCP poses
[x, y, z, roll, pitch, yaw] in the arm base frame.
"""

from __future__ import annotations

import numpy as np


class ArmError(RuntimeError):
    """The arm reported a fault or refused a command."""

    def __init__(self, message: str, code: int = 0):
        super().__init__(message)
        self.code = code


class DaqError(RuntimeError):
    """The DAQ failed or the load cell is outside its safe range."""


class PumpError(RuntimeError):
    """A pump drive could not be reached or rejected a setting."""


class Arm:
    """Robot arm. Methods raise ArmError when the arm faults or refuses."""

    def connect(self) -> None: raise NotImplementedError
    def disconnect(self) -> None: raise NotImplementedError
    def set_tcp_offset(self, offset) -> None: raise NotImplementedError

    def get_pose(self) -> np.ndarray:
        """Actual TCP pose, queried from the controller."""
        raise NotImplementedError

    def get_joints(self) -> np.ndarray:
        """Actual joint angles (deg)."""
        raise NotImplementedError

    # -- gentle point-to-point motion ---------------------------------
    def move_line(self, pose, speed: float, acc: float) -> None:
        """Start a straight-line move and return immediately."""
        raise NotImplementedError

    def is_moving(self) -> bool: raise NotImplementedError

    def halt(self) -> None:
        """Controlled stop of a point-to-point move; the arm stays usable."""
        raise NotImplementedError

    # -- streamed set-points ------------------------------------------
    def enter_servo(self) -> None: raise NotImplementedError
    def exit_servo(self) -> None: raise NotImplementedError

    def servo(self, pose) -> None:
        """Send one set-point; the arm goes there immediately (no planning)."""
        raise NotImplementedError

    # -- faults --------------------------------------------------------
    def emergency_stop(self) -> None:
        """Stop now, whatever the arm is doing. Safe to call from any thread."""
        raise NotImplementedError

    def fault(self):
        """Current fault as (code, text), or None if the arm is healthy."""
        raise NotImplementedError

    def clear_fault(self) -> bool:
        """Try to clear a fault and re-enable motion. True on success."""
        raise NotImplementedError

    # -- controller-side checks (no motion) ----------------------------
    def controller_reachable(self, pose) -> bool:
        """Does the controller's own inverse kinematics accept this pose?"""
        raise NotImplementedError


class Daq:
    """Six-channel, hardware-clocked voltage acquisition."""
    rate_hz: float = 1000.0
    n_channels: int = 6

    def connect(self) -> None: raise NotImplementedError
    def close(self) -> None: raise NotImplementedError

    def start(self) -> None:
        """Start a fresh continuous acquisition; the sample count restarts at 0."""
        raise NotImplementedError

    def stop(self) -> None: raise NotImplementedError

    def read(self):
        """
        Return (data, t_pc): every sample acquired since the last call, shape
        (n, 6) (n may be 0), and the time.perf_counter() value at which that
        sample count was current. Never blocks.
        """
        raise NotImplementedError


class Pumps:
    """The water-channel pump drives, all set to the same value."""
    enabled: bool = True        # False: flume control is switched off in rig.json

    def set_setting(self, setting: int) -> None:
        """Write the frequency command (Hz x 100) to every drive."""
        raise NotImplementedError

    def get_settings(self) -> list:
        """Read the frequency command back from every drive."""
        raise NotImplementedError
