"""
xarm_arm.py -- UFactory xArm 6 driver (the only file that imports `xarm`).

Adapted from the original arm.py. Differences that matter for safety:

  * every SDK return code is checked; a refusal raises ArmError instead of
    being printed and ignored
  * point-to-point moves are started without blocking, so Stop and E-stop
    stay responsive while the arm travels
  * a fault reported by the controller (collision, limit, ...) is latched by
    the SDK's callback thread and surfaces on the very next command
"""

from __future__ import annotations

import time

import numpy as np

from .base import Arm, ArmError

_STATE_STOP = 4


def _fault_text(code: int) -> str:
    """Human-readable controller error, from the SDK's own table."""
    try:
        from xarm.core.config.x_code import ControllerError
        title = ControllerError(code, status=0).title
        return title.get("en", str(title)) if isinstance(title, dict) else str(title)
    except Exception:
        return "unknown error"


class XArm(Arm):
    def __init__(self, ip: str):
        self.ip = ip
        self.api = None                      # XArmAPI, created in connect()
        self._fault_code = 0                 # latched by the SDK callback thread

    # ------------------------------------------------------------------
    def _on_error_warn(self, item):
        code = int(item.get("error_code", 0))
        if code:
            self._fault_code = code

    def _require_healthy(self, what: str):
        """Raise ArmError if a fault is latched. Call BEFORE commanding motion."""
        fault = self.fault()
        if fault:
            raise ArmError(f"arm fault C{fault[0]}: {fault[1]} (during {what})",
                           fault[0])

    def _check(self, code, what: str):
        """Raise ArmError unless the SDK call succeeded and the arm is healthy."""
        self._require_healthy(what)
        if code != 0:
            raise ArmError(f"arm refused '{what}' (SDK code {code})", code)

    def _ready(self, mode: int):
        """Enable motion in the given mode (0 = position, 1 = servo)."""
        self._check(self.api.set_mode(mode), f"set mode {mode}")
        self._check(self.api.set_state(0), "set state ready")
        time.sleep(0.1)

    # ------------------------------------------------------------------
    def connect(self):
        from xarm.wrapper import XArmAPI
        # Register the callback before any traffic so no early fault is missed.
        self.api = XArmAPI(self.ip, do_not_open=True)
        self.api.register_error_warn_changed_callback(self._on_error_warn)
        self.api.connect()
        if not self.api.connected:
            raise ArmError(f"could not connect to the arm at {self.ip}")
        self.api.motion_enable(enable=True)
        if self.api.has_error:
            # A fault left over from an earlier session (e.g. an E-stop).
            self.api.clean_error()
            self.api.motion_enable(enable=True)
        self.api.clean_warn()
        self.api.set_mode(0)
        self.api.set_state(0)
        time.sleep(0.2)
        self._fault_code = 0
        if self.api.has_error:
            code = int(self.api.error_code)
            raise ArmError(f"arm fault C{code} could not be cleared: "
                           f"{_fault_text(code)}", code)

    def disconnect(self):
        if self.api is not None:
            try:
                self.api.disconnect()
            finally:
                self.api = None

    def set_tcp_offset(self, offset):
        self._check(self.api.set_tcp_offset(list(offset), wait=True), "set TCP offset")
        self._ready(0)        # the controller needs re-enabling after this

    # ------------------------------------------------------------------
    def get_pose(self):
        code, pose = self.api.get_position(is_radian=False)
        if code != 0:
            raise ArmError(f"could not read the arm pose (SDK code {code})", code)
        return np.array(pose[:6], dtype=float)

    def get_joints(self):
        code, angles = self.api.get_servo_angle(is_radian=False)
        if code != 0:
            raise ArmError(f"could not read the joint angles (SDK code {code})", code)
        return np.array(angles[:6], dtype=float)

    # ------------------------------------------------------------------
    def move_line(self, pose, speed, acc):
        self._require_healthy("move")
        x, y, z, roll, pitch, yaw = (float(v) for v in pose)
        code = self.api.set_position(x=x, y=y, z=z, roll=roll, pitch=pitch, yaw=yaw,
                                     speed=speed, mvacc=acc, is_radian=False,
                                     wait=False)
        self._check(code, "move")

    def is_moving(self):
        return bool(self.api.get_is_moving())

    def halt(self):
        self.api.set_state(_STATE_STOP)
        time.sleep(0.2)
        self.api.motion_enable(enable=True)
        self._ready(0)

    # ------------------------------------------------------------------
    def enter_servo(self):
        self._ready(1)

    def exit_servo(self):
        self._ready(0)

    def servo(self, pose):
        if self._fault_code:            # latched by the callback: send nothing more
            self._require_healthy("servo set-point")
        code = self.api.set_servo_cartesian([float(v) for v in pose], is_radian=False)
        if code != 0 or self._fault_code:
            self._check(code, "servo set-point")

    # ------------------------------------------------------------------
    def emergency_stop(self):
        if self.api is not None:
            self.api.emergency_stop()

    def fault(self):
        code = self._fault_code
        if not code and self.api is not None and self.api.has_error:
            code = int(self.api.error_code)
        return (code, _fault_text(code)) if code else None

    def clear_fault(self):
        self.api.clean_error()
        self.api.clean_warn()
        self.api.motion_enable(enable=True)
        self.api.set_mode(0)
        self.api.set_state(0)
        time.sleep(0.5)
        self._fault_code = 0
        return not self.api.has_error

    def controller_reachable(self, pose):
        code, _ = self.api.get_inverse_kinematics([float(v) for v in pose],
                                                  input_is_radian=False,
                                                  return_is_radian=False)
        return code == 0
