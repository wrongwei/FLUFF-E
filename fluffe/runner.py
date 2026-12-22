"""
runner.py -- the jobs the GUI can start. No GUI code; no direct hardware code.

SeriesRunner.run() is the whole experiment:

    1. load the spreadsheet, prepare the series folder
    2. pre-check every case offline (safety.py), then again with the arm's
       own controller; flag impossible cases (error = 1) and ask the user
       whether to carry on without them
    3. bring the arm to the neutral pose
    4. [auto zero: stop the flume, zero the load cell at each immersion used]
    5. for each case:  set flume speed -> go to the resting pose -> wait ->
       ramp up -> measure -> ramp down -> save -> [repeat in air] -> isDone
    6. return to neutral and stop the flume -- however the series ends
       (finished, stopped, or a fatal error)

MoveRunner.run()  "Go to position" and "Return to neutral": moves the arm
                  slowly to a requested position, or back to neutral.
ZeroRunner.run()  "Zero load cell": reads the DAQ only.
FlumeRunner.run() "Set flume speed": writes one motor frequency to the pumps.
NeutralRunner.run()  "Neutral position": reads where the arm is and, if the
                  safety checks accept it, makes that the neutral position.

Jobs talk to the outside world through two small objects, so the same code
runs in a child process under the GUI (runner_process.py) and directly in
the unit tests:

    emit(kind, **data)   progress, status, log lines, questions
    control              .stop / .estop events and .ask() for decisions

How the arm is moved, always along a path the pre-check has simulated:
    _move       a straight translation with the propulsor upright, planned
                by the arm controller at the slow transit speed
    _glide      a slow re-orientation in place, streamed as set-points
    _oscillate  the run itself, streamed as set-points on the DAQ's clock

Stopping, in increasing order of urgency:
    Stop          the oscillation fades to zero over a couple of seconds, the
                  arm returns to neutral, the series ends. (A manual move is
                  simply halted where it is.)
    Arm fault     (e.g. a collision detected by the controller) the arm has
                  already stopped itself; error = 2 is recorded, the fault is
                  cleared, the arm is brought slowly back to neutral, the
                  series ends.
    E-stop        the arm is halted immediately and nothing further is
                  commanded; the flume is stopped too. A dedicated thread
                  does this, so it works even while the main thread is busy.
"""

from __future__ import annotations

import datetime as dt
import threading
import time
import traceback
from dataclasses import dataclass

import numpy as np

from . import config as cfg
from . import kinematics as kin
from .analysis import phase_average
from .cases import CaseSheet, DOFS, DOF_UNITS, ERR_INFEASIBLE, ERR_NONE, ERR_RUNTIME
from .clocksync import DaqRecorder
from .datafile import RunRecord, file_stem, write_mat, write_txt
from .estimate import AIR_SETTLE_S, SeriesOptions, series_seconds
from .flume import setting_to_speed, speed_to_setting
from .hardware.base import ArmError, DaqError, PumpError
from .hardware.rig import Rig, build_rig
from .safety import MotionChecker
from .series import SeriesBook, SeriesFolder
from .zeroing import acquire_zero, write_zeros, zeros_path

_LEAD_IN_S = 0.25        # arm holds still this long before the ramp starts
_PLOT_POINTS = 4000      # most points per trace sent to the GUI
_RATE_LIMITS_HZ = (1.0, 100000.0)
_GLIDE_STOP_S = 0.5      # a glide interrupted by Stop decelerates over this time
_UPRIGHT_TOL_DEG = 0.2


@dataclass
class SeriesRequest:
    """What the user asked for when pressing Start."""
    spreadsheet: str
    output_dir: str
    mode: str = "new"                 # new | overwrite | append
    wait_s: float = 10.0
    include_inertial: bool = False
    dry_between_runs: bool = False
    auto_zero: bool = False           # zero the load cell before the first case
    simulate: bool = False
    config_dir: str = None            # default: <repo>/config
    sim_time_scale: float = 1.0       # speeds up simulated transit moves
    addendum: str = ""                # inserted in file names after the series name
    sample_rate_hz: float = 0.0       # load-cell sample rate; 0 = rig.json's
    zero_volts: list = None           # zero from the "Zero load cell" button
    zero_source: str = ""             # the file it was saved in


@dataclass
class ZeroRequest:
    """The "Zero load cell" button."""
    output_dir: str
    simulate: bool = False
    config_dir: str = None
    sample_rate_hz: float = 0.0
    sim_time_scale: float = 1.0


@dataclass
class MoveRequest:
    """
    "Go to position" (target = [roll, pitch, yaw, surge, sway, plunge] from
    the zero position) or "Return to neutral" (target = None).
    """
    target: list = None
    simulate: bool = False
    config_dir: str = None
    sim_time_scale: float = 1.0
    sample_rate_hz: float = 0.0       # unused; lets every request share one loader


@dataclass
class NeutralRequest:
    """"Neutral position -> use the arm's current position". Nothing moves."""
    simulate: bool = False
    config_dir: str = None
    sim_time_scale: float = 1.0
    sample_rate_hz: float = 0.0       # unused; lets every request share one loader


@dataclass
class FlumeRequest:
    """"Set flume speed": one motor frequency (Hz) for every pump drive."""
    motor_hz: float
    simulate: bool = False
    config_dir: str = None
    sim_time_scale: float = 1.0
    sample_rate_hz: float = 0.0       # unused; lets every request share one loader


class Control:
    """Stop/E-stop flags and yes/no questions, as seen by a job."""

    def __init__(self, stop=None, estop=None, ask=None):
        self.stop = stop or threading.Event()
        self.estop = estop or threading.Event()
        self._ask = ask or (lambda title, text: True)

    def ask(self, title: str, text: str) -> bool:
        return self._ask(title, text)


class _Stopped(Exception):
    """The user pressed Stop."""


class _EStopped(Exception):
    """The user pressed E-stop; command nothing further."""


class _Abort(Exception):
    """The job cannot (or should not) continue; message says why."""


def _sleep_until(deadline: float) -> None:
    """Sleep to an absolute perf_counter time; spin for the last half millisecond."""
    while True:
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            return
        if remaining > 0.001:
            time.sleep(remaining - 0.0005)


def _hms(seconds: float) -> str:
    seconds = int(max(0, seconds))
    return f"{seconds // 3600:d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def _close(pose_a, pose_b, tol_mm, tol_deg) -> bool:
    d_ang = np.abs(kin.nearest_angles(pose_a[3:], pose_b[3:]) - np.asarray(pose_b[3:]))
    return (np.linalg.norm(np.asarray(pose_a[:3]) - np.asarray(pose_b[:3])) <= tol_mm
            and d_ang.max() <= tol_deg)


def _xyz(geo, pose) -> str:
    """'x 0, y 533, z -180 mm' : a TCP (load cell) position in the lab frame."""
    x, y, z = geo.to_lab(np.asarray(pose[:3], dtype=float))
    return f"x {x:.0f}, y {y:.0f}, z {z:.0f} mm"


def describe_position(values) -> str:
    """'yaw 10 deg, plunge -50 mm' for the non-zero DoF values."""
    parts = [f"{d} {v:g} {DOF_UNITS[d]}" for d, v in zip(DOFS, values) if abs(v) > 1e-9]
    return ", ".join(parts) if parts else "the zero position"


# ======================================================================
# Shared plumbing
# ======================================================================
class _Job:
    """What every job shares: reporting, interrupts, settings, the load-cell zero."""

    def __init__(self, request, emit, control: Control = None, rig: Rig = None):
        self.req = request
        self._emit = emit
        self.ctl = control or Control()
        self.rig = rig                      # injected by tests; else built in run()
        self.case_number = None             # for log lines
        self._flume_estopped = False

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------
    def emit(self, kind, **data):
        self._emit(kind, data)

    def log(self, level, message):
        self.emit("log", level=level, case=self.case_number, message=message,
                  time=dt.datetime.now().strftime("%H:%M:%S"))

    def status(self, text):
        self.emit("status", text=text, case=self.case_number)

    # ------------------------------------------------------------------
    # Interrupts
    # ------------------------------------------------------------------
    def _check(self, allow_stop=True):
        """Call often. Raises if the user asked to stop."""
        if self.ctl.estop.is_set():
            raise _EStopped()
        if allow_stop and self.ctl.stop.is_set():
            raise _Stopped()

    def _estop_flume(self):
        """
        E-stop also stops the flume. Safe to call from any thread, more than
        once, and at any point; never raises.
        """
        if self._flume_estopped or self.rig is None or not self.rig.pumps.enabled:
            return
        self._flume_estopped = True
        try:
            self.rig.pumps.set_setting(0)
            self.log("warning", "Flume stopped (emergency stop).")
        except Exception as e:
            self.log("error", f"EMERGENCY STOP could not stop the flume: {e}")

    def _wait(self, seconds, what):
        t_end = time.perf_counter() + seconds
        while True:
            remaining = t_end - time.perf_counter()
            if remaining <= 0:
                return
            self.status(f"{what} ({remaining:.0f} s)")
            self._check()
            time.sleep(min(0.25, remaining))

    # ------------------------------------------------------------------
    # Settings and the load-cell zero
    # ------------------------------------------------------------------
    def _load_settings(self):
        req = self.req
        self.rig_cfg = cfg.load(cfg.RigConfig, req.config_dir)
        self.zone = cfg.load(cfg.SafeZone, req.config_dir)
        self.att = cfg.load(cfg.Attachment, req.config_dir)
        self.arm_cfg = self.rig_cfg.arm
        if req.sample_rate_hz:
            lo, hi = _RATE_LIMITS_HZ
            if not lo <= req.sample_rate_hz <= hi:
                raise _Abort(f"The sampling rate must be between {lo:g} and "
                             f"{hi:g} Hz.")
            self.rig_cfg.daq.rate_hz = float(req.sample_rate_hz)

    def _take_zero(self, plunge_mm, what):
        """Average the load cell for the configured time (interruptible)."""
        self.status(what)
        d = self.rig_cfg.daq
        return acquire_zero(self.rig.daq, self.rig.calibration, d.zero_duration_s,
                            check=self._check, plunge_mm=plunge_mm,
                            saturation_volts=d.saturation_volts)

    def _save_zeros(self, zeros, source, flume) -> str:
        """Write the Zeros file, tell the GUI, return the file name."""
        when = dt.datetime.now()
        cal = self.rig.calibration
        path = write_zeros(zeros_path(self.req.output_dir, when), zeros, cal, when,
                           {"source": source, "flume": flume,
                            "simulated_hardware": self.rig.simulated})
        self.emit("zero", name=path.name, file=str(path), source=source,
                  time=when.strftime("%H:%M"),
                  plunge=[z.plunge_mm for z in zeros],
                  volts=[z.volts.tolist() for z in zeros],
                  wrench=[cal.wrench(z.volts).tolist() for z in zeros])
        return path.name


class ZeroRunner(_Job):
    """
    The "Zero load cell" button: average the gauge voltages for a few
    seconds, save them, hand them to the GUI. Only the DAQ is used; the arm
    and the pumps are not contacted.
    """

    def run(self) -> str:
        outcome, message = "error", ""
        try:
            self._load_settings()
            if self.rig is None:
                geo = MotionChecker(self.rig_cfg, self.zone, self.att).geo
                self.rig = build_rig(self.rig_cfg, geo, self.req.simulate,
                                     self.req.sim_time_scale)
            self.status("Zeroing: connecting to the DAQ")
            self.rig.daq.connect()
            seconds = self.rig_cfg.daq.zero_duration_s
            zero = self._take_zero(None, f"Zeroing the load cell ({seconds:g} s)")
            name = self._save_zeros([zero], "Zero load cell button",
                                    "not controlled during a manual zero")
            outcome, message = "completed", f"Load cell zeroed: {name}."
        except _Stopped:
            outcome, message = "stopped", "Zeroing cancelled."
        except _EStopped:
            self._estop_flume()
            outcome, message = "estop", "Emergency stop: zeroing cancelled."
        except (_Abort, DaqError) as e:
            outcome, message = "error", f"Zeroing failed: {e}"
        except Exception as e:
            outcome, message = "error", f"Zeroing failed: {e!r}"
            self.log("error", traceback.format_exc())
        finally:
            if self.rig is not None:
                try:
                    self.rig.daq.close()
                except Exception:
                    pass
            self.log("info" if outcome == "completed" else "error", message)
            self.status(message)
            self.emit("finished", job="zero", outcome=outcome, message=message)
        return outcome


class FlumeRunner(_Job):
    """
    The "Set flume speed" button: write one motor frequency to every pump
    drive and read it back. Only the pump drives are contacted.
    """

    def run(self) -> str:
        outcome, message = "error", ""
        try:
            self._load_settings()
            flume = self.rig_cfg.flume
            hz = float(self.req.motor_hz)
            setting = int(round(hz * 100.0)) if np.isfinite(hz) else -1
            if not 0 <= setting <= flume.max_setting:
                raise _Abort(f"The motor speed must be between 0 and "
                             f"{flume.max_setting / 100:g} Hz.")
            if self.rig is None:
                geo = MotionChecker(self.rig_cfg, self.zone, self.att).geo
                self.rig = build_rig(self.rig_cfg, geo, self.req.simulate,
                                     self.req.sim_time_scale)
            if not self.rig.pumps.enabled:
                raise _Abort("Flume control is switched off in rig.json.")
            self._check()
            self.status(f"Setting the flume to {hz:g} Hz")
            self.rig.pumps.set_setting(setting)
            reported = self.rig.pumps.get_settings()
            if any(value != setting for value in reported):
                raise PumpError(f"the drives report {reported} after being set to "
                                f"{setting}")
            speed = setting_to_speed(setting, flume)
            self.emit("flume", motor_hz=setting / 100.0, setting=setting,
                      speed_cm_s=speed)
            outcome = "completed"
            message = ("Flume stopped (0 Hz)." if setting == 0 else
                       f"Flume set to {setting / 100:g} Hz (pump setting {setting}, "
                       f"about {speed:g} cm/s).")
        except _Stopped:
            outcome, message = "stopped", "Cancelled: the flume was not changed."
        except _EStopped:
            self._estop_flume()
            outcome, message = "estop", "Emergency stop."
        except (_Abort, PumpError) as e:
            outcome, message = "error", f"Could not set the flume: {e}"
        except Exception as e:
            outcome, message = "error", f"Could not set the flume: {e!r}"
            self.log("error", traceback.format_exc())
        finally:
            self.log("info" if outcome == "completed" else "error", message)
            self.status(message)
            self.emit("finished", job="flume", outcome=outcome, message=message)
        return outcome


# ======================================================================
# Jobs that move the arm
# ======================================================================
class _ArmJob(_Job):
    """Connecting to the arm and moving it gently along pre-checked paths."""

    def __init__(self, request, emit, control: Control = None, rig: Rig = None):
        super().__init__(request, emit, control, rig)
        self._engaged = False       # True once the arm is where this job put it
        self._alive = True
        self._progress = None       # set by SeriesRunner

    # ------------------------------------------------------------------
    # Set-up
    # ------------------------------------------------------------------
    def _use_checker(self, checker: MotionChecker):
        self.checker = checker
        self.geo = checker.geo
        self.frame = checker.frame()        # DoF values <-> poses, about zero

    def _setup_arm(self):
        """Settings and safety model. Nothing is contacted yet."""
        self._load_settings()
        self._use_checker(MotionChecker(self.rig_cfg, self.zone, self.att))
        if not self.req.simulate and not self.zone.confirmed:
            raise _Abort("The safe zone has not been confirmed. Open 'Safe zone' "
                         "in the GUI, check every value against the facility and "
                         "save.")

    def _check_rig(self):
        problems = self.checker.check_rig()
        if problems:
            raise _Abort("The rig settings cannot be used: " + "; ".join(problems)
                         + ". Check the safe zone and attachment settings.")
        for warning in self.checker.warnings():
            self.log("warning", warning)

    def _build_rig(self):
        if self.rig is None:
            self.rig = build_rig(self.rig_cfg, self.geo, self.req.simulate,
                                 self.req.sim_time_scale)

    def _housekeeping(self):
        """Background thread: act on E-stop at once; report progress."""
        last = 0.0
        while self._alive:
            if self.ctl.estop.is_set():
                try:
                    self.rig.arm.emergency_stop()       # the arm first
                except Exception:
                    pass
                self._estop_flume()
                return
            now = time.perf_counter()
            p = self._progress
            if p and p["t0"] is not None and now - last >= 0.5:
                last = now
                elapsed = now - p["t0"]
                in_case = min(now - p["case_t0"], p["case_s"]) if p["case_t0"] else 0.0
                done = p["done_s"] + in_case
                self.emit("progress", elapsed_s=elapsed,
                          remaining_s=max(0.0, p["total_s"] - done),
                          fraction=min(1.0, done / p["total_s"]),
                          case_k=p["k"], n_cases=p["n"])
            time.sleep(0.02)

    def _start_housekeeping(self):
        thread = threading.Thread(target=self._housekeeping, daemon=True,
                                  name="housekeeping")
        thread.start()
        return thread

    def _connect_arm(self):
        arm = self.rig.arm
        try:
            arm.connect()
            arm.set_tcp_offset(self.geo.tcp_offset)
        except ArmError as e:
            raise _Abort(f"Could not connect: {e}") from None
        # The offline simulation is only meaningful if this code's model of
        # the arm matches the controller's: compare forward kinematics.
        pose = arm.get_pose()
        model = kin.matrix_to_pose(kin.forward(np.radians(arm.get_joints()),
                                               self.geo.tool))
        if not _close(model, pose, self.arm_cfg.model_tol_mm, self.arm_cfg.model_tol_deg):
            raise _Abort(
                "The arm model does not match the controller (TCP at "
                f"{np.round(pose, 1).tolist()} but the model gives "
                f"{np.round(model, 1).tolist()}). Check the TCP offset / "
                "attachment settings. Nothing was moved.")
        # If the arm already rests at neutral, simulate from its real joint
        # angles so the simulated arm configuration is the real one.
        if _close(pose, self.geo.neutral_pose(), 2.0, 1.0):
            self._use_checker(MotionChecker(self.rig_cfg, self.zone, self.att,
                                            seed_joints_deg=arm.get_joints()))

    # ------------------------------------------------------------------
    # Gentle moves
    # ------------------------------------------------------------------
    def _move(self, pose, what, allow_stop=True):
        """Straight-line move at transit speed; interruptible."""
        arm, a = self.rig.arm, self.arm_cfg
        start = arm.get_pose()
        if _close(start, pose, 0.5, 0.2):
            return
        self.status(what)
        arm.move_line(pose, a.transit_speed_mm_s, a.transit_acc_mm_s2)
        dist = np.linalg.norm(np.asarray(pose[:3]) - start[:3])
        t_limit = time.perf_counter() + 2.0 * dist / a.transit_speed_mm_s + 20.0
        while True:
            time.sleep(0.05)
            try:
                self._check(allow_stop)
            except _Stopped:
                arm.halt()
                raise
            fault = arm.fault()
            if fault:
                raise ArmError(f"arm fault C{fault[0]}: {fault[1]} (during {what})",
                               fault[0])
            if not arm.is_moving() and _close(arm.get_pose(), pose, 1.0, 0.5):
                return
            if time.perf_counter() > t_limit:
                arm.halt()
                raise ArmError(f"the arm did not reach its target ({what})")

    def _glide(self, v_from, v_to, what, allow_stop=True):
        """
        Slow streamed move between two sets of DoF values, every value
        changing in proportion along a smooth (minimum-jerk) time profile --
        exactly the path safety.march_dofs() simulates. Used to re-orient
        the propulsor in place. A Stop decelerates smoothly, then raises.
        """
        arm, a = self.rig.arm, self.arm_cfg
        v_from, v_to = np.asarray(v_from, float), np.asarray(v_to, float)
        delta = v_to - v_from
        # Peak speed of the minimum-jerk profile is 1.875 x the average.
        duration = max(1.0, 1.875 * max(
            np.abs(delta[:3]).max() / a.transit_speed_deg_s,
            np.linalg.norm(delta[3:]) / a.transit_speed_mm_s))
        now = arm.get_pose()
        if not _close(now, self.frame.to_pose(v_from), a.start_tol_mm, a.start_tol_deg):
            raise ArmError(f"the arm is not where the move should start ({what})")
        self.status(what)
        dt_servo = 1.0 / a.servo_rate_hz
        rpy_ref = np.asarray(now[3:], dtype=float)
        arm.enter_servo()
        stopped_at = None
        try:
            t0 = time.perf_counter()
            tick = 0
            while True:
                t = time.perf_counter() - t0
                if self.ctl.estop.is_set():
                    raise _EStopped()
                if stopped_at is None and allow_stop and self.ctl.stop.is_set():
                    stopped_at = t
                if stopped_at is not None:
                    # Path time advances ever more slowly, then stands still.
                    x = min(t - stopped_at, _GLIDE_STOP_S)
                    t_path = stopped_at + 0.5 * x + 0.5 * (_GLIDE_STOP_S / np.pi) * np.sin(
                        np.pi * x / _GLIDE_STOP_S)
                else:
                    t_path = t
                u = min(1.0, t_path / duration)
                s = u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)
                pose = self.frame.to_pose(v_from + s * delta, rpy_ref)
                rpy_ref = pose[3:]
                arm.servo(pose)
                if stopped_at is not None and t - stopped_at >= _GLIDE_STOP_S:
                    break
                if stopped_at is None and t >= duration:
                    break
                tick += 1
                _sleep_until(t0 + tick * dt_servo)
            hold_until = time.perf_counter() + a.hold_after_motion_s
            while time.perf_counter() < hold_until:
                self._check(allow_stop=False)
                time.sleep(0.02)
        finally:
            if not arm.fault() and not self.ctl.estop.is_set():
                try:
                    arm.exit_servo()
                except Exception:
                    pass
        if stopped_at is not None:
            raise _Stopped()

    def _go_neutral(self, ask: bool, allow_stop: bool):
        """
        From wherever the arm is to the neutral pose: straighten up in place,
        then two straight moves -- up to the neutral height and across, or,
        if that is not possible (a low ceiling), across first and then up.
        The whole path is simulated first; nothing moves if neither works.
        """
        arm = self.rig.arm
        neutral = self.geo.neutral_pose()
        pose = arm.get_pose()
        if _close(pose, neutral, 1.0, 0.5):
            return
        q_now = np.radians(arm.get_joints())
        failures = []
        for order in self.checker.APPROACH_ORDERS:
            problems = self.checker.check_approach(q_now, pose, order)
            if not problems:
                break
            failures.append(f"{order.capitalize()}: " + "; ".join(problems))
        else:
            raise _Abort(
                f"Cannot move safely from the arm's current position (load cell at "
                f"{_xyz(self.geo, pose)}) to the neutral position "
                f"({_xyz(self.geo, neutral)}). " + ". ".join(failures)
                + ". Jog the arm to a clearer place, or make where it is now the "
                "neutral position ('Neutral position...').")
        values = self.frame.from_pose(pose)
        upright = np.concatenate([np.zeros(3), values[3:]])
        waypoints = self.checker.approach_waypoints(self.frame.to_pose(upright), order)
        steps = (["straighten up"] if np.abs(values[:3]).max() > _UPRIGHT_TOL_DEG else []
                 ) + [what for what, _ in waypoints]
        if ask and not self.ctl.ask(
                "Move to neutral",
                "The arm will move slowly from its current position to the neutral "
                "position: " + ", then ".join(steps) + ".\n\nIs the path clear?"):
            raise _Abort("Cancelled before moving the arm.")
        self._check(allow_stop)
        if np.abs(values[:3]).max() > _UPRIGHT_TOL_DEG:
            self._glide(values, upright, "Straightening up", allow_stop)
        for what, target in waypoints:
            self._move(target, what.capitalize(), allow_stop)

    def _approach_neutral(self):
        """First move of a job: to neutral, then confirm the arm's posture."""
        arm = self.rig.arm
        # A stop during this approach just halts the arm where it is.
        self._go_neutral(ask=True, allow_stop=True)
        # The simulation assumed a particular arm configuration (elbow/wrist
        # branch). Refuse to continue in any other.
        actual = arm.get_joints()
        expected = np.degrees(self.checker.neutral_joints())
        diff = np.abs((actual - expected + 180.0) % 360.0 - 180.0).max()
        if diff > self.arm_cfg.branch_tol_deg:
            raise _Abort(
                "At the neutral pose the arm's joint angles "
                f"{np.round(actual, 1).tolist()} differ from the simulated "
                f"configuration {np.round(expected, 1).tolist()}, so the pre-check "
                "does not describe the real arm. Jog the arm into the standard "
                "posture (or update seed_joints_deg in rig.json) and start again.")

    def _to_neutral(self):
        """Return to neutral from a resting pose (the reverse of a checked move)."""
        arm = self.rig.arm
        if arm.fault():
            return
        self._move(self.geo.neutral_pose(), "Returning to the neutral pose",
                   allow_stop=False)

    def _recover(self):
        """After an arm fault: clear it and retreat slowly to neutral."""
        arm = self.rig.arm
        if not arm.fault():
            return                      # e.g. a DAQ error: _finish() goes to neutral
        if not self.arm_cfg.auto_recover_after_error:
            self._engaged = False
            self.log("warning", "Automatic recovery is disabled; the arm has been "
                                "left where it stopped.")
            return
        try:
            self.status("Recovering from the arm fault")
            time.sleep(1.0)
            self._check(allow_stop=False)
            if not arm.clear_fault():
                raise ArmError("the fault could not be cleared")
            self._go_neutral(ask=False, allow_stop=False)
            self.log("info", "Arm returned to the neutral pose after the fault.")
        except _EStopped:
            raise
        except Exception as e:
            self._engaged = False
            self.log("error", f"Automatic recovery failed ({e}). The arm has been "
                              f"left where it is; move it by hand.")


class MoveRunner(_ArmJob):
    """
    "Go to position" / "Return to neutral". The arm always goes to the
    neutral pose first; a requested position is then reached by a straight
    translation with the propulsor upright, followed by the rotation in
    place. The arm is left there when the job ends. Stop halts it in place.
    """

    def run(self) -> str:
        outcome, message = "error", ""
        housekeeper = None
        try:
            self._setup_arm()
            self._check_rig()
            self._build_rig()
            housekeeper = self._start_housekeeping()
            outcome, message = self._go()
        except _Abort as e:
            outcome, message = "error", str(e)
        except _Stopped:
            outcome, message = "stopped", "Stopped: the arm was halted where it is."
        except _EStopped:
            self._estop_flume()
            outcome, message = "estop", "Emergency stop."
        except ArmError as e:
            outcome, message = "error", f"The arm stopped: {e}"
        except Exception as e:
            outcome, message = "error", f"Unexpected error: {e!r}"
            self.log("error", traceback.format_exc())
        finally:
            self._alive = False
            if housekeeper is not None:
                housekeeper.join(timeout=2.0)
            if self.rig is not None:
                self.rig.close()
            self.log("info" if outcome == "completed" else "error", message)
            self.status("EMERGENCY STOP." if outcome == "estop" else message)
            self.emit("finished", job="move", outcome=outcome, message=message)
        return outcome

    def _go(self):
        arm = self.rig.arm
        self.status("Connecting to the arm")
        self._connect_arm()
        self.log("info", "Arm connected" + (" (SIMULATED)." if self.rig.simulated else "."))
        if self.req.target is None:
            self._approach_neutral()
            return "completed", "The arm is at the neutral pose."

        values = np.asarray(self.req.target, dtype=float)
        if values.shape != (6,) or not np.all(np.isfinite(values)):
            raise _Abort("A position needs six numbers (roll, pitch, yaw, surge, "
                         "sway, plunge).")
        where = describe_position(values)
        self.status("Checking the move (simulation)")
        problems = self.checker.check_goto(values)
        if not problems and not arm.controller_reachable(self.frame.to_pose(values)):
            problems = ["the arm controller reports the position as unreachable"]
        if problems:
            raise _Abort(f"The arm cannot go to {where} safely: "
                         + "; ".join(problems) + ". Nothing was moved.")
        self._check()
        self._approach_neutral()
        upright = np.concatenate([np.zeros(3), values[3:]])
        self._move(self.frame.to_pose(upright), f"Moving to {where}")
        if np.abs(values[:3]).max() > 0:
            self._glide(upright, values, f"Rotating to {where}")
        return "completed", f"The arm is at {where}."


class NeutralRunner(_ArmJob):
    """
    "Neutral position -> use the arm's current position". Reads the arm's
    joint angles and, if the usual checks accept that posture, stores them
    in rig.json as the neutral position. The arm is not moved.
    """

    def run(self) -> str:
        outcome, message = "error", ""
        try:
            self._setup_arm()
            problems = self.checker.geo.problems()
            if problems:
                raise _Abort("The rig settings cannot be used: " + "; ".join(problems) + ".")
            self._build_rig()
            self.status("Reading the arm's position")
            self._connect_arm()
            outcome, message = "completed", self._teach()
        except _Abort as e:
            outcome, message = "error", str(e)
        except (_Stopped, _EStopped):
            outcome, message = "stopped", "Cancelled: the neutral position was not changed."
        except ArmError as e:
            outcome, message = "error", f"Could not read the arm: {e}"
        except Exception as e:
            outcome, message = "error", f"Unexpected error: {e!r}"
            self.log("error", traceback.format_exc())
        finally:
            if self.rig is not None:
                self.rig.close()
            self.log("info" if outcome == "completed" else "error", message)
            self.status(message)
            self.emit("finished", job="neutral", outcome=outcome, message=message)
        return outcome

    def _teach(self) -> str:
        arm = self.rig.arm
        joints = np.asarray(arm.get_joints(), dtype=float)
        pose = arm.get_pose()
        where = _xyz(self.geo, pose)
        # The neutral pose must be upright: every move starts and ends there.
        rest = np.asarray(self.geo.rpy, dtype=float)
        tilt = np.abs(kin.nearest_angles(pose[3:], rest) - rest).max()
        if tilt > self.arm_cfg.start_tol_deg:
            raise _Abort(
                f"The arm (load cell at {where}) is not upright: its orientation "
                f"is {tilt:.1f} deg from the rest orientation "
                f"{np.round(rest, 2).tolist()}. Straighten it, then try again. "
                f"The neutral position was not changed.")
        # Judge the posture exactly as any other: walls, floor, ceiling,
        # water clearance, joint limits -- and the way down from there.
        candidate = cfg.load(cfg.RigConfig, self.req.config_dir)
        candidate.arm.neutral_joints_deg = [round(float(v), 3) for v in joints]
        candidate.daq.rate_hz = self.rig_cfg.daq.rate_hz
        checker = MotionChecker(candidate, self.zone, self.att)
        problems = checker.check_rig()
        if problems:
            raise _Abort(
                f"The arm's current position (load cell at {where}) cannot be the "
                f"neutral position: " + "; ".join(problems) + ". The safety model "
                f"pads the arm links by {self.arm_cfg.link_radius_mm:g} mm and keeps "
                f"{self.zone.margin_mm:g} mm from walls and floor, "
                f"{self.zone.ceiling_margin_mm:g} mm from the ceiling. The neutral "
                f"position was not changed.")
        cfg.save(candidate, self.req.config_dir)
        geo = checker.geo
        tip = geo.tip_immersion_at_neutral_mm()
        tip_text = (f"{-tip:.0f} mm above the water" if tip <= 0
                    else f"{tip:.0f} mm UNDER water")
        self.emit("neutral", joints=candidate.arm.neutral_joints_deg,
                  lab_xyz=geo.to_lab(geo.neutral_pose()[:3]).tolist(), tip_mm=float(-tip))
        for warning in checker.warnings():
            self.log("warning", warning)
        return (f"Neutral position set to where the arm is now: load cell at "
                f"{where}; propulsor tip {tip_text}.")


# ======================================================================
# The series
# ======================================================================
class SeriesRunner(_ArmJob):
    def __init__(self, request: SeriesRequest, emit, control: Control = None,
                 rig: Rig = None):
        super().__init__(request, emit, control, rig)
        self._pump_setting = None           # last known pump command; None = unknown
        self._flume_controlled = False
        self._connected = False             # the devices have been reached
        self._zeros = {}                    # plunge mean (mm) -> zero volts (auto zero)
        self._zero_source = request.zero_source or ""
        self._manual_zero = (np.asarray(request.zero_volts, dtype=float)
                             if request.zero_volts is not None else None)
        self._progress = {"t0": None, "done_s": 0.0, "total_s": 1.0,
                          "case_t0": None, "case_s": 0.0, "k": 0, "n": 0}

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------
    def run(self) -> str:
        """Run the series. Returns the outcome; never raises."""
        outcome, message = "error", ""
        housekeeper = None
        try:
            self._setup()
            housekeeper = self._start_housekeeping()
            outcome, message = self._series()
        except _Abort as e:
            outcome, message = "error", str(e)
        except _Stopped:
            outcome, message = "stopped", "Stopped by the user."
        except _EStopped:
            self._estop_flume()
            outcome, message = "estop", "Emergency stop."
        except Exception as e:
            outcome, message = "error", f"Unexpected error: {e!r}"
            self.log("error", traceback.format_exc())
        finally:
            outcome, message = self._finish(outcome, message)
            self._alive = False
            if housekeeper is not None:
                housekeeper.join(timeout=2.0)
            if self.rig is not None:
                self.rig.close()
            if message:
                self.log("info" if outcome == "completed" else "error", message)
            self.status({"completed": "Series complete.", "stopped": "Stopped.",
                         "estop": "EMERGENCY STOP.", "cancelled": "Cancelled."}
                        .get(outcome, f"Error: {message}"))
            self.emit("finished", job="series", outcome=outcome, message=message)
        return outcome

    def _finish(self, outcome, message):
        """
        Leave the rig safe, however the series ended: arm to neutral (unless
        E-stopped), flume stopped. The flume is left alone only if the series
        ended before it reached the hardware at all.
        """
        if self.rig is None:
            return outcome, message
        if outcome != "estop" and self._engaged:
            try:
                self._to_neutral()
            except _EStopped:
                self._estop_flume()
                outcome, message = "estop", "Emergency stop."
            except Exception as e:
                self.log("error", f"Could not return to the neutral pose: {e}. "
                                  f"The arm has been left where it is.")
        # (An E-stop has already stopped the flume; _pump_setting None means
        # the drives' state is unknown, so stop them to be sure.)
        if (outcome != "estop" and self._connected and self._flume_controlled
                and self._pump_setting != 0):
            try:
                self.rig.pumps.set_setting(0)
                self._pump_setting = 0
                self.log("info", "Flume stopped.")
            except Exception as e:
                self.log("error", f"Could not stop the flume: {e}")
        return outcome, message

    # ------------------------------------------------------------------
    # Set-up
    # ------------------------------------------------------------------
    def _setup(self):
        req = self.req
        self._load_settings()
        self._use_checker(MotionChecker(self.rig_cfg, self.zone, self.att))
        self.opts = SeriesOptions(req.wait_s, req.include_inertial,
                                  req.dry_between_runs, req.auto_zero)

        self.status("Loading the spreadsheet")
        self.sheet = CaseSheet.load(req.spreadsheet)
        problems = self.sheet.problems()
        if problems:
            raise _Abort("The spreadsheet cannot be used: " + "; ".join(problems) + ".")
        if not self.sheet.rows:
            raise _Abort("The spreadsheet has no cases.")
        if not req.simulate and not self.zone.confirmed:
            raise _Abort("The safe zone has not been confirmed. Open 'Safe zone' "
                         "in the GUI, check every value against the facility and "
                         "save.")
        self.folder = SeriesFolder(req.output_dir, req.spreadsheet, req.addendum)
        self.folder.prepare(req.mode)
        self.book = SeriesBook(self.sheet, self.folder, self.log)
        self._build_rig()

    def _flag(self, index, is_done=None, error=None):
        self.book.set_flags(index, is_done, error)
        self.emit("flags", index=index, is_done=self.sheet.get_flag(index, "isDone"),
                  error=self.sheet.get_flag(index, "error"))

    # ------------------------------------------------------------------
    # The series
    # ------------------------------------------------------------------
    def _series(self):
        req = self.req
        to_run = self.book.plan(req.mode, req.include_inertial)
        for i in range(len(self.sheet.rows)):
            self.emit("flags", index=i, is_done=self.sheet.get_flag(i, "isDone"),
                      error=self.sheet.get_flag(i, "error"))
        skipped = len(self.sheet.rows) - len(to_run)
        if skipped:
            self.log("info", f"{skipped} case(s) already done; skipping them.")
        if not to_run:
            return "completed", "Nothing to do: every case is already done."

        self._check_rig()
        self.status("Connecting to the hardware")
        self._connect()

        runnable = self._precheck(to_run)
        n_bad = len(to_run) - len(runnable)
        if n_bad:
            self.log("warning", f"{n_bad} of {len(to_run)} case(s) are not possible "
                                f"and are flagged error = 1.")
            if not runnable:
                return "error", "No case can be run."
            if not self.ctl.ask(
                    "Problem cases",
                    f"{n_bad} of {len(to_run)} cases cannot be run safely and have "
                    f"been flagged error = 1 (details in the error log).\n\n"
                    f"Continue with the remaining {len(runnable)} cases?"):
                return "cancelled", "Cancelled: some cases are not possible."
        self._check()

        self._approach_neutral()
        self._engaged = True        # from here on, any ending returns to neutral

        # Time estimate for the progress bar.
        estimates, zero_s = self._estimates(runnable)
        t_series = time.perf_counter()
        self._progress.update(t0=t_series, total_s=sum(estimates.values()) + zero_s,
                              done_s=0.0, n=len(runnable))

        if req.auto_zero:
            self._progress.update(case_t0=time.perf_counter(), case_s=zero_s)
            try:
                self._auto_zero(runnable)
            except (ArmError, DaqError, PumpError) as e:
                if self.ctl.estop.is_set():
                    raise _EStopped() from None
                self.log("error", f"The load-cell zero failed: {e}")
                self.status(f"Error: {e}")
                self._recover()
                return "error", f"Series stopped: the load-cell zero failed ({e})"
            self._progress.update(done_s=zero_s, case_t0=None)

        for k, (index, (case, check)) in enumerate(runnable.items(), start=1):
            self._check()
            self.case_number = case.number
            self._progress.update(case_t0=time.perf_counter(), case_s=estimates[index],
                                  k=k)
            self.emit("case_started", index=index, k=k, n=len(runnable))
            try:
                self._run_case(case, check)
            except _EStopped:
                self._flag(index, is_done=0, error=ERR_RUNTIME)
                raise
            except (ArmError, DaqError, PumpError) as e:
                self._flag(index, is_done=0, error=ERR_RUNTIME)
                if self.ctl.estop.is_set():         # an E-stop also faults the arm
                    raise _EStopped() from None
                self.log("error", f"Run-time error: {e}")
                self.status(f"Error: {e}")
                self._recover()
                return "error", f"Series stopped at case {case.number}: {e}"
            self._flag(index, is_done=1, error=ERR_NONE)
            self.emit("case_finished", index=index)
            self._progress["done_s"] += estimates[index]
            self._progress["case_t0"] = None
            self.case_number = None
        return "completed", (f"Series complete: {len(runnable)} case(s) recorded in "
                             f"{_hms(time.perf_counter() - t_series)}.")

    def _connect(self):
        rig = self.rig
        self._connect_arm()
        try:
            rig.daq.connect()
            settings = rig.pumps.get_settings()     # read only: nothing is changed
        except (DaqError, PumpError) as e:
            raise _Abort(f"Could not connect: {e}") from None
        # No drives: flume control is switched off in rig.json. Drives that
        # disagree: treat the speed as unknown, so the first case sets it.
        self._flume_controlled = bool(settings)
        self._pump_setting = settings[0] if len(set(settings)) == 1 else None
        if not self._flume_controlled:
            self.log("warning", "Flume control is switched off (rig.json): set the "
                                "flow speed by hand. No settling time is added.")
        self._connected = True
        self.log("info", "Hardware connected"
                 + (" (SIMULATED)." if rig.simulated else "."))

    def _precheck(self, to_run) -> dict:
        """Check every case; flag the impossible ones. Returns {index: (case, check)}."""
        arm = self.rig.arm
        runnable = {}
        for k, index in enumerate(to_run):
            self._check()
            self.case_number = index + 1
            self.status(f"Pre-checking case {index + 1} ({k + 1}/{len(to_run)})")
            try:
                case = self.sheet.parse_row(index)
            except ValueError as e:
                problems = [str(e)]
            else:
                check = self.checker.check_case(case, self.req.include_inertial)
                problems = list(check.problems)
                if not problems:        # second opinion from the controller
                    for label, pose in self.checker.sample_poses(
                            case, self.req.include_inertial):
                        if not arm.controller_reachable(pose):
                            problems = [f"{label}: the arm controller reports the "
                                        f"pose as unreachable"]
                            break
            if problems:
                self._flag(index, error=ERR_INFEASIBLE)
                self.log("warning", "Not possible: " + "; ".join(problems))
            else:
                runnable[index] = (case, check)
        self.case_number = None
        return runnable

    def _estimates(self, runnable):
        """({row index: seconds}, seconds for the auto zero), for progress and ETA."""
        cases = [case for case, _ in runnable.values()]
        lifts = {case.number: check.air_lift
                 for case, check in runnable.values() if check.air_lift is not None}
        running = self._pump_setting != 0
        speed = (setting_to_speed(self._pump_setting, self.rig_cfg.flume)
                 if self._pump_setting is not None else -1.0)   # -1: unknown
        per_case, zero_s = series_seconds(cases, self.geo, self.rig_cfg, self.opts,
                                          lifts, speed, running)
        return dict(zip(runnable, per_case)), zero_s

    # ------------------------------------------------------------------
    # Travel between resting poses
    # ------------------------------------------------------------------
    def _travel(self, target, what):
        """
        Translate to the upright pose `target` using only paths the pre-check
        has simulated: along the station's vertical line, or to/from the
        neutral pose. Anything else goes via neutral.
        """
        here = self.rig.arm.get_pose()
        if _close(here, target, 0.5, 0.2):
            return
        geo = self.geo
        at_neutral = _close(here, geo.neutral_pose(), 1.0, 0.5)
        if not at_neutral and not (geo.on_station_line(here)
                                   and geo.on_station_line(target)):
            self._move(geo.neutral_pose(), "Returning to the neutral pose first")
        self._move(target, what)

    def _lift_dry(self):
        """Raise the load cell out of the water (for the wait between runs)."""
        geo = self.geo
        here = self.rig.arm.get_pose()
        dry = geo.dry_pose()
        if not geo.on_station_line(here):
            self._travel(geo.neutral_pose(), "Lifting the load cell out of the water")
        elif here[2] < dry[2]:
            self._move(dry, "Lifting the load cell out of the water")

    # ------------------------------------------------------------------
    # Flume and load-cell zero
    # ------------------------------------------------------------------
    def _set_flume(self, speed_cm_s):
        """Set the flow speed. Returns (pump setting, whether it changed)."""
        setting = speed_to_setting(speed_cm_s, self.rig_cfg.flume)
        changed = self._flume_controlled and setting != self._pump_setting
        if changed:
            self.status(f"Setting the flume to {speed_cm_s:g} cm/s")
            self.rig.pumps.set_setting(setting)
            self._pump_setting = setting
            self.log("info", f"Flume speed {speed_cm_s:g} cm/s (pump setting {setting}).")
        return setting, changed

    def _auto_zero(self, runnable):
        """
        Zero the load cell in still water, once at every immersion (plunge
        mean offset) the series uses: buoyancy, and so the offset, changes
        with it. Each zero is taken at the resting pose of the first case
        with that immersion.
        """
        flume, daq = self.rig_cfg.flume, self.rig_cfg.daq
        first = {}
        for case, _ in runnable.values():
            first.setdefault(float(case.dofs["plunge"].mean), case)
        if not self._flume_controlled:
            self.log("warning", "Auto zero: the program cannot stop the flume "
                                "(control is off). Make sure the water is still.")
            state = "not controlled by the program"
        else:
            if self._pump_setting != 0:
                self.status("Zeroing: stopping the flume")
                self.rig.pumps.set_setting(0)
                self._pump_setting = 0
                self.log("info", "Flume stopped for the load-cell zero.")
                self._wait(flume.zero_settle_s, "Zeroing: waiting for the water to settle")
            state = "stopped (pump setting 0)"
        zeros = []
        for plunge, case in first.items():
            label = f"Zeroing at plunge {plunge:g} mm"
            self._travel(self.checker.plan(case).rest_pose(), f"{label}: moving there")
            self._wait(daq.zero_wait_s, f"{label}: settling")
            zero = self._take_zero(plunge, f"{label}: measuring ({daq.zero_duration_s:g} s)")
            zeros.append(zero)
            self._zeros[plunge] = zero.volts
        self._zero_source = self._save_zeros(
            zeros, f"auto zero, series {self.folder.prefix}", state)
        self.log("info", f"Load cell zeroed at {len(zeros)} immersion(s): "
                         f"{self._zero_source}.")

    def _zero_for(self, case):
        """Zero offsets (6 volts) to subtract for this case, or None."""
        return self._zeros.get(float(case.dofs["plunge"].mean), self._manual_zero)

    # ------------------------------------------------------------------
    # One case
    # ------------------------------------------------------------------
    def _run_case(self, case, check):
        req = self.req
        setting, changed = self._set_flume(case.flume_speed_cm_s)
        # A change of flow speed needs extra time to equilibrate.
        wait = req.wait_s + (self.rig_cfg.flume.settle_s if changed else 0.0)
        settling = ", flume settling" if changed else ""
        plan = self.checker.plan(case)

        if req.dry_between_runs:
            # Wait with the load cell out of the water, then go down.
            self._lift_dry()
            self._wait(wait, f"Waiting (load cell drying{settling})")
            self._travel(plan.rest_pose(), "Lowering to the starting position")
        else:
            self._travel(plan.rest_pose(), "Moving to the starting position")
            self._wait(wait, "Waiting" + (" (flume settling)" if changed else ""))

        record = self._oscillate(case, plan, inertial=False, pump_setting=setting)
        self._save(record)

        if req.include_inertial:
            plan = self.checker.plan(case, check.air_lift)
            self._travel(plan.rest_pose(), "Inertial run: lifting out of the water")
            self._wait(AIR_SETTLE_S, "Inertial run: settling")
            record = self._oscillate(case, plan, inertial=True, pump_setting=setting,
                                     lift=check.air_lift)
            self._save(record)

    def _save(self, rec: RunRecord):
        self.status("Saving")
        stem = file_stem(self.folder.prefix, rec.case.number, rec.started, rec.inertial)
        cal = self.rig.calibration
        txt = write_txt(rec, cal, self.folder.data_path(stem, "txt"))
        write_mat(rec, cal, self.folder.data_path(stem, "mat"))
        self.log("info", f"Saved {txt.name} (+ .mat), {len(rec.t)} samples.")
        # For the GUI: a thinned time history, the phase average over the
        # measured periods, and the mean loads (all from the full data).
        step = max(1, len(rec.t) // _PLOT_POINTS)
        phase, cycle = phase_average(rec.t, rec.wrench, rec.case.period)
        self.emit("case_data", number=rec.case.number, inertial=rec.inertial,
                  t=rec.t[::step], wrench=rec.wrench[::step],
                  phase=phase, phase_wrench=cycle, mean=rec.wrench.mean(axis=0),
                  n_periods=rec.case.n_periods, zeroed=bool(np.any(rec.zero_volts)),
                  units=(cal.force_units, cal.torque_units))

    def _propulsor_info(self) -> dict:
        """Propulsor size and rotation-axis positions, for the file headers."""
        a = self.att
        return {
            "propulsor_span_mm": a.span_mm,
            "propulsor_chord_mm": a.chord_mm,
            "propulsor_thickness_mm": a.thickness_mm,
            "flange_to_propulsor_top_mm": a.top_to_flange_mm,
            "flange_to_load_cell_mm": a.loadcell_to_flange_mm,
            "flange_axis_from_le_mm": a.flange_axis_from_le_mm,    # le = leading edge
            "rotation_axes": "positions from the top corner of the propulsor on its "
                             "leading edge; x along the chord toward the trailing edge, "
                             "y across the thickness (left facing downstream), z up",
            "roll_axis_y_mm": a.roll_axis_y_mm,
            "roll_axis_z_mm": a.roll_axis_z_mm,
            "pitch_axis_x_mm": a.pitch_axis_x_mm,
            "pitch_axis_z_mm": a.pitch_axis_z_mm,
            "yaw_axis_x_mm": a.yaw_axis_x_mm,
            "yaw_axis_y_mm": a.yaw_axis_y_mm,
        }

    # ------------------------------------------------------------------
    # The oscillation itself
    # ------------------------------------------------------------------
    def _oscillate(self, case, plan, inertial, pump_setting, lift=0.0) -> RunRecord:
        """
        Ramp up, measure, ramp down, starting and ending at plan.rest_pose().
        Returns the measured periods. Raises _Stopped / _EStopped / ArmError
        / DaqError.
        """
        arm, a = self.rig.arm, self.arm_cfg
        prefix = "Inertial run: " if inertial else ""
        rest = plan.rest_pose()
        started = dt.datetime.now()

        rec = DaqRecorder(self.rig.daq, self.rig.calibration,
                          self.rig_cfg.daq.overload_fraction,
                          self.rig_cfg.daq.saturation_volts)
        rec.start()
        in_servo = False
        try:
            rec.wait_ready()
            rec.set_reference()
            if not _close(arm.get_pose(), rest, a.start_tol_mm, a.start_tol_deg):
                raise ArmError("the arm is not at the starting pose; not starting "
                               "the motion")
            arm.enter_servo()
            in_servo = True
            fs = rec.daq.rate_hz
            sync = rec.sync
            # tau = 0 (start of the ramp) is pinned to a DAQ sample.
            n_start = int(np.ceil((sync.daq_time() + _LEAD_IN_S) * fs))
            t0 = n_start / fs
            n_first = n_start + int(round(plan.t_startup * fs))   # first measured sample
            n_meas = int(round(plan.t_measure * fs))

            dt_servo = 1.0 / a.servo_rate_hz
            poll = max(1, int(a.pose_poll_divider))
            cmd_t, cmd_v, meas_t, meas_pose = [], [], [], []
            rpy_ref = np.asarray(rest[3:], dtype=float)
            stop_tau, stop_reason, phase, late, tick = None, None, -1, 0, 0
            t_loop0 = time.perf_counter()

            while True:
                now = time.perf_counter()
                tau = sync.daq_time(now) - t0
                if self.ctl.estop.is_set():
                    raise _EStopped()
                if stop_tau is None:
                    if self.ctl.stop.is_set():
                        stop_tau, stop_reason = max(tau, 0.0), "stop"
                    elif rec.problem:
                        stop_tau, stop_reason = max(tau, 0.0), "daq"
                    if stop_tau is not None:
                        self.status(prefix + "Stopping: fading the motion out")
                end = (plan.t_total if stop_tau is None
                       else min(plan.t_total, stop_tau + a.stop_ramp_s))
                if tau >= end:
                    break

                # Announce the phase when it changes.
                new_phase = (0 if tau < plan.t_startup
                             else 1 if tau < plan.t_startup + plan.t_measure else 2)
                if new_phase != phase and stop_tau is None:
                    phase = new_phase
                    self.status(prefix + ("Ramping up", "Measuring", "Ramping down")[phase])

                # Set-point for this instant of DAQ time.
                tau_cmd = max(tau, 0.0) + (a.command_lead_s if tau > 0 else 0.0)
                values = plan.dof_values(tau_cmd, stop_tau, a.stop_ramp_s)[0]
                pose = plan.frame.to_pose(values, rpy_ref)
                rpy_ref = pose[3:]
                arm.servo(pose)
                cmd_t.append(tau)
                cmd_v.append(values)

                if tick % poll == 0:        # actual pose, stamped in DAQ time
                    ta = time.perf_counter()
                    actual = arm.get_pose()
                    tb = time.perf_counter()
                    meas_t.append(sync.daq_time(0.5 * (ta + tb)) - t0)
                    meas_pose.append(actual)

                tick += 1
                deadline = t_loop0 + tick * dt_servo
                if time.perf_counter() > deadline:
                    late += 1
                    # Never try to catch up with a burst of set-points.
                    tick = int((time.perf_counter() - t_loop0) / dt_servo) + 1
                    deadline = t_loop0 + tick * dt_servo
                _sleep_until(deadline)

            # Motion is over and the arm is back at rest.
            hold_until = time.perf_counter() + a.hold_after_motion_s
            while time.perf_counter() < hold_until:
                self._check(allow_stop=False)
                time.sleep(0.02)
            arm.exit_servo()
            in_servo = False

            if stop_reason == "stop":
                raise _Stopped()
            if stop_reason == "daq":
                raise DaqError(rec.problem)
            if not rec.wait_for(n_first + n_meas):
                raise DaqError(rec.problem or "the DAQ stopped delivering data")
        finally:
            rec.stop()
            if in_servo and not arm.fault() and not self.ctl.estop.is_set():
                try:
                    arm.exit_servo()
                except Exception:
                    pass

        volts = rec.block(n_first, n_meas)
        if len(volts) < n_meas:
            raise DaqError("fewer samples recorded than expected")
        # Exact time of each kept sample relative to the start of measurement.
        t = (n_first - n_start + np.arange(n_meas)) / fs - plan.t_startup
        meas_t = np.array(meas_t)
        arm_actual = plan.frame.from_pose(np.array(meas_pose))
        actual = np.column_stack([np.interp(t, meas_t - plan.t_startup, arm_actual[:, j])
                                  for j in range(6)])
        if late:
            self.log("warning", f"{late} of {tick} set-points were sent late.")
        zero = self._zero_for(case)
        zero_volts = np.zeros(6) if zero is None else np.asarray(zero, dtype=float)
        info = {
            "series": self.folder.name,
            "file_name_addendum": self.folder.addendum,
            "spreadsheet": str(self.req.spreadsheet),
            "flume_speed_demand_cm_s": case.flume_speed_cm_s,
            "pump_setting_hz_x100": pump_setting,
            "simulated_hardware": self.rig.simulated,
            "frame": "lab: x downstream, y left facing downstream, z up; "
                     "roll/pitch/yaw about x/y/z, surge/sway/plunge along x/y/z",
            "zero_position": "propulsor midway between the walls, abeam of the arm "
                             "base, top at the water surface, unrotated",
            "rotation_order": ("R = Rx(roll) Ry(pitch) Rz(yaw)"
                               if self.rig_cfg.frame.yaw_axis == "body"
                               else "R = Rz(yaw) Ry(pitch) Rx(roll)"),
            "air_lift_mm": f"{lift:.3f}",
            **self._propulsor_info(),
            "zero_position_arm_pose_xyz_rpy": " ".join(
                f"{v:.3f}" for v in self.geo.zero_pose()),
            "tcp_offset_xyz_rpy": " ".join(f"{v:.3f}" for v in self.geo.tcp_offset),
            "triangle_corner_fraction": self.rig_cfg.motion.triangle_corner_fraction,
            "ramp_corner_fraction": self.rig_cfg.motion.ramp_corner_fraction,
            "servo_rate_hz": a.servo_rate_hz,
            "late_setpoints": late,
            "wait_s": self.req.wait_s,
            "dry_between_runs": self.req.dry_between_runs,
            "zero_source": (self._zero_source if zero is not None
                            else "none (load cell not zeroed)"),
        }
        return RunRecord(case=case, inertial=inertial, started=started, rate_hz=fs,
                         t=t, volts=volts,
                         wrench=self.rig.calibration.wrench(volts - zero_volts),
                         demand=plan.demand(t), actual=actual,
                         arm_t=meas_t - plan.t_startup, arm_actual=arm_actual,
                         cmd_t=np.array(cmd_t) - plan.t_startup,
                         cmd_values=np.array(cmd_v), info=info, zero_volts=zero_volts)
