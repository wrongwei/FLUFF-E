"""
runner.py -- runs a series of cases. No GUI code; no direct hardware code.

SeriesRunner.run() is the whole experiment:

    1. load the spreadsheet, prepare the series folder
    2. pre-check every case offline (safety.py), then again with the arm's
       own controller; flag impossible cases (error = 1) and ask the user
       whether to carry on without them
    3. bring the arm to the neutral pose
    4. for each case:  set flume speed -> position -> wait -> ramp up ->
       measure -> ramp down -> save -> [repeat in air] -> flag isDone
    5. return to neutral

It talks to the outside world through two small objects, so the same code
runs in a child process under the GUI (runner_process.py) and directly in
the unit tests:

    emit(kind, **data)   progress, status, log lines, questions
    control              .stop / .estop events and .ask() for decisions

Stopping, in increasing order of urgency:
    Stop          the oscillation fades to zero over a couple of seconds, the
                  arm returns to neutral, the series ends.
    Arm fault     (e.g. a collision detected by the controller) the arm has
                  already stopped itself; error = 2 is recorded, the fault is
                  cleared, the arm is brought slowly back to neutral, the
                  series ends.
    E-stop        the arm is halted immediately and nothing further is
                  commanded. A dedicated thread does this, so it works even
                  while the main thread is busy.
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
from .cases import CaseSheet, ERR_INFEASIBLE, ERR_NONE, ERR_RUNTIME
from .clocksync import DaqRecorder
from .datafile import RunRecord, file_stem, write_mat, write_txt
from .flume import speed_to_setting
from .hardware.base import ArmError, DaqError, PumpError
from .hardware.rig import Rig, build_rig
from .safety import MotionChecker
from .series import SeriesBook, SeriesFolder

_LEAD_IN_S = 0.25        # arm holds still this long before the ramp starts
_AIR_SETTLE_S = 2.0      # pause after lifting out, before the run in air
_PLOT_POINTS = 4000      # most points per trace sent to the GUI


@dataclass
class SeriesRequest:
    """What the user asked for when pressing Start."""
    spreadsheet: str
    output_dir: str
    mode: str = "new"                 # new | overwrite | append
    wait_s: float = 10.0
    include_inertial: bool = False
    dry_between_runs: bool = False
    stop_pumps_at_end: bool = True
    simulate: bool = False
    config_dir: str = None            # default: <repo>/config
    sim_time_scale: float = 1.0       # speeds up simulated transit moves


class Control:
    """Stop/E-stop flags and yes/no questions, as seen by the runner."""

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
    """The series cannot (or should not) continue; message says why."""


def _sleep_until(deadline: float) -> None:
    """Sleep to an absolute perf_counter time; spin for the last half millisecond."""
    while True:
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            return
        if remaining > 0.001:
            time.sleep(remaining - 0.0005)


def _close(pose_a, pose_b, tol_mm, tol_deg) -> bool:
    d_ang = np.abs(kin.nearest_angles(pose_a[3:], pose_b[3:]) - np.asarray(pose_b[3:]))
    return (np.linalg.norm(np.asarray(pose_a[:3]) - np.asarray(pose_b[:3])) <= tol_mm
            and d_ang.max() <= tol_deg)


class SeriesRunner:
    def __init__(self, request: SeriesRequest, emit, control: Control = None,
                 rig: Rig = None):
        self.req = request
        self._emit = emit
        self.ctl = control or Control()
        self.rig = rig                      # injected by tests; else built in run()
        self.case_number = None             # for log lines
        self._engaged = False               # True once the arm is where we put it
        self._pump_setting = None
        self._flume_changed_at = None
        self._progress = {"t0": None, "done_s": 0.0, "total_s": 1.0,
                          "case_t0": None, "case_s": 0.0}
        self._alive = True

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

    def _housekeeping(self):
        """Background thread: act on E-stop at once; report progress."""
        last = 0.0
        while self._alive:
            if self.ctl.estop.is_set():
                try:
                    self.rig.arm.emergency_stop()
                except Exception:
                    pass
                return
            now = time.perf_counter()
            p = self._progress
            if p["t0"] is not None and now - last >= 0.5:
                last = now
                elapsed = now - p["t0"]
                in_case = min(now - p["case_t0"], p["case_s"]) if p["case_t0"] else 0.0
                done = p["done_s"] + in_case
                self.emit("progress", elapsed_s=elapsed,
                          remaining_s=max(0.0, p["total_s"] - done),
                          fraction=min(1.0, done / p["total_s"]))
            time.sleep(0.02)

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------
    def run(self) -> str:
        """Run the series. Returns the outcome; never raises."""
        outcome, message = "error", ""
        housekeeper = None
        try:
            self._setup()
            housekeeper = threading.Thread(target=self._housekeeping, daemon=True,
                                           name="housekeeping")
            housekeeper.start()
            outcome, message = self._series()
        except _Abort as e:
            outcome, message = "error", str(e)
        except _Stopped:
            outcome, message = "stopped", "Stopped by the user."
        except _EStopped:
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
            self.emit("finished", outcome=outcome, message=message)
        return outcome

    def _finish(self, outcome, message):
        """Leave the rig safe: arm to neutral (unless E-stopped), pumps off."""
        if self.rig is None:
            return outcome, message
        if outcome != "estop" and self._engaged:
            try:
                self._to_neutral()
            except _EStopped:
                outcome, message = "estop", "Emergency stop."
            except Exception as e:
                self.log("error", f"Could not return to the neutral pose: {e}. "
                                  f"The arm has been left where it is.")
        if self.req.stop_pumps_at_end and self._pump_setting:
            try:
                self.rig.pumps.set_setting(0)
                self.log("info", "Pumps stopped.")
            except Exception as e:
                self.log("error", f"Could not stop the pumps: {e}")
        return outcome, message

    # ------------------------------------------------------------------
    # Set-up
    # ------------------------------------------------------------------
    def _setup(self):
        req = self.req
        self.rig_cfg = cfg.load(cfg.RigConfig, req.config_dir)
        self.zone = cfg.load(cfg.SafeZone, req.config_dir)
        self.att = cfg.load(cfg.Attachment, req.config_dir)
        self.arm_cfg = self.rig_cfg.arm
        self.checker = MotionChecker(self.rig_cfg, self.zone, self.att)
        self.geo = self.checker.geo

        self.status("Loading the spreadsheet")
        self.sheet = CaseSheet.load(req.spreadsheet)
        missing = self.sheet.missing_columns()
        if missing:
            raise _Abort(f"The spreadsheet has no column for: {', '.join(missing)}")
        if not self.sheet.rows:
            raise _Abort("The spreadsheet has no cases.")
        if not req.simulate and not self.zone.confirmed:
            raise _Abort("The safe zone has not been confirmed. Open 'Safe zone' "
                         "in the GUI, check every value against the facility and "
                         "save.")
        self.folder = SeriesFolder(req.output_dir, req.spreadsheet)
        self.folder.prepare(req.mode)
        self.book = SeriesBook(self.sheet, self.folder, self.log)
        if self.rig is None:
            self.rig = build_rig(self.rig_cfg, self.geo, req.simulate,
                                 req.sim_time_scale)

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

        problems = self.checker.check_rig()
        if problems:
            raise _Abort("The neutral pose is not usable: " + "; ".join(problems)
                         + ". Check the safe zone and attachment settings.")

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

        # Time estimate for the progress bar.
        estimates = self._estimates(runnable)
        self._progress.update(t0=time.perf_counter(), total_s=sum(estimates.values()),
                              done_s=0.0)

        for index, (case, check) in runnable.items():
            self._check()
            self.case_number = case.number
            self._progress.update(case_t0=time.perf_counter(), case_s=estimates[index])
            self.emit("case_started", index=index)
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
        return "completed", f"Series complete: {len(runnable)} case(s) recorded."

    def _connect(self):
        rig = self.rig
        try:
            rig.arm.connect()
            rig.arm.set_tcp_offset(self.geo.tcp_offset)
            rig.daq.connect()
        except (ArmError, DaqError) as e:
            raise _Abort(f"Could not connect: {e}") from None
        self.log("info", "Hardware connected"
                 + (" (SIMULATED)." if rig.simulated else "."))
        # The offline simulation is only meaningful if this code's model of
        # the arm matches the controller's: compare forward kinematics.
        pose = rig.arm.get_pose()
        model = kin.matrix_to_pose(kin.forward(np.radians(rig.arm.get_joints()),
                                               self.geo.tool))
        if not _close(model, pose, self.arm_cfg.model_tol_mm, self.arm_cfg.model_tol_deg):
            raise _Abort(
                "The arm model does not match the controller (TCP at "
                f"{np.round(pose, 1).tolist()} but the model gives "
                f"{np.round(model, 1).tolist()}). Check the TCP offset / "
                "attachment settings. Nothing was moved.")

    def _precheck(self, to_run) -> dict:
        """Check every case; flag the impossible ones. Returns {index: (case, check)}."""
        arm = self.rig.arm
        # If the arm already rests at neutral, simulate from its real joint
        # angles so the simulated arm configuration is the real one.
        if _close(arm.get_pose(), self.geo.neutral_pose(), 2.0, 1.0):
            self.checker = MotionChecker(self.rig_cfg, self.zone, self.att,
                                         seed_joints_deg=arm.get_joints())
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

    def _estimates(self, runnable) -> dict:
        """Rough duration of each case (s), for the progress bar and ETA."""
        speed = self.arm_cfg.transit_speed_mm_s
        z_neutral = self.geo.neutral_pose()[2]
        out, last_speed = {}, None
        for index, (case, check) in runnable.items():
            z_water = self.geo.water_pose(case.depth_mm)[2]
            t = self.req.wait_s + case.t_total + 3.0 + (z_neutral - z_water) / speed
            if case.flume_speed_cm_s != last_speed and case.flume_speed_cm_s > 0:
                t = max(t, self.rig_cfg.flume.settle_s + case.t_total + 3.0)
            last_speed = case.flume_speed_cm_s
            if self.req.include_inertial and check.air_pose:
                t += (case.t_total + 3.0 + _AIR_SETTLE_S
                      + (check.air_pose[2] - z_water) / speed)
            out[index] = t
        return out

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

    def _approach_neutral(self):
        """First move of a series: from wherever the arm is to neutral."""
        arm = self.rig.arm
        neutral = self.geo.neutral_pose()
        pose = arm.get_pose()
        if not _close(pose, neutral, 1.0, 0.5):
            problems = self.checker.check_approach(np.radians(arm.get_joints()), pose)
            if problems:
                raise _Abort("Cannot move safely from the arm's current position "
                             "to the neutral pose (" + "; ".join(problems) + "). "
                             "Jog the arm clear by hand, then start again.")
            if not self.ctl.ask(
                    "Move to neutral",
                    "The arm will move slowly from its current position straight "
                    "up to the neutral height, then across to the neutral pose.\n\n"
                    "Is the path clear?"):
                raise _Abort("Cancelled before moving the arm.")
            self._check()
            above = pose.copy()
            above[2] = max(pose[2], neutral[2])
            # A stop during this approach just halts the arm where it is.
            self._move(above, "Lifting to the neutral height")
            self._move(neutral, "Moving to the neutral pose")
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
        self._engaged = True        # from here on, any ending returns to neutral

    def _to_neutral(self):
        """Return to neutral from any resting pose on the station line."""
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
            # Back to rest at the current station first (inside the envelope
            # of the motion that was just running), then straight up.
            rest = arm.get_pose()
            rest[:2] = self.geo.neutral_pose()[:2]
            rest[3:] = self.geo.rpy
            self._move(rest, "Recovering: straightening up", allow_stop=False)
            self._move(self.geo.neutral_pose(), "Recovering: returning to neutral",
                       allow_stop=False)
            self.log("info", "Arm returned to the neutral pose after the fault.")
        except _EStopped:
            raise
        except Exception as e:
            self._engaged = False
            self.log("error", f"Automatic recovery failed ({e}). The arm has been "
                              f"left where it is; move it by hand.")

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
    # One case
    # ------------------------------------------------------------------
    def _set_flume(self, speed_cm_s):
        setting = speed_to_setting(speed_cm_s, self.rig_cfg.flume)
        if setting != self._pump_setting:
            self.status(f"Setting the flume to {speed_cm_s:g} cm/s")
            self.rig.pumps.set_setting(setting)
            self._pump_setting = setting
            self._flume_changed_at = time.perf_counter()
            self.log("info", f"Flume speed {speed_cm_s:g} cm/s (pump setting {setting}).")
        return setting

    def _settle_time(self):
        """Wait between cases, extended if the flume speed has just changed."""
        wait = self.req.wait_s
        if self._flume_changed_at is not None and self._pump_setting:
            since = time.perf_counter() - self._flume_changed_at
            wait = max(wait, self.rig_cfg.flume.settle_s - since)
        return wait

    def _run_case(self, case, check):
        req, geo = self.req, self.geo
        setting = self._set_flume(case.flume_speed_cm_s)
        water = geo.water_pose(case.depth_mm)

        if req.dry_between_runs:
            # Wait with the load cell out of the water, then go down.
            dry = geo.dry_pose()
            if self.rig.arm.get_pose()[2] < dry[2]:
                self._move(dry, "Lifting the load cell out of the water")
            self._wait(self._settle_time(), "Waiting (load cell drying)")
            self._move(water, "Lowering to the immersion depth")
        else:
            self._move(water, "Moving to the immersion depth")
            self._wait(self._settle_time(), "Waiting")

        record = self._oscillate(case, water, inertial=False, pump_setting=setting)
        self._save(record)

        if req.include_inertial:
            self._move(np.array(check.air_pose), "Inertial run: lifting out of the water")
            self._wait(_AIR_SETTLE_S, "Inertial run: settling")
            record = self._oscillate(case, np.array(check.air_pose), inertial=True,
                                     pump_setting=setting)
            self._save(record)

    def _save(self, rec: RunRecord):
        self.status("Saving")
        stem = file_stem(self.folder.name, rec.case.number, rec.started, rec.inertial)
        cal = self.rig.calibration
        txt = write_txt(rec, cal, self.folder.data_path(stem, "txt"))
        write_mat(rec, cal, self.folder.data_path(stem, "mat"))
        self.log("info", f"Saved {txt.name} (+ .mat), {len(rec.t)} samples.")
        step = max(1, len(rec.t) // _PLOT_POINTS)
        self.emit("case_data", number=rec.case.number, inertial=rec.inertial,
                  t=rec.t[::step], wrench=rec.wrench[::step],
                  units=(cal.force_units, cal.torque_units))

    # ------------------------------------------------------------------
    # The oscillation itself
    # ------------------------------------------------------------------
    def _oscillate(self, case, eq_pose, inertial, pump_setting) -> RunRecord:
        """
        Ramp up, measure, ramp down about eq_pose. Returns the measured
        periods. Raises _Stopped / _EStopped / ArmError / DaqError.
        """
        arm, a = self.rig.arm, self.arm_cfg
        prefix = "Inertial run: " if inertial else ""
        plan = self.checker.plan(case, eq_pose)
        started = dt.datetime.now()

        rec = DaqRecorder(self.rig.daq, self.rig.calibration,
                          self.rig_cfg.daq.overload_fraction,
                          self.rig_cfg.daq.saturation_volts)
        rec.start()
        in_servo = False
        try:
            rec.wait_ready()
            rec.set_reference()
            if not _close(arm.get_pose(), eq_pose, a.start_tol_mm, a.start_tol_deg):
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
            rpy_ref = np.asarray(eq_pose[3:], dtype=float)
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
        info = {
            "series": self.folder.name,
            "spreadsheet": str(self.req.spreadsheet),
            "flume_speed_demand_cm_s": case.flume_speed_cm_s,
            "pump_setting_hz_x100": pump_setting,
            "simulated_hardware": self.rig.simulated,
            "equilibrium_pose_xyz_rpy": " ".join(f"{v:.3f}" for v in eq_pose),
            "tcp_offset_xyz_rpy": " ".join(f"{v:.3f}" for v in self.geo.tcp_offset),
            "triangle_corner_fraction": self.rig_cfg.motion.triangle_corner_fraction,
            "ramp_corner_fraction": self.rig_cfg.motion.ramp_corner_fraction,
            "servo_rate_hz": a.servo_rate_hz,
            "late_setpoints": late,
            "wait_s": self.req.wait_s,
            "dry_between_runs": self.req.dry_between_runs,
        }
        return RunRecord(case=case, inertial=inertial, started=started, rate_hz=fs,
                         t=t, volts=volts, wrench=self.rig.calibration.wrench(volts),
                         demand=plan.demand(t), actual=actual,
                         arm_t=meas_t - plan.t_startup, arm_actual=arm_actual,
                         cmd_t=np.array(cmd_t) - plan.t_startup,
                         cmd_values=np.array(cmd_v), info=info)
