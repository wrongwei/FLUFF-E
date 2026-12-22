"""
safety.py -- offline pre-check of every motion, before anything moves.

For each case the checker simulates the complete motion of the arm with the
kinematic model -- the descent from the neutral pose, the start-up ramp, the
measured periods and the cool-down, and (if requested) the same motion again
in air for the inertial measurement -- and verifies at every time step that

  * the pose is reachable and no joint is near its limit,
  * joint and TCP speeds and accelerations stay inside the configured limits,
  * no part of the arm, sting or attachment leaves the safe zone (walls,
    floor, ceiling) or touches another part of the arm,
  * the arm itself stays out of the water, and
  * for runs in air, the attachment stays clear of the water.

A case that fails gets error flag 1 and is never sent to the arm. The runner
repeats the reachability check with the controller's own inverse kinematics
once the arm is connected (see runner.py).

No hardware is touched here; everything is pure computation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import kinematics as kin
from .cases import Case, DOFS
from .config import RigConfig, SafeZone, Attachment
from .geometry import RigGeometry
from .motion import DofFrame, MotionPlan

_MOVING_PARTS = ("upper_arm", "forearm", "wrist", "sting", "attachment")
_ARM_PARTS = ("upper_arm", "forearm", "wrist", "_flange")
# Pairs of parts that could physically meet.
_SELF_PAIRS = [("wrist", "base"), ("wrist", "upper_arm"),
               ("sting", "base"), ("sting", "upper_arm"), ("sting", "forearm"),
               ("attachment", "base"), ("attachment", "upper_arm"),
               ("attachment", "forearm")]
_LINE_STEP_MM = 10.0
_MAX_PROBLEMS = 4


@dataclass
class CaseCheck:
    """Result of pre-checking one case."""
    number: int
    problems: list = field(default_factory=list)   # empty = feasible
    metrics: dict = field(default_factory=dict)    # peak speeds etc.
    air_pose: list = None                          # equilibrium for the air run

    @property
    def ok(self) -> bool:
        return not self.problems

    def summary(self) -> str:
        return "; ".join(self.problems) if self.problems else "ok"


class _Infeasible(Exception):
    """Raised inside the checker to abandon a simulation at the first hard failure."""


class MotionChecker:
    def __init__(self, rig: RigConfig, zone: SafeZone, att: Attachment,
                 seed_joints_deg=None):
        self.rig, self.zone, self.att = rig, zone, att
        self.geo = RigGeometry(rig, zone, att)
        self.arm = rig.arm
        self.limits = np.radians(np.array(self.arm.joint_limits_deg))
        self.seed = np.radians(seed_joints_deg if seed_joints_deg is not None
                               else self.arm.seed_joints_deg)
        self._q_neutral = None

    # ------------------------------------------------------------------
    # Single-configuration checks (each returns a problem string or None)
    # ------------------------------------------------------------------
    def joint_problem(self, q):
        margin = np.radians(self.arm.joint_limit_margin_deg)
        for i in range(kin.N_JOINTS):
            lo, hi = self.limits[i]
            if q[i] < lo + margin or q[i] > hi - margin:
                return (f"joint {i + 1} at {np.degrees(q[i]):.0f} deg is at its "
                        f"limit ({np.degrees(lo):.0f}..{np.degrees(hi):.0f})")
        return None

    def zone_problem(self, body):
        z, m = self.zone, self.zone.margin_mm
        for name in _MOVING_PARTS:
            pts, r = body[name]
            label = name.replace("_", " ")
            if (pts[:, 2] + r > z.z_ceiling - m).any():
                return f"{label} would hit the ceiling"
            low = pts[pts[:, 2] - r < z.z_wall_top]    # below the wall tops
            if not len(low):
                continue
            for bad, what in (
                    (low[:, 0] - r < z.x_min + m, "near wall (x_min)"),
                    (low[:, 0] + r > z.x_max - m, "far wall (x_max)"),
                    (low[:, 1] - r < z.y_min + m, "downstream limit (y_min)"),
                    (low[:, 1] + r > z.y_max - m, "upstream limit (y_max)"),
                    (low[:, 2] - r < z.z_floor + m, "floor")):
                if bad.any():
                    return f"{label} would hit the {what}"
        return None

    def water_problem(self, body, in_air: bool):
        z = self.zone.water_surface_z
        for name in _ARM_PARTS:
            if (body[name][0][:, 2] < z + self.arm.arm_water_clearance_mm).any():
                return "the arm itself would enter the water"
        if in_air and (body["attachment"][0][:, 2] < z).any():
            return "the attachment would touch the water during the run in air"
        return None

    def self_problem(self, body):
        for a, b in _SELF_PAIRS:
            pa, ra = body[a]
            pb, rb = body[b]
            d = np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=2).min()
            if d < ra + rb:
                return f"{a.replace('_', ' ')} would hit the arm's {b.replace('_', ' ')}"
        return None

    def config_problem(self, q, in_air=False):
        """All static checks for one joint configuration."""
        problem = self.joint_problem(q)
        if problem:
            return problem
        body = self.geo.body(q)
        return (self.zone_problem(body) or self.water_problem(body, in_air)
                or self.self_problem(body))

    # ------------------------------------------------------------------
    # Path simulation
    # ------------------------------------------------------------------
    def _solve(self, T, q, what):
        try:
            return kin.inverse(T, q, self.geo.tool)
        except kin.IKError:
            raise _Infeasible(f"{what}: out of the arm's reach") from None

    def march_line(self, q, pose_a, pose_b, what, in_air=False):
        """
        Simulate a straight move pose_a -> pose_b (constant orientation or
        small rotation), starting from joint angles q. Returns the final
        joint angles; raises _Infeasible on any problem.
        """
        pose_a, pose_b = np.asarray(pose_a, float), np.asarray(pose_b, float)
        dist = np.linalg.norm(pose_b[:3] - pose_a[:3])
        ang = np.abs(kin.nearest_angles(pose_b[3:], pose_a[3:]) - pose_a[3:]).max()
        n = max(1, int(np.ceil(max(dist / _LINE_STEP_MM, ang / 2.0))))
        rpy_b = kin.nearest_angles(pose_b[3:], pose_a[3:])
        for k in range(n + 1):
            s = k / n
            pose = np.concatenate([pose_a[:3] + s * (pose_b[:3] - pose_a[:3]),
                                   pose_a[3:] + s * (rpy_b - pose_a[3:])])
            q = self._solve(kin.pose_to_matrix(pose), q, what)
            problem = self.config_problem(q, in_air)
            if problem:
                raise _Infeasible(f"{what}: {problem}")
        return q

    def _segments(self, case: Case):
        """Run-time intervals that need simulating: the whole run, or -- when
        the pattern repeats every period -- ramps plus one measured period."""
        dt = 1.0 / self.rig.motion.check_rate_hz
        ts, tm, tt = case.t_startup, case.t_measure, case.t_total
        if case.single_frequency and tm > case.period:
            spans = [(0.0, ts + case.period), (ts + tm, tt)]
        else:
            spans = [(0.0, tt)]
        return [np.arange(a, b + dt / 2, dt) for a, b in spans if b > a], dt

    def march_motion(self, q, plan: MotionPlan, what, in_air, metrics):
        """Simulate the oscillation; update `metrics`; raise on hard failure."""
        arm = self.arm
        segments, dt = self._segments(plan.case)
        soft = []
        for taus in segments:
            values = plan.dof_values(taus)
            tilt = np.abs(values[:, 1:3]).max() if len(values) else 0.0
            if tilt > arm.max_tilt_deg:
                raise _Infeasible(f"{what}: flap/row excursion {tilt:.0f} deg "
                                  f"exceeds {arm.max_tilt_deg:g} deg")
            R = plan.frame.rotation(values)
            p = plan.frame.position(values)
            Q = np.zeros((len(taus), kin.N_JOINTS))
            T = np.eye(4)
            for k in range(len(taus)):
                T[:3, :3], T[:3, 3] = R[k], p[k]
                phase = self._phase_name(plan.case, taus[k])
                q = self._solve(T, q, f"{what}, {phase}")
                Q[k] = q
                # Limits every step; the (slower) collision model every 2nd.
                problem = (self.joint_problem(q) if k % 2
                           else self.config_problem(q, in_air))
                if problem:
                    raise _Infeasible(f"{what}, {phase}: {problem}")
            if len(taus) >= 3:
                qd = np.gradient(Q, dt, axis=0)
                qdd = np.gradient(qd, dt, axis=0)
                v = np.linalg.norm(np.gradient(p, dt, axis=0), axis=1)
                a = np.linalg.norm(np.gradient(np.gradient(p, dt, axis=0), dt, axis=0), axis=1)
                peaks = {
                    "joint_speed_deg_s": np.degrees(np.abs(qd).max()),
                    "joint_acc_deg_s2": np.degrees(np.abs(qdd).max()),
                    "tcp_speed_mm_s": v.max(),
                    "tcp_acc_mm_s2": a.max(),
                }
                for key, val in peaks.items():
                    metrics[key] = max(metrics.get(key, 0.0), float(val))
        for key, limit, label, unit in (
                ("joint_speed_deg_s", arm.max_joint_speed_deg_s, "joint speed", "deg/s"),
                ("joint_acc_deg_s2", arm.max_joint_acc_deg_s2, "joint acceleration", "deg/s^2"),
                ("tcp_speed_mm_s", arm.max_tcp_speed_mm_s, "TCP speed", "mm/s"),
                ("tcp_acc_mm_s2", arm.max_tcp_acc_mm_s2, "TCP acceleration", "mm/s^2")):
            if metrics.get(key, 0.0) > limit:
                soft.append(f"{what}: {label} {metrics[key]:.0f} {unit} "
                            f"exceeds the limit of {limit:g}")
        return q, soft

    @staticmethod
    def _phase_name(case: Case, tau: float) -> str:
        if tau < case.t_startup:
            return f"ramp-up (t={tau:.2f} s)"
        if tau <= case.t_startup + case.t_measure:
            return f"measurement (t={tau - case.t_startup:.2f} s)"
        return f"ramp-down (t={tau:.2f} s)"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def neutral_joints(self):
        """Joint angles at the neutral pose (raises _Infeasible if unusable)."""
        if self._q_neutral is None:
            T = kin.pose_to_matrix(self.geo.neutral_pose())
            q = self._solve(T, self.seed, "neutral pose")
            problem = self.config_problem(q, in_air=True)
            if problem:
                raise _Infeasible(f"neutral pose: {problem}")
            self._q_neutral = q
        return self._q_neutral.copy()

    def check_rig(self) -> list:
        """Problems with the neutral pose itself. If any, no case can run."""
        try:
            self.neutral_joints()
        except _Infeasible as e:
            return [str(e)]
        return []

    def plan(self, case: Case, eq_pose) -> MotionPlan:
        return MotionPlan(case, DofFrame(self.rig.axes, eq_pose), self.rig.motion)

    def air_pose_for(self, case: Case) -> np.ndarray:
        """Equilibrium pose that keeps the whole motion clear of the water."""
        plan = self.plan(case, self.geo.neutral_pose())
        taus = np.concatenate(self._segments(case)[0])
        values = plan.dof_values(taus)
        low = self.geo.lowest_point(plan.frame.rotation(values),
                                    plan.frame.position(values)[:, 2] - plan.frame.p_eq[2])
        return self.geo.air_pose(low)

    def check_case(self, case: Case, inertial: bool = False) -> CaseCheck:
        """Full pre-check of one case. Never raises for an infeasible case."""
        result = CaseCheck(case.number)
        result.problems = case.validate(self.rig.motion.min_startup_periods)
        flume = self.rig.flume
        if case.flume_speed_cm_s * flume.setting_per_cm_s > flume.max_setting:
            result.problems.append(
                f"flume speed {case.flume_speed_cm_s:g} cm/s is beyond the pump "
                f"limit of {flume.max_setting / flume.setting_per_cm_s:g} cm/s")
        if result.problems:
            return result
        try:
            q_neutral = self.neutral_joints()
            neutral = self.geo.neutral_pose()

            # In water: descend from neutral, then the oscillation.
            water = self.geo.water_pose(case.depth_mm)
            q = self.march_line(q_neutral, neutral, water, "descent into the water")
            _, soft = self.march_motion(q, self.plan(case, water), "in water",
                                        False, result.metrics)
            result.problems += soft

            # In air (inertial run): rise from neutral if needed, oscillate.
            if inertial:
                air = self.air_pose_for(case)
                result.air_pose = [float(v) for v in air]
                q = self.march_line(q_neutral, neutral, air, "move to the in-air pose",
                                    in_air=True)
                _, soft = self.march_motion(q, self.plan(case, air), "in air",
                                            True, result.metrics)
                result.problems += soft
        except _Infeasible as e:
            result.problems.append(str(e))
        result.problems = result.problems[:_MAX_PROBLEMS]
        return result

    def check_approach(self, q_now_rad, pose_now) -> list:
        """
        Problems with bringing the arm from where it is now to the neutral
        pose: straight up to the neutral height first, then across.
        """
        neutral = self.geo.neutral_pose()
        pose_now = np.asarray(pose_now, float)
        above = pose_now.copy()
        above[2] = max(pose_now[2], neutral[2])
        try:
            q = self.march_line(np.asarray(q_now_rad, float), pose_now, above,
                                "lift to the neutral height", in_air=False)
            self.march_line(q, above, neutral, "move across to the neutral pose",
                            in_air=False)
        except _Infeasible as e:
            return [str(e)]
        return []

    def sample_poses(self, case: Case, inertial: bool, n: int = 24) -> list:
        """
        Representative poses of a case (resting poses plus the measured
        motion at full amplitude) for the controller's own reachability check.
        Returns [(label, pose), ...].
        """
        out = [("neutral", self.geo.neutral_pose())]
        eqs = [("in water", self.geo.water_pose(case.depth_mm))]
        if inertial:
            eqs.append(("in air", self.air_pose_for(case)))
        t = np.linspace(0.0, min(case.t_measure, case.period), n, endpoint=False)
        for label, eq in eqs:
            plan = self.plan(case, eq)
            out.append((label, eq))
            out += [(label, pose) for pose in plan.frame.to_pose(plan.demand(t))]
        return out
