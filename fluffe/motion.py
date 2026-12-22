"""
motion.py -- from a Case to arm set-points.

Two pieces:

DofFrame   maps the six experiment DoFs (roll, pitch, yaw in deg; surge,
           sway, plunge in mm) to and from an arm TCP pose, about a given
           equilibrium pose.

MotionPlan the time history of one run: amplitude ramps up linearly over the
           start-up periods, holds for the measured periods, ramps down over
           the cool-down periods.

Zero position and static offsets. DoF values are measured from the zero
position: propulsor midway between the walls, abeam of the arm base, its top
at the water surface, unrotated. Each DoF of a case has a static (mean)
offset plus an oscillation about it:

    demand_i(t) = mean_i + amp_i * shape(2*pi*freq_i*t + phase_i)

The arm travels to the case's resting pose -- the mean TRANSLATIONS, no
rotation -- before the run. Mean ROTATIONS are ramped in and out with the
oscillation amplitude, so the propulsor is only ever re-oriented gradually
and every resting pose is upright.

Frames. The DoFs are defined in the lab frame (x downstream, y to the left
facing downstream, z up): surge, sway, plunge are displacements along x, y, z
and roll, pitch, yaw are right-handed rotations about x, y, z. Poses sent to
the arm are in the arm base frame; rig.json -> frame relates the two.

Rotation convention. Simultaneous rotations are composed, by default, as

    R = Rx(roll) . Ry(pitch) . Rz(yaw)    (applied to the resting orientation)

so roll is about the fixed streamwise axis, pitch tilts fore-aft, and yaw is
always about the propulsor's own span axis. rig.json -> frame.yaw_axis = "lab"
selects the reverse order (yaw about the fixed vertical).

Rotation axes. Each rotation is about an axis parallel to lab x, y or z that
passes through a chosen point of the propulsor (attachment.json). The axes
form a gimbal: with the default order the roll axis is fixed in the lab, the
pitch axis is carried by the roll, and the yaw axis by both. Surge, sway and
plunge translate the whole gimbal. If no axes are given, all three pass
through the TCP.

Time convention. tau = 0 is the start of the start-up ramp. The phase of
every DoF is referenced to the START OF THE MEASUREMENT (tau = t_startup),
so in the saved data the demand is exactly the expression above with t = 0
at sample 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .cases import Case, DOFS
from .config import FrameConfig, MotionConfig
from .kinematics import lab_to_base, rpy_to_matrix, matrix_to_rpy, nearest_angles
from .waveforms import waveform, linear_ramp, cosine_fade

# scipy extrinsic Euler sequences (rotations about the fixed lab axes, applied
# left to right) and the DoF columns that feed them.
#   "body": z (yaw), y (pitch), x (roll)  ->  R = Rx . Ry . Rz
#   "lab":  x (roll), y (pitch), z (yaw)  ->  R = Rz . Ry . Rx
_SEQUENCES = {"body": ("zyx", [2, 1, 0]), "lab": ("xyz", [0, 1, 2])}


class DofFrame:
    """
    DoF values <-> TCP pose. `eq_pose` is the pose at which every DoF is 0.
    `axes` = (roll, pitch, yaw): a point on each rotation axis, in lab axes
    relative to the TCP at eq_pose (default: all three through the TCP).
    """

    def __init__(self, frame: FrameConfig, eq_pose, axes=None):
        self.axes = None if axes is None else tuple(
            np.asarray(a, dtype=float) for a in axes)
        self.eq_pose = np.asarray(eq_pose, dtype=float)     # arm base frame
        self.p_eq = self.eq_pose[:3]
        self.R_eq = rpy_to_matrix(self.eq_pose[3:])
        self.L = lab_to_base(frame.downstream_in_base)      # p_base = L @ p_lab
        if frame.yaw_axis not in _SEQUENCES:
            raise ValueError(f"frame.yaw_axis must be 'body' or 'lab', "
                             f"not '{frame.yaw_axis}'")
        self._seq, self._cols = _SEQUENCES[frame.yaw_axis]

    # ------------------------------------------------------------------
    def rotation(self, values) -> np.ndarray:
        """DoF values (n, 6) -> TCP rotation matrices (n, 3, 3), base frame."""
        v = np.atleast_2d(values)
        R_lab = Rotation.from_euler(self._seq, v[:, self._cols], degrees=True).as_matrix()
        return self.L @ R_lab @ self.L.T @ self.R_eq

    def _swing(self, v) -> np.ndarray:
        """
        Displacement of the TCP (n, 3, lab axes) caused by rotating about
        axes that do not pass through it. With T_a(X) = A_a + R_a (X - A_a)
        for each axis, the TCP (X = 0) goes to T_roll(T_pitch(T_yaw(0))) in
        the default order, and the reverse composition in the "lab" order.
        """
        if self.axes is None:
            return np.zeros((len(v), 3))
        rot = {name: Rotation.from_euler(name, v[:, i:i + 1], degrees=True)
               for i, name in enumerate("xyz")}
        a_roll, a_pitch, a_yaw = self.axes
        if self._seq == "zyx":      # R = Rx . Ry . Rz : roll outermost
            outer, mid, inner = ("x", a_roll), ("y", a_pitch), ("z", a_yaw)
        else:                       # R = Rz . Ry . Rx : yaw outermost
            outer, mid, inner = ("z", a_yaw), ("y", a_pitch), ("x", a_roll)
        (n_o, A_o), (n_m, A_m), (n_i, A_i) = outer, mid, inner
        inside = (A_i - A_m) - rot[n_i].apply(A_i)
        return A_o + rot[n_o].apply((A_m - A_o) + rot[n_m].apply(inside))

    def position(self, values) -> np.ndarray:
        """DoF values (n, 6) -> TCP positions (n, 3), base frame."""
        v = np.atleast_2d(values)
        return self.p_eq + (v[:, 3:6] + self._swing(v)) @ self.L.T

    def to_pose(self, values, rpy_reference=None) -> np.ndarray:
        """
        DoF values (6,) or (n, 6) -> poses [x, y, z, roll, pitch, yaw].

        Roll/pitch/yaw are returned continuous: the first row is the
        representation nearest `rpy_reference` (default: the equilibrium
        angles) and each later row is nearest the one before it.
        """
        v = np.atleast_2d(values)
        rpy = matrix_to_rpy(self.rotation(v))
        ref = self.eq_pose[3:] if rpy_reference is None else rpy_reference
        rpy[0] = nearest_angles(rpy[0], ref)
        if len(rpy) > 1:
            rpy = np.degrees(np.unwrap(np.radians(rpy), axis=0))
        poses = np.column_stack([self.position(v), rpy])
        return poses[0] if np.ndim(values) == 1 else poses

    def from_pose(self, poses) -> np.ndarray:
        """Poses (6,) or (n, 6) -> DoF values [roll, pitch, yaw, surge, sway, plunge]."""
        p = np.atleast_2d(poses)
        R = rpy_to_matrix(p[:, 3:6])
        R_lab = self.L.T @ (R @ self.R_eq.T) @ self.L
        e = Rotation.from_matrix(R_lab).as_euler(self._seq, degrees=True)
        rot = np.empty_like(e)
        rot[:, self._cols] = e
        trans = (p[:, :3] - self.p_eq) @ self.L - self._swing(rot)
        out = np.column_stack([rot, trans])
        return out[0] if np.ndim(poses) == 1 else out


@dataclass
class MotionPlan:
    """Time history of one run of one case. `frame` maps DoF values to poses."""
    case: Case
    frame: DofFrame
    mcfg: MotionConfig

    def __post_init__(self):
        c = self.case
        self.t_startup = c.t_startup
        self.t_measure = c.t_measure
        self.t_total = c.t_total
        self.means = np.array(c.means, dtype=float)
        # Resting values: mean translations, no rotation.
        self.rest_values = np.concatenate([np.zeros(3), self.means[3:]])
        # Per-DoF parameters as (index, amp, omega, phase_rad, wave, asym).
        self._active = [
            (j, m.amp, 2.0 * np.pi * m.freq, np.radians(m.phase), m.wave, m.asym)
            for j, (name, m) in enumerate((d, c.dofs[d]) for d in DOFS) if m.active
        ]

    # ------------------------------------------------------------------
    def oscillation(self, t) -> np.ndarray:
        """Full-amplitude oscillation about the means at measurement time t: (n, 6)."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        out = np.zeros((t.size, len(DOFS)))
        corner = self.mcfg.triangle_corner_fraction
        for j, amp, omega, phase, wave, asym in self._active:
            out[:, j] = amp * waveform(wave, omega * t + phase, asym, corner)
        return out

    def demand(self, t) -> np.ndarray:
        """
        Demanded DoF values (static offset + oscillation) at measurement time
        t (s, scalar or array): shape (n, 6). The 'dem' columns of the files.
        """
        return self.means + self.oscillation(t)

    def rest_pose(self) -> np.ndarray:
        """Where the arm waits before and after the run."""
        return self.frame.to_pose(self.rest_values)

    def envelope(self, tau) -> np.ndarray:
        """Amplitude factor 0..1 at run time tau."""
        tau = np.atleast_1d(np.asarray(tau, dtype=float))
        if self.t_startup <= 0:
            return np.where((tau >= 0) & (tau <= self.t_total), 1.0, 0.0)
        c = self.mcfg.ramp_corner_fraction
        up = linear_ramp(tau / self.t_startup, c)
        down = linear_ramp((self.t_total - tau) / self.t_startup, c)
        return np.minimum(up, down)

    def dof_values(self, tau, stop_tau=None, stop_ramp_s=1.0) -> np.ndarray:
        """
        Commanded DoF values (n, 6) at run time tau: the resting values plus
        the envelope times (mean rotations + oscillation). If a stop was
        requested at `stop_tau`, the envelope additionally fades smoothly to
        zero over `stop_ramp_s`, so the motion never halts abruptly and
        always ends at the resting pose.
        """
        tau = np.atleast_1d(np.asarray(tau, dtype=float))
        env = self.envelope(tau)
        if stop_tau is not None:
            env = env * cosine_fade((tau - stop_tau) / stop_ramp_s)
        moving = self.oscillation(tau - self.t_startup)
        moving[:, :3] += self.means[:3]
        return self.rest_values + env[:, None] * moving

    def pose(self, tau, rpy_reference=None, **stop) -> np.ndarray:
        """Commanded TCP pose at scalar run time tau."""
        return self.frame.to_pose(self.dof_values(tau, **stop)[0], rpy_reference)

    def one_period(self, n=200):
        """(t, demand) over one reference period, for plotting."""
        t = np.linspace(0.0, self.case.period, n)
        return t, self.demand(t)
