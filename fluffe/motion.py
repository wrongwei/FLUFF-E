"""
motion.py -- from a Case to arm set-points.

Two pieces:

DofFrame   maps the six experiment DoFs (pitch, flap, row in deg; surge,
           heave, dive in mm) to and from an arm TCP pose, about a given
           equilibrium pose.

MotionPlan the time history of one run: amplitude ramps up linearly over the
           start-up periods, holds for the measured periods, ramps down over
           the cool-down periods.

Rotation convention. The three rotations are composed as

    R = R_flap . R_row . R_pitch          (applied to the resting orientation)

so pitch is always about the propulsor's own span axis, row tilts that axis
fore-aft and flap tilts it side to side. All rotations pivot about the TCP.

Time convention. tau = 0 is the start of the start-up ramp. The phase of
every DoF is referenced to the START OF THE MEASUREMENT (tau = t_startup),
so in the saved data the demand is exactly

    demand_i(t) = amp_i * shape(2*pi*freq_i*t + phase_i),   t = 0 at sample 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from .cases import Case, DOFS
from .config import AxesConfig, MotionConfig
from .kinematics import rpy_to_matrix, matrix_to_rpy, nearest_angles
from .waveforms import waveform, linear_ramp, cosine_fade


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n == 0:
        raise ValueError("axis vector has zero length")
    return v / n


class DofFrame:
    """DoF values <-> TCP pose, about one equilibrium pose."""

    def __init__(self, axes: AxesConfig, eq_pose):
        self.eq_pose = np.asarray(eq_pose, dtype=float)
        self.p_eq = self.eq_pose[:3]
        self.R_eq = rpy_to_matrix(self.eq_pose[3:])

        # Translations: columns are the surge / heave / dive directions.
        self.A = np.column_stack([_unit(axes.surge), _unit(axes.heave),
                                  _unit(axes.dive)])
        if abs(np.linalg.det(self.A)) < 1e-6:
            raise ValueError("surge/heave/dive axes must be linearly independent")
        self.A_inv = np.linalg.inv(self.A)

        # Rotations: build a right-handed frame Q = [row, flap, +/-pitch] in
        # which the composition is the Euler sequence z (pitch), x (row),
        # y (flap) about fixed axes. `_pitch_sign` absorbs a left-handed
        # choice of axis directions.
        a_r, a_f, a_p = _unit(axes.row), _unit(axes.flap), _unit(axes.pitch)
        Q = np.column_stack([a_r, a_f, a_p])
        if not np.allclose(Q.T @ Q, np.eye(3), atol=1e-6):
            raise ValueError("pitch/flap/row axes must be mutually perpendicular")
        self._pitch_sign = 1.0 if np.linalg.det(Q) > 0 else -1.0
        Q[:, 2] *= self._pitch_sign
        self.Q = Q

    # ------------------------------------------------------------------
    def rotation(self, values) -> np.ndarray:
        """DoF values (n, 6) -> TCP rotation matrices (n, 3, 3)."""
        v = np.atleast_2d(values)
        euler = np.column_stack([self._pitch_sign * v[:, 0], v[:, 2], v[:, 1]])
        R_local = Rotation.from_euler("zxy", euler, degrees=True).as_matrix()
        return self.Q @ R_local @ self.Q.T @ self.R_eq

    def position(self, values) -> np.ndarray:
        """DoF values (n, 6) -> TCP positions (n, 3)."""
        v = np.atleast_2d(values)
        return self.p_eq + v[:, 3:6] @ self.A.T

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
        """Poses (6,) or (n, 6) -> DoF values [pitch, flap, row, surge, heave, dive]."""
        p = np.atleast_2d(poses)
        R = rpy_to_matrix(p[:, 3:6])
        R_local = self.Q.T @ (R @ self.R_eq.T) @ self.Q
        e = Rotation.from_matrix(R_local).as_euler("zxy", degrees=True)
        rot = np.column_stack([self._pitch_sign * e[:, 0], e[:, 2], e[:, 1]])
        trans = (p[:, :3] - self.p_eq) @ self.A_inv.T
        out = np.column_stack([rot, trans])
        return out[0] if np.ndim(poses) == 1 else out


@dataclass
class MotionPlan:
    """Time history of one run of one case about one equilibrium pose."""
    case: Case
    frame: DofFrame
    mcfg: MotionConfig

    def __post_init__(self):
        c = self.case
        self.t_startup = c.t_startup
        self.t_measure = c.t_measure
        self.t_total = c.t_total
        # Per-DoF parameters as (index, amp, omega, phase_rad, wave, asym).
        self._active = [
            (j, m.amp, 2.0 * np.pi * m.freq, np.radians(m.phase), m.wave, m.asym)
            for j, (name, m) in enumerate((d, c.dofs[d]) for d in DOFS) if m.active
        ]

    # ------------------------------------------------------------------
    def demand(self, t) -> np.ndarray:
        """
        Full-amplitude waveform at measurement time t (s, scalar or array):
        shape (n, 6). This is the 'demand' column of the output files.
        """
        t = np.atleast_1d(np.asarray(t, dtype=float))
        out = np.zeros((t.size, len(DOFS)))
        corner = self.mcfg.triangle_corner_fraction
        for j, amp, omega, phase, wave, asym in self._active:
            out[:, j] = amp * waveform(wave, omega * t + phase, asym, corner)
        return out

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
        Commanded DoF values (n, 6) at run time tau. If a stop was requested
        at `stop_tau`, the amplitude additionally fades smoothly to zero over
        `stop_ramp_s`, so the motion never halts abruptly.
        """
        tau = np.atleast_1d(np.asarray(tau, dtype=float))
        env = self.envelope(tau)
        if stop_tau is not None:
            env = env * cosine_fade((tau - stop_tau) / stop_ramp_s)
        return env[:, None] * self.demand(tau - self.t_startup)

    def pose(self, tau, rpy_reference=None, **stop) -> np.ndarray:
        """Commanded TCP pose at scalar run time tau."""
        return self.frame.to_pose(self.dof_values(tau, **stop)[0], rpy_reference)

    def one_period(self, n=200):
        """(t, demand) over one reference period, for plotting."""
        t = np.linspace(0.0, self.case.period, n)
        return t, self.demand(t)
