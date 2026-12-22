"""
kinematics.py -- kinematic model of the UFactory xArm 6.

Used only for the offline pre-check (the controller does its own inverse
kinematics when moving); the runner verifies this model against the real
controller before trusting it.

Conventions (same as the xArm controller):
  * lengths in mm, joint angles in radians inside this module
  * pose = [x, y, z, roll, pitch, yaw] with fixed-axis angles in degrees:
        R = Rz(yaw) @ Ry(pitch) @ Rx(roll)
  * transforms are 4x4 homogeneous matrices, base frame -> local frame

Geometry is the manufacturer's nominal chain (same numbers as the xArm 6
URDF). At all-zero joint angles the flange is at [207, 0, 112, 180, 0, 0].
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

N_JOINTS = 6

# Each joint: origin of its frame in the parent link (mm) and the roll
# (rotation about x) between the frames. The joint turns about its local z.
_JOINT_ORIGINS = np.array([
    [0.0, 0.0, 267.0],
    [0.0, 0.0, 0.0],
    [53.5, -284.5, 0.0],
    [77.5, 342.5, 0.0],
    [0.0, 0.0, 0.0],
    [76.0, 97.0, 0.0],
])
_JOINT_ROLLS = np.array([0.0, -np.pi / 2, 0.0, -np.pi / 2, np.pi / 2, -np.pi / 2])

# Extra points along the physical links, in the parent link's frame, so the
# collision model follows the real (L-shaped) links instead of cutting the
# corner. Index = joint whose frame the point is expressed in (1-based).
_KNEES = {
    2: np.array([0.0, -284.5, 0.0]),   # upper arm: up, then across to the elbow
    3: np.array([77.5, 0.0, 0.0]),     # forearm: across, then along to the wrist
    5: np.array([76.0, 0.0, 0.0]),     # wrist: across, then down to the flange
}


def _rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


# Constant part of each joint transform (translation + roll), precomputed.
_FIXED = []
for _o, _r in zip(_JOINT_ORIGINS, _JOINT_ROLLS):
    _T = np.eye(4)
    _T[:3, :3] = _rot_x(_r)
    _T[:3, 3] = _o
    _FIXED.append(_T)


# ----------------------------------------------------------------------
# Pose <-> matrix
# ----------------------------------------------------------------------
def rpy_to_matrix(rpy_deg) -> np.ndarray:
    """[roll, pitch, yaw] in degrees -> 3x3 rotation (xArm convention)."""
    return Rotation.from_euler("xyz", rpy_deg, degrees=True).as_matrix()


def matrix_to_rpy(R) -> np.ndarray:
    """3x3 rotation -> [roll, pitch, yaw] in degrees, each in (-180, 180]."""
    return Rotation.from_matrix(R).as_euler("xyz", degrees=True)


def pose_to_matrix(pose) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rpy_to_matrix(pose[3:6])
    T[:3, 3] = pose[0:3]
    return T


def matrix_to_pose(T) -> np.ndarray:
    return np.concatenate([T[:3, 3], matrix_to_rpy(T[:3, :3])])


def nearest_angles(angles_deg, reference_deg) -> np.ndarray:
    """
    Shift each angle by a multiple of 360 deg to lie within 180 deg of the
    reference. Keeps streamed roll/pitch/yaw continuous: with the tool
    pointing down, roll sits at the +/-180 deg wrap and would otherwise flip
    sign from one set-point to the next.
    """
    a = np.asarray(angles_deg, dtype=float)
    ref = np.asarray(reference_deg, dtype=float)
    return a - 360.0 * np.round((a - ref) / 360.0)


def lab_to_base(downstream_in_base) -> np.ndarray:
    """
    Rotation L whose columns are the lab axes (x downstream, y = z cross x,
    z up) written in arm-base coordinates:  p_base = L @ p_lab.

    The arm stands upright, so lab z is base z and `downstream_in_base`
    must be horizontal.
    """
    x = np.asarray(downstream_in_base, dtype=float)
    if x.shape != (3,) or abs(x[2]) > 1e-9 or np.linalg.norm(x) == 0:
        raise ValueError("downstream_in_base must be a horizontal 3-vector "
                         "in the arm base frame, e.g. [0, -1, 0]")
    x = x / np.linalg.norm(x)
    z = np.array([0.0, 0.0, 1.0])
    return np.column_stack([x, np.cross(z, x), z])


def tool_matrix(tcp_offset) -> np.ndarray:
    """Flange -> TCP transform from an xArm TCP offset [x,y,z,roll,pitch,yaw]."""
    return pose_to_matrix(tcp_offset)


# ----------------------------------------------------------------------
# Forward kinematics
# ----------------------------------------------------------------------
def joint_frames(q) -> list:
    """Base -> joint-frame transforms for joints 1..6 (list of six 4x4)."""
    frames = []
    T = np.eye(4)
    for i in range(N_JOINTS):
        c, s = np.cos(q[i]), np.sin(q[i])
        Rz = np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])
        T = T @ _FIXED[i] @ Rz
        frames.append(T)
    return frames


def forward(q, tool=None) -> np.ndarray:
    """Joint angles (rad) -> base -> TCP transform (flange if tool is None)."""
    T = joint_frames(q)[-1]
    return T if tool is None else T @ tool


def link_points(frames) -> list:
    """
    Polyline through the arm, as a list of segments [(p_start, p_end), ...]
    grouped by link: [base column, upper arm, forearm, wrist]. Each group is
    an array of shape (n_points, 3) tracing that link.
    """
    def pt(i, local):               # point `local` in joint frame i (1-based)
        return frames[i - 1][:3, :3] @ local + frames[i - 1][:3, 3]

    p1 = frames[0][:3, 3]           # shoulder
    p3 = frames[2][:3, 3]           # elbow
    p4 = frames[3][:3, 3]           # wrist centre
    p6 = frames[5][:3, 3]           # flange
    return [
        np.array([[0.0, 0.0, 0.0], p1]),
        np.array([p1, pt(2, _KNEES[2]), p3]),
        np.array([p3, pt(3, _KNEES[3]), p4]),
        np.array([p4, pt(5, _KNEES[5]), p6]),
    ]


def jacobian(q, tool=None) -> np.ndarray:
    """
    6x6 geometric Jacobian of the TCP in the base frame:
    rows 0-2 linear velocity (mm/rad), rows 3-5 angular velocity (rad/rad).
    """
    frames = joint_frames(q)
    T_tcp = frames[-1] if tool is None else frames[-1] @ tool
    p = T_tcp[:3, 3]
    J = np.zeros((6, N_JOINTS))
    for i, T in enumerate(frames):
        z = T[:3, 2]
        J[:3, i] = np.cross(z, p - T[:3, 3])
        J[3:, i] = z
    return J


# ----------------------------------------------------------------------
# Inverse kinematics
# ----------------------------------------------------------------------
class IKError(RuntimeError):
    """The target pose could not be reached from the given starting angles."""


def inverse(T_target, q_seed, tool=None, tol_mm=1e-3, tol_rad=1e-6,
            max_iter=60, max_step_rad=0.35) -> np.ndarray:
    """
    Numerical inverse kinematics (damped least squares).

    Starts from q_seed and converges to the nearest solution, so marching
    along a path with each solution seeding the next gives a continuous joint
    trajectory on one arm configuration -- the same thing the controller does.
    Raises IKError if the target is out of reach.
    """
    q = np.array(q_seed, dtype=float)
    R_t, p_t = T_target[:3, :3], T_target[:3, 3]
    scale = 200.0     # mm per rad: puts rotation errors on a par with position
    damping = 1e-3
    for _ in range(max_iter):
        T = forward(q, tool)
        e_pos = p_t - T[:3, 3]
        e_rot = Rotation.from_matrix(R_t @ T[:3, :3].T).as_rotvec()
        if np.linalg.norm(e_pos) < tol_mm and np.linalg.norm(e_rot) < tol_rad:
            return q
        J = jacobian(q, tool)
        J[3:, :] *= scale
        e = np.concatenate([e_pos, e_rot * scale])
        # Damped least squares: well behaved even at a singularity.
        dq = J.T @ np.linalg.solve(J @ J.T + (damping * scale) ** 2 * np.eye(6), e)
        step = np.max(np.abs(dq))
        if step > max_step_rad:
            dq *= max_step_rad / step
        q += dq
    raise IKError("inverse kinematics did not converge (pose out of reach)")


def min_singular_value(q, tool=None) -> float:
    """Smallest singular value of the (scaled) Jacobian: ~0 at a singularity."""
    J = jacobian(q, tool)
    J[:3, :] /= 200.0
    return float(np.linalg.svd(J, compute_uv=False)[-1])
