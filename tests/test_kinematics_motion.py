"""Arm model, DoF <-> pose mapping and the motion plan."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from fluffe import kinematics as kin
from fluffe.cases import Case, DofMotion, DOFS
from fluffe.config import AxesConfig, MotionConfig
from fluffe.motion import DofFrame, MotionPlan

TOOL = kin.tool_matrix([0, 0, 200, 0, 0, 142.2])
EQ = np.array([525.0, 110.0, -160.0, 180.0, 0.0, 147.67])
SEED = np.radians([12, 12, -83, 0, 71, 82])


def values(**kw):
    return np.array([kw.get(d, 0.0) for d in DOFS])


# ---------------------------------------------------------------- arm model
def test_zero_pose_matches_the_xarm6_datasheet():
    pose = kin.matrix_to_pose(kin.forward(np.zeros(6)))
    assert np.allclose(pose[:3], [207, 0, 112], atol=1e-6)
    assert np.allclose(np.abs(pose[3:]), [180, 0, 0], atol=1e-6)


def test_jacobian_matches_finite_differences():
    q = np.radians([12, 20, -80, 5, 60, 45])
    J = kin.jacobian(q, TOOL)
    eps = 1e-6
    for i in range(6):
        dq = np.zeros(6)
        dq[i] = eps
        Tp, Tm = kin.forward(q + dq, TOOL), kin.forward(q - dq, TOOL)
        lin = (Tp[:3, 3] - Tm[:3, 3]) / (2 * eps)
        ang = Rotation.from_matrix(Tp[:3, :3] @ Tm[:3, :3].T).as_rotvec() / (2 * eps)
        assert np.allclose(J[:3, i], lin, atol=1e-4)
        assert np.allclose(J[3:, i], ang, atol=1e-6)


def test_inverse_kinematics_round_trip():
    q = kin.inverse(kin.pose_to_matrix(EQ), SEED, TOOL)
    assert np.allclose(kin.matrix_to_pose(kin.forward(q, TOOL))[:3], EQ[:3], atol=1e-2)
    assert np.allclose(kin.forward(q, TOOL)[:3, :3], kin.rpy_to_matrix(EQ[3:]), atol=1e-5)


def test_inverse_kinematics_rejects_unreachable_pose():
    with pytest.raises(kin.IKError):
        kin.inverse(kin.pose_to_matrix([2000, 0, 0, 180, 0, 0]), SEED, TOOL)


def test_rpy_convention_is_fixed_axis_xyz():
    R = kin.rpy_to_matrix([10, 20, 30])
    expected = (Rotation.from_euler("z", 30, degrees=True)
                * Rotation.from_euler("y", 20, degrees=True)
                * Rotation.from_euler("x", 10, degrees=True)).as_matrix()
    assert np.allclose(R, expected)
    assert np.allclose(kin.matrix_to_rpy(R), [10, 20, 30])


def test_nearest_angles_keeps_roll_continuous():
    assert np.allclose(kin.nearest_angles([-179, 0, 10], [180, 0, 0]), [181, 0, 10])
    assert np.allclose(kin.nearest_angles([179, 0, 370], [180, 0, 0]), [179, 0, 10])


def test_link_points_trace_the_arm():
    frames = kin.joint_frames(np.zeros(6))
    base, upper, fore, wrist = kin.link_points(frames)
    assert np.allclose(base[-1], [0, 0, 267])
    assert np.allclose(upper[-1], [53.5, 0, 551.5])        # elbow
    assert np.allclose(fore[-1], [131, 0, 209])            # wrist centre
    assert np.allclose(wrist[-1], [207, 0, 112])           # flange


# ---------------------------------------------------------------- DoF frame
def test_translations_follow_the_configured_axes():
    f = DofFrame(AxesConfig(), EQ)
    assert np.allclose(f.to_pose(values(surge=10))[:3] - EQ[:3], [0, 10, 0])   # upstream
    assert np.allclose(f.to_pose(values(heave=10))[:3] - EQ[:3], [10, 0, 0])   # far wall
    assert np.allclose(f.to_pose(values(dive=10))[:3] - EQ[:3], [0, 0, -10])   # deeper
    assert np.allclose(f.to_pose(values())[3:], EQ[3:])


def test_pitch_is_yaw_about_the_span():
    f = DofFrame(AxesConfig(), EQ)
    pose = f.to_pose(values(pitch=10))
    assert np.allclose(pose[:3], EQ[:3])
    # Default pitch axis is -Z: positive pitch = decreasing yaw (lab convention).
    assert np.allclose(pose[3:], [180, 0, 137.67], atol=1e-9)


def test_flap_and_row_tilt_the_span_axis():
    f = DofFrame(AxesConfig(), EQ)
    down = np.array([0, 0, -1.0])                # span direction at rest (tool z)
    R = f.rotation(values(row=10))[0] @ kin.rpy_to_matrix(EQ[3:]).T
    assert np.allclose(R @ down, [0, np.sin(np.radians(10)), -np.cos(np.radians(10))])
    R = f.rotation(values(flap=10))[0] @ kin.rpy_to_matrix(EQ[3:]).T
    assert np.allclose(R @ down, [-np.sin(np.radians(10)), 0, -np.cos(np.radians(10))])


def test_pose_round_trip_all_dofs():
    f = DofFrame(AxesConfig(), EQ)
    rng = np.random.default_rng(1)
    v = rng.uniform(-1, 1, (50, 6)) * [40, 30, 30, 80, 80, 80]
    assert np.allclose(f.from_pose(f.to_pose(v)), v, atol=1e-8)
    assert np.allclose(f.from_pose(f.to_pose(v[3])), v[3], atol=1e-8)


def test_round_trip_survives_the_roll_wrap():
    """The arm reports roll in (-180, 180]; with the tool down it flips sign."""
    f = DofFrame(AxesConfig(), EQ)
    v = values(row=5, flap=-3, pitch=7, heave=4)
    pose = f.to_pose(v)
    wrapped = pose.copy()
    wrapped[3:] = (wrapped[3:] + 180) % 360 - 180
    assert np.allclose(f.from_pose(wrapped), v, atol=1e-8)


def test_streamed_rpy_is_continuous():
    f = DofFrame(AxesConfig(), EQ)
    t = np.linspace(0, 1, 400)
    v = np.zeros((400, 6))
    v[:, 2] = 20 * np.sin(2 * np.pi * t)         # row: swings roll through 180
    rpy = f.to_pose(v)[:, 3:]
    assert np.abs(np.diff(rpy, axis=0)).max() < 1.0
    assert rpy[:, 0].max() > 180 > rpy[:, 0].min()


def test_axes_must_be_sensible():
    bad = AxesConfig()
    bad.flap = [0, 0, 1]                          # parallel to pitch
    with pytest.raises(ValueError):
        DofFrame(bad, EQ)
    flipped = AxesConfig()
    flipped.pitch = [0, 0, 1]                     # other handedness is fine
    f = DofFrame(flipped, EQ)
    v = values(pitch=10, flap=4, row=-6)
    assert np.allclose(f.to_pose(values(pitch=10))[3:], [180, 0, 157.67], atol=1e-9)
    assert np.allclose(f.from_pose(f.to_pose(v)), v, atol=1e-8)


# ---------------------------------------------------------------- motion plan
def make_plan(n_startup=2.0, **dofs):
    case = Case(1, n_periods=4, n_startup=n_startup)
    for name, m in dofs.items():
        case.dofs[name] = m
    return MotionPlan(case, DofFrame(AxesConfig(), EQ), MotionConfig())


def test_demand_is_the_documented_formula():
    plan = make_plan(pitch=DofMotion(10, 1.0, 30), heave=DofMotion(20, 2.0, 0, "sine", 0.5))
    t = np.linspace(0, 4, 500)
    d = plan.demand(t)
    assert np.allclose(d[:, 0], 10 * np.sin(2 * np.pi * t + np.radians(30)))
    assert d[:, 4].max() == pytest.approx(20, rel=1e-3)
    assert d[:, 4].min() == pytest.approx(-10, rel=1e-3)        # asym 0.5
    assert np.all(d[:, [1, 2, 3, 5]] == 0)


def test_envelope_ramps_then_holds_then_ramps():
    plan = make_plan(pitch=DofMotion(10, 1.0))
    assert (plan.t_startup, plan.t_measure, plan.t_total) == (2.0, 4.0, 8.0)
    tau = np.array([-1, 0, 1.0, 2.0, 4.0, 6.0, 7.0, 8.0, 9.0])
    assert np.allclose(plan.envelope(tau), [0, 0, 0.5, 1, 1, 1, 0.5, 0, 0])


def test_phase_is_referenced_to_the_start_of_measurement():
    plan = make_plan(pitch=DofMotion(10, 1.0, 90))
    assert plan.dof_values(plan.t_startup)[0, 0] == pytest.approx(10.0)   # sin(90 deg)
    t = np.linspace(0, 4, 200)
    assert np.allclose(plan.dof_values(plan.t_startup + t), plan.demand(t))


def test_motion_starts_and_ends_at_rest_without_jumps():
    plan = make_plan(pitch=DofMotion(10, 1.0, 90), heave=DofMotion(30, 1.0))
    tau = np.arange(-0.5, plan.t_total + 0.5, 0.001)
    v = plan.dof_values(tau)
    assert np.allclose(v[0], 0) and np.allclose(v[-1], 0)
    speed = np.gradient(v, 0.001, axis=0)
    # No velocity step anywhere (peak speed is ~190 mm/s; a jump would show
    # as a much larger sample-to-sample change than this).
    assert np.abs(np.diff(speed, axis=0)).max() < 2.5


def test_stop_fades_smoothly_to_rest():
    plan = make_plan(pitch=DofMotion(10, 1.0))
    tau = np.arange(3.0, 5.5, 0.001)
    v = plan.dof_values(tau, stop_tau=3.3, stop_ramp_s=1.5)[:, 0]
    assert np.allclose(v[tau <= 3.3], plan.dof_values(tau[tau <= 3.3])[:, 0])
    assert np.allclose(v[tau >= 4.8], 0, atol=1e-9)
    assert np.abs(np.diff(v)).max() < 0.08                      # no jump (deg/ms)


def test_one_period_spans_the_lowest_frequency():
    plan = make_plan(pitch=DofMotion(10, 2.0), heave=DofMotion(5, 0.5))
    t, d = plan.one_period()
    assert t[-1] == pytest.approx(2.0) and d.shape == (len(t), 6)
