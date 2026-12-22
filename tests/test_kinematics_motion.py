"""Arm model, DoF <-> pose mapping and the motion plan."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from fluffe import kinematics as kin
from fluffe.cases import Case, DofMotion, DOFS
from fluffe.config import FrameConfig, MotionConfig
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


def test_lab_frame_in_the_arm_base_frame():
    """Lab: x downstream, z up, y = z cross x. On this rig flow runs along base -Y."""
    L = kin.lab_to_base([0, -1, 0])
    assert np.allclose(L @ [1, 0, 0], [0, -1, 0])       # downstream
    assert np.allclose(L @ [0, 1, 0], [1, 0, 0])        # lab y = base +X (far wall)
    assert np.allclose(L @ [0, 0, 1], [0, 0, 1])
    assert np.isclose(np.linalg.det(L), 1.0)            # right-handed
    assert np.allclose(kin.lab_to_base([3, 0, 0]), np.eye(3))
    for bad in ([0, 0, 1], [0, -1, 0.2], [0, 0, 0], [1, 0]):
        with pytest.raises(ValueError):
            kin.lab_to_base(bad)


# ---------------------------------------------------------------- DoF frame
def test_translations_are_along_the_lab_axes():
    f = DofFrame(FrameConfig(), EQ)
    assert np.allclose(f.to_pose(values(surge=10))[:3] - EQ[:3], [0, -10, 0])   # downstream
    assert np.allclose(f.to_pose(values(sway=10))[:3] - EQ[:3], [10, 0, 0])     # to the left
    assert np.allclose(f.to_pose(values(plunge=10))[:3] - EQ[:3], [0, 0, 10])   # up
    assert np.allclose(f.to_pose(values())[3:], EQ[3:])


def test_yaw_is_a_right_handed_rotation_about_the_vertical():
    f = DofFrame(FrameConfig(), EQ)
    pose = f.to_pose(values(yaw=10))
    assert np.allclose(pose[:3], EQ[:3])
    assert np.allclose(pose[3:], [180, 0, 157.67], atol=1e-9)


def test_roll_and_pitch_tilt_the_span_axis():
    f = DofFrame(FrameConfig(), EQ)
    s10, c10 = np.sin(np.radians(10)), np.cos(np.radians(10))
    down = np.array([0, 0, -1.0])                # span direction at rest
    lab = lambda v: f.L.T @ v                    # base -> lab components
    # Roll about +x (downstream): the tip swings toward +y.
    R = f.rotation(values(roll=10))[0] @ kin.rpy_to_matrix(EQ[3:]).T
    assert np.allclose(lab(R @ down), [0, s10, -c10])
    # Pitch about +y: the tip swings upstream (-x).
    R = f.rotation(values(pitch=10))[0] @ kin.rpy_to_matrix(EQ[3:]).T
    assert np.allclose(lab(R @ down), [-s10, 0, -c10])


def test_rotation_order_options():
    """body: yaw about the propulsor's own span. lab: yaw about the fixed vertical."""
    down = np.array([0, 0, -1.0])
    span = lambda f, v: f.L.T @ (f.rotation(v)[0] @ kin.rpy_to_matrix(EQ[3:]).T @ down)
    body = DofFrame(FrameConfig(yaw_axis="body"), EQ)
    assert np.allclose(span(body, values(roll=20, yaw=30)), span(body, values(roll=20)))
    lab = DofFrame(FrameConfig(yaw_axis="lab"), EQ)
    turned = Rotation.from_euler("z", 30, degrees=True).apply(span(lab, values(roll=20)))
    assert np.allclose(span(lab, values(roll=20, yaw=30)), turned)
    # A single rotation is the same either way.
    for v in (values(roll=15), values(pitch=-8), values(yaw=25)):
        assert np.allclose(body.to_pose(v), lab.to_pose(v))
    with pytest.raises(ValueError):
        DofFrame(FrameConfig(yaw_axis="sideways"), EQ)


@pytest.mark.parametrize("yaw_axis", ["body", "lab"])
def test_pose_round_trip_all_dofs(yaw_axis):
    f = DofFrame(FrameConfig(yaw_axis=yaw_axis), EQ)
    rng = np.random.default_rng(1)
    v = rng.uniform(-1, 1, (50, 6)) * [30, 30, 40, 80, 80, 80]
    assert np.allclose(f.from_pose(f.to_pose(v)), v, atol=1e-8)
    assert np.allclose(f.from_pose(f.to_pose(v[3])), v[3], atol=1e-8)


def test_round_trip_survives_the_roll_wrap():
    """The arm reports roll in (-180, 180]; with the tool down it flips sign."""
    f = DofFrame(FrameConfig(), EQ)
    v = values(pitch=5, roll=-3, yaw=7, sway=4)
    pose = f.to_pose(v)
    wrapped = pose.copy()
    wrapped[3:] = (wrapped[3:] + 180) % 360 - 180
    assert np.allclose(f.from_pose(wrapped), v, atol=1e-8)


def test_streamed_rpy_is_continuous():
    f = DofFrame(FrameConfig(), EQ)
    t = np.linspace(0, 1, 400)
    v = np.zeros((400, 6))
    v[:, 1] = 20 * np.sin(2 * np.pi * t)         # pitch: swings the arm's roll through 180
    rpy = f.to_pose(v)[:, 3:]
    assert np.abs(np.diff(rpy, axis=0)).max() < 1.0
    assert rpy[:, 0].max() > 180 > rpy[:, 0].min()


# ---------------------------------------------------------------- motion plan
def make_plan(n_startup=2.0, **dofs):
    case = Case(1, n_periods=4, n_startup=n_startup)
    for name, m in dofs.items():
        case.dofs[name] = m
    return MotionPlan(case, DofFrame(FrameConfig(), EQ), MotionConfig())


def test_demand_is_the_documented_formula():
    plan = make_plan(yaw=DofMotion(10, 1.0, 30), sway=DofMotion(20, 2.0, 0, "sine", 0.5))
    t = np.linspace(0, 4, 500)
    d = plan.demand(t)
    assert np.allclose(d[:, 2], 10 * np.sin(2 * np.pi * t + np.radians(30)))
    assert d[:, 4].max() == pytest.approx(20, rel=1e-3)
    assert d[:, 4].min() == pytest.approx(-10, rel=1e-3)        # asym 0.5
    assert np.all(d[:, [0, 1, 3, 5]] == 0)


def test_static_offsets_add_to_the_demand():
    plan = make_plan(yaw=DofMotion(10, 1.0, mean=5), plunge=DofMotion(mean=-60),
                     sway=DofMotion(20, 1.0, mean=30))
    t = np.linspace(0, 4, 400)
    d = plan.demand(t)
    assert np.allclose(d[:, 2], 5 + 10 * np.sin(2 * np.pi * t))
    assert np.allclose(d[:, 4], 30 + 20 * np.sin(2 * np.pi * t))
    assert np.allclose(d[:, 5], -60)
    # During the measurement the arm is commanded exactly the demand.
    assert np.allclose(plan.dof_values(plan.t_startup + t), d)


def test_resting_pose_has_the_mean_translations_but_no_rotation():
    """Mean rotations are ramped in with the amplitude, so every rest pose is upright."""
    plan = make_plan(yaw=DofMotion(10, 1.0, mean=5), roll=DofMotion(mean=8),
                     plunge=DofMotion(mean=-60), sway=DofMotion(20, 1.0, mean=30))
    assert np.allclose(plan.rest_values, [0, 0, 0, 0, 30, -60])
    rest = plan.rest_pose()
    assert np.allclose(rest[:3] - EQ[:3], [30, 0, -60]) and np.allclose(rest[3:], EQ[3:])
    for tau in (-1.0, 0.0, plan.t_total, plan.t_total + 1.0):
        assert np.allclose(plan.dof_values(tau)[0], plan.rest_values)
    # Half-way up the ramp the mean rotations are half applied; the mean
    # translations are fully there throughout.
    half = plan.dof_values(plan.t_startup / 2)[0]
    assert half[0] == pytest.approx(4.0) and half[5] == pytest.approx(-60)


def test_envelope_ramps_then_holds_then_ramps():
    plan = make_plan(yaw=DofMotion(10, 1.0))
    assert (plan.t_startup, plan.t_measure, plan.t_total) == (2.0, 4.0, 8.0)
    tau = np.array([-1, 0, 1.0, 2.0, 4.0, 6.0, 7.0, 8.0, 9.0])
    assert np.allclose(plan.envelope(tau), [0, 0, 0.5, 1, 1, 1, 0.5, 0, 0])


def test_phase_is_referenced_to_the_start_of_measurement():
    plan = make_plan(yaw=DofMotion(10, 1.0, 90))
    assert plan.dof_values(plan.t_startup)[0, 2] == pytest.approx(10.0)   # sin(90 deg)
    t = np.linspace(0, 4, 200)
    assert np.allclose(plan.dof_values(plan.t_startup + t), plan.demand(t))


def test_motion_starts_and_ends_at_rest_without_jumps():
    plan = make_plan(yaw=DofMotion(10, 1.0, 90, mean=12), sway=DofMotion(30, 1.0, mean=20))
    tau = np.arange(-0.5, plan.t_total + 0.5, 0.001)
    v = plan.dof_values(tau)
    assert np.allclose(v[0], plan.rest_values) and np.allclose(v[-1], plan.rest_values)
    speed = np.gradient(v, 0.001, axis=0)
    # No velocity step anywhere (peak speed is ~190 mm/s; a jump would show
    # as a much larger sample-to-sample change than this).
    assert np.abs(np.diff(speed, axis=0)).max() < 2.5


def test_stop_fades_smoothly_to_rest():
    plan = make_plan(yaw=DofMotion(10, 1.0, mean=6))
    tau = np.arange(3.0, 5.5, 0.001)
    v = plan.dof_values(tau, stop_tau=3.3, stop_ramp_s=1.5)[:, 2]
    assert np.allclose(v[tau <= 3.3], plan.dof_values(tau[tau <= 3.3])[:, 2])
    assert np.allclose(v[tau >= 4.8], 0, atol=1e-9)             # upright again
    assert np.abs(np.diff(v)).max() < 0.08                      # no jump (deg/ms)


def test_one_period_spans_the_lowest_frequency():
    plan = make_plan(yaw=DofMotion(10, 2.0), sway=DofMotion(5, 0.5))
    t, d = plan.one_period()
    assert t[-1] == pytest.approx(2.0) and d.shape == (len(t), 6)
