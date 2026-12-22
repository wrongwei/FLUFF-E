"""The offline pre-check: every way a case can be impossible must be caught."""

import copy

import numpy as np
import pytest

from fluffe import kinematics as kin
from fluffe.cases import Case, DofMotion
from fluffe.config import Attachment, RigConfig, SafeZone
from fluffe.geometry import RigGeometry
from fluffe.safety import MotionChecker


def make_case(n_periods=4, n_startup=2, depth=150, speed=20, **dofs):
    case = Case(1, n_periods=n_periods, n_startup=n_startup, depth_mm=depth,
                flume_speed_cm_s=speed)
    for name, m in dofs.items():
        case.dofs[name] = m
    return case


@pytest.fixture(scope="module")
def checker():
    return MotionChecker(RigConfig(), SafeZone(), Attachment())


GENTLE = dict(pitch=DofMotion(10, 0.5), heave=DofMotion(30, 0.5, 90))


def test_gentle_case_passes_in_water_and_air(checker):
    result = checker.check_case(make_case(**GENTLE), inertial=True)
    assert result.ok, result.summary()
    assert 0 < result.metrics["joint_speed_deg_s"] < checker.arm.max_joint_speed_deg_s
    assert result.metrics["tcp_speed_mm_s"] == pytest.approx(2 * np.pi * 0.5 * 30, rel=0.05)
    assert result.air_pose is not None


def test_bad_parameters_are_reported_without_simulating(checker):
    result = checker.check_case(make_case(pitch=DofMotion(10, 0.0)))
    assert not result.ok and "frequency" in result.summary()
    result = checker.check_case(make_case(n_startup=0, **GENTLE))
    assert "n_startup" in result.summary()


def test_out_of_reach():
    zone = SafeZone(x_min=-5000.0, x_max=5000.0)     # walls out of the way
    chk = MotionChecker(RigConfig(), zone, Attachment())
    result = chk.check_case(make_case(heave=DofMotion(700, 0.05)))
    assert not result.ok and "reach" in result.summary()


def test_too_fast(checker):
    result = checker.check_case(make_case(pitch=DofMotion(40, 3.0)))
    assert "joint speed" in result.summary()


def test_tcp_speed_limit():
    rig = RigConfig()
    rig.arm.max_tcp_speed_mm_s = 50.0
    result = MotionChecker(rig, SafeZone(), Attachment()).check_case(
        make_case(heave=DofMotion(30, 0.5)))
    assert "TCP speed" in result.summary()


def test_wall_collision():
    zone = SafeZone()
    zone.x_max = 640.0                           # far wall 115 mm from the station
    chk = MotionChecker(RigConfig(), zone, Attachment())
    # 30 mm of heave + 30 mm sting radius + 20 mm margin fits; 60 mm does not.
    assert chk.check_case(make_case(**GENTLE)).ok is True
    result = chk.check_case(make_case(heave=DofMotion(70, 0.3)))
    assert "far wall" in result.summary()


def test_wall_only_applies_below_its_top():
    """The arm may reach over a wall that the attachment must stay inside."""
    zone = SafeZone()
    chk = MotionChecker(RigConfig(), zone, Attachment())
    q = chk.neutral_joints()
    body = chk.geo.body(q)
    assert body["upper_arm"][0][:, 0].min() < zone.x_min     # arm is outside the walls...
    assert chk.zone_problem(body) is None                    # ...but above their tops
    zone2 = copy.copy(zone)
    zone2.z_wall_top = 1000.0                                # walls up to the ceiling
    assert "near wall" in MotionChecker(RigConfig(), zone2, Attachment()).zone_problem(body)


def test_floor_and_ceiling():
    zone = SafeZone()
    zone.z_floor = -400.0
    result = MotionChecker(RigConfig(), zone, Attachment()).check_case(make_case(**GENTLE))
    assert "floor" in result.summary()
    zone = SafeZone()
    zone.z_ceiling = 500.0
    chk = MotionChecker(RigConfig(), zone, Attachment())
    assert "ceiling" in " ".join(chk.check_rig())
    assert "ceiling" in chk.check_case(make_case(**GENTLE)).summary()


def test_arm_must_stay_out_of_the_water(checker):
    result = checker.check_case(make_case(depth=400, **GENTLE))
    assert "arm itself would enter the water" in result.summary()


def test_flume_speed_limit(checker):
    assert "pump limit" in checker.check_case(make_case(speed=150, **GENTLE)).summary()


def test_tilt_limit(checker):
    result = checker.check_case(make_case(flap=DofMotion(70, 0.05)))
    assert "flap/row" in result.summary()


def test_joint_limit_is_checked(checker):
    q = checker.neutral_joints()
    q[2] = np.radians(10.5)                      # J3 upper limit is 11 deg
    assert "joint 3" in checker.joint_problem(q)
    assert checker.joint_problem(checker.neutral_joints()) is None


def test_self_collision_is_detected(checker):
    """Fold the wrist so the sting swings back into the arm."""
    q = checker.neutral_joints()
    assert checker.self_problem(checker.geo.body(q)) is None
    q[4] = np.radians(170.0)
    assert "sting would hit the arm" in checker.self_problem(checker.geo.body(q))


def test_air_run_clears_the_water(checker):
    """Flapping swings the tip down: the in-air pose must rise to compensate."""
    geo = checker.geo
    still = checker.air_pose_for(make_case(pitch=DofMotion(10, 0.5)))
    assert still[2] == pytest.approx(geo.neutral_pose()[2])
    case = make_case(dive=DofMotion(40, 0.5), flap=DofMotion(15, 0.5))
    air = checker.air_pose_for(case)
    assert air[2] > geo.neutral_pose()[2] + 20
    # Verify directly: simulate and find the lowest attachment point.
    plan = checker.plan(case, air)
    lowest = np.inf
    q = checker.neutral_joints()
    for tau in np.arange(0, case.t_total, 0.02):
        T = kin.pose_to_matrix(plan.pose(tau))
        q = kin.inverse(T, q, geo.tool)
        lowest = min(lowest, geo.body(q)["attachment"][0][:, 2].min())
    clearance = lowest - checker.zone.water_surface_z
    assert clearance == pytest.approx(checker.arm.air_clearance_mm, abs=1.0)


def test_resting_poses():
    zone, att, rig = SafeZone(), Attachment(), RigConfig()
    geo = RigGeometry(rig, zone, att)
    water = geo.water_pose(100.0)
    # Mid-span (half the height below the load cell) sits 100 mm under water.
    assert water[2] - att.height_mm / 2 == pytest.approx(zone.water_surface_z - 100)
    # Neutral: the bottom of the attachment is one clearance above the water.
    assert geo.neutral_pose()[2] - att.height_mm == pytest.approx(
        zone.water_surface_z + rig.arm.air_clearance_mm)
    # Dry: the load cell (the TCP) is one clearance above the water.
    assert geo.dry_pose()[2] == pytest.approx(zone.water_surface_z
                                              + rig.arm.air_clearance_mm)
    assert list(water[:2]) == [zone.station_x, zone.station_y]
    assert geo.tcp_offset == [0, 0, 200.0, 0, 0, 142.2]


def test_attachment_size_matters():
    """A longer attachment reaches the floor sooner."""
    zone = SafeZone()
    zone.z_floor = -500.0
    small = MotionChecker(RigConfig(), zone, Attachment(height_mm=200))
    big = MotionChecker(RigConfig(), zone, Attachment(height_mm=600))
    case = make_case(depth=120, **GENTLE)
    assert small.check_case(case).ok
    assert not big.check_case(case).ok


def test_approach_check(checker):
    geo = checker.geo
    start = geo.water_pose(150.0)
    q = kin.inverse(kin.pose_to_matrix(start), checker.neutral_joints(), geo.tool)
    assert checker.check_approach(q, start) == []
    far = start.copy()
    far[0] = 900.0                               # beyond the far wall
    assert checker.check_approach(q, far) != []


def test_sample_poses_cover_water_and_air(checker):
    poses = checker.sample_poses(make_case(**GENTLE), inertial=True, n=8)
    labels = [label for label, _ in poses]
    assert labels.count("in water") == 9 and labels.count("in air") == 9
    assert labels[0] == "neutral"
