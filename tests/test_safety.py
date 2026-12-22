"""The offline pre-check: every way a case can be impossible must be caught."""

import copy

import numpy as np
import pytest

from fluffe import kinematics as kin
from fluffe.cases import Case, DofMotion
from fluffe.config import Attachment, RigConfig, SafeZone
from fluffe.geometry import RigGeometry
from fluffe.safety import MotionChecker, _MOVING_PARTS


def roomy(**changes) -> SafeZone:
    """The facility with a high ceiling, so the ceiling is not what limits a test."""
    zone = SafeZone(z_ceiling=900.0)
    for name, value in changes.items():
        setattr(zone, name, value)
    return zone


def make_case(n_periods=4, n_startup=2, plunge=-50.0, speed=20, **dofs):
    """A case with the top of the propulsor `-plunge` mm under water."""
    case = Case(1, n_periods=n_periods, n_startup=n_startup, flume_speed_cm_s=speed)
    case.dofs["plunge"] = plunge if isinstance(plunge, DofMotion) else DofMotion(mean=plunge)
    for name, m in dofs.items():
        case.dofs[name] = m
    return case


@pytest.fixture(scope="module")
def checker():
    return MotionChecker(RigConfig(), roomy(), Attachment())


GENTLE = dict(yaw=DofMotion(10, 0.5), sway=DofMotion(30, 0.5, 90))


# ---------------------------------------------------------------- whole cases
def test_gentle_case_passes_in_water_and_air(checker):
    result = checker.check_case(make_case(**GENTLE), inertial=True)
    assert result.ok, result.summary()
    assert 0 < result.metrics["joint_speed_deg_s"] < checker.arm.max_joint_speed_deg_s
    assert result.metrics["tcp_speed_mm_s"] == pytest.approx(2 * np.pi * 0.5 * 30, rel=0.05)
    assert result.air_lift > 0
    assert checker.check_case(make_case(**GENTLE)).air_lift is None


def test_static_offsets_are_checked_too(checker):
    """A case that only holds an offset pose is simulated like any other."""
    ok = make_case(plunge=-80, yaw=DofMotion(freq=0.5, mean=15), sway=DofMotion(mean=40))
    assert checker.check_case(ok).ok
    too_far = make_case(sway=DofMotion(mean=600), yaw=DofMotion(freq=0.5))
    assert "move to the starting position" in checker.check_case(too_far).summary()
    too_tilted = make_case(roll=DofMotion(freq=0.5, mean=75))
    assert "roll/pitch" in checker.check_case(too_tilted).summary()


def test_bad_parameters_are_reported_without_simulating(checker):
    result = checker.check_case(make_case(yaw=DofMotion(10, 0.0)))
    assert not result.ok and "frequency" in result.summary()
    result = checker.check_case(make_case(n_startup=0, **GENTLE))
    assert "n_startup" in result.summary()


def test_out_of_reach():
    zone = roomy(y_min=-5000.0, y_max=5000.0)        # walls out of the way
    chk = MotionChecker(RigConfig(), zone, Attachment())
    result = chk.check_case(make_case(sway=DofMotion(700, 0.05)))
    assert not result.ok and "reach" in result.summary()


def test_too_fast(checker):
    result = checker.check_case(make_case(yaw=DofMotion(40, 3.0)))
    assert "joint speed" in result.summary()


def test_tcp_speed_limit():
    rig = RigConfig()
    rig.arm.max_tcp_speed_mm_s = 50.0
    result = MotionChecker(rig, roomy(), Attachment()).check_case(
        make_case(sway=DofMotion(30, 0.5)))
    assert "TCP speed" in result.summary()


def test_flume_speed_limit(checker):
    assert "pump limit" in checker.check_case(make_case(speed=150, **GENTLE)).summary()


def test_tilt_limit(checker):
    result = checker.check_case(make_case(roll=DofMotion(70, 0.05)))
    assert "roll/pitch" in result.summary()


# ---------------------------------------------------------------- the safe zone
def test_wall_collision():
    zone = roomy()
    zone.y_max = zone.station_y + 115.0          # far wall 115 mm from the station
    chk = MotionChecker(RigConfig(), zone, Attachment())
    # 30 mm of sway + 30 mm sting radius + 20 mm margin fits; 70 mm does not.
    assert chk.check_case(make_case(**GENTLE)).ok is True
    result = chk.check_case(make_case(sway=DofMotion(70, 0.3)))
    assert "far wall (y_max)" in result.summary()


def test_streamwise_limits_are_along_lab_x():
    """Surge is downstream (+x); the limits x_min / x_max bound it."""
    chk = MotionChecker(RigConfig(), roomy(x_min=-100.0, x_max=100.0), Attachment())
    still = dict(yaw=DofMotion(freq=0.5))
    assert chk.check_case(make_case(**still)).ok
    down = chk.check_case(make_case(surge=DofMotion(mean=60), **still))
    assert "downstream limit (x_max)" in down.summary()
    up = chk.check_case(make_case(surge=DofMotion(mean=-60), **still))
    assert "upstream limit (x_min)" in up.summary()


def test_near_wall_is_the_one_nearest_the_arm():
    """Works for an arm on either side of the test section."""
    def problem(zone, y):
        chk = MotionChecker(RigConfig(), zone, Attachment())
        inside = chk.geo.to_base([[zone.station_x, zone.station_y, -300.0]])
        body = {name: (inside, 0.0) for name in _MOVING_PARTS}
        body["propulsor"] = (chk.geo.to_base([[zone.station_x, y, -300.0]]), 0.0)
        return chk.zone_problem(body)
    right = roomy()                                  # arm on the right: test section at +y
    assert problem(right, right.y_min + 5) == "propulsor would hit the near wall (y_min)"
    assert problem(right, right.y_max - 5) == "propulsor would hit the far wall (y_max)"
    left = roomy(y_min=-837.7, y_max=-228.1, station_y=-532.9)
    assert problem(left, left.y_max - 5) == "propulsor would hit the near wall (y_max)"
    assert problem(left, left.y_min + 5) == "propulsor would hit the far wall (y_min)"
    assert problem(right, right.station_y) is None


def test_wall_only_applies_below_its_top():
    """The arm may reach over a wall that the propulsor must stay inside."""
    zone = roomy()
    chk = MotionChecker(RigConfig(), zone, Attachment())
    q = chk.neutral_joints()
    body = chk.geo.body(q)
    upper_arm_y = chk.geo.to_lab(body["upper_arm"][0])[:, 1]
    assert upper_arm_y.min() < zone.y_min                    # arm is outside the walls...
    assert chk.zone_problem(body) is None                    # ...but above their tops
    zone2 = copy.copy(zone)
    zone2.z_wall_top = 850.0                                 # walls nearly up to the ceiling
    assert "near wall" in MotionChecker(RigConfig(), zone2, Attachment()).zone_problem(body)


def test_floor():
    zone = roomy(z_floor=-400.0)
    result = MotionChecker(RigConfig(), zone, Attachment()).check_case(make_case(**GENTLE))
    assert "floor" in result.summary()


def test_ceiling_too_low_for_any_pose():
    chk = MotionChecker(RigConfig(), SafeZone(z_ceiling=400.0), Attachment())
    assert "ceiling" in " ".join(chk.check_rig())
    assert "ceiling" in chk.check_case(make_case(**GENTLE)).summary()


def test_arm_must_stay_out_of_the_water(checker):
    result = checker.check_case(make_case(plunge=-250, **GENTLE))
    assert "arm itself would come too close to the water" in result.summary()


def test_arm_keeps_a_50_mm_buffer_above_the_water(checker):
    """Only the sting, load cell and propulsor may go near or into the water."""
    att, zone = checker.att, checker.zone
    assert checker.arm.arm_water_clearance_mm == 50.0
    still = dict(yaw=DofMotion(freq=0.5))
    # Upright, the lowest point of the arm is its end flange, which is
    # top_to_flange above the propulsor top: the top can go 160 - 50 = 110 mm deep.
    limit = -(att.top_to_flange_mm - 50.0)
    assert checker.check_case(make_case(plunge=limit + 2, **still)).ok
    result = checker.check_case(make_case(plunge=limit - 2, **still))
    assert "must stay 50 mm above it" in result.summary()
    # The buffer follows the setting and the water level.
    rig = RigConfig()
    rig.arm.arm_water_clearance_mm = 80.0
    cautious = MotionChecker(rig, roomy(), Attachment())
    assert not cautious.check_case(make_case(plunge=limit + 2, **still)).ok
    higher_water = MotionChecker(RigConfig(), roomy(water_surface_z=zone.water_surface_z + 30),
                                 Attachment())
    # Same plunge = same height above the (higher) water: still fine.
    assert higher_water.check_case(make_case(plunge=limit + 2, **still)).ok
    # A plunge oscillation is judged at its lowest point.
    assert not checker.check_case(make_case(plunge=DofMotion(15, 0.5, mean=limit + 10))).ok
    assert checker.check_case(make_case(plunge=DofMotion(5, 0.5, mean=limit + 10))).ok


def test_arm_bottom_accounts_for_padding_and_a_tilted_flange(checker):
    geo, arm = checker.geo, checker.arm
    frame = checker.frame()
    bottom = lambda v, q: (lambda q: (geo.body(q)["_arm_bottom"][0][0, 2], q))(
        kin.inverse(kin.pose_to_matrix(frame.to_pose(v)), q, geo.tool))
    q0 = checker.neutral_joints()
    upright = [0, 0, 0, 0, 0, -60]
    low, q = bottom(upright, q0)
    flange_z = geo.body(q)["_flange"][0][0, 2]
    assert low == pytest.approx(flange_z)                    # flat flange, pointing down
    # Tilted: the rim of the flange dips below its centre by r * sin(tilt).
    low_t, q = bottom([30, 0, 0, 0, 0, -60], q)
    flange_t = geo.body(q)["_flange"][0][0, 2]
    assert low_t == pytest.approx(flange_t - arm.flange_radius_mm * np.sin(np.radians(30)))
    # The padded links count too: every arm point, less its padding, is above "bottom".
    body = geo.body(q)
    for part in ("upper_arm", "forearm"):
        pts, r = body[part]
        assert (pts[:, 2] - r).min() >= low_t - 1e-9
    # A tilt that brings the rim into the buffer is refused although the
    # flange centre alone would pass.
    v = [40, 0, 0, 0, 0, -60]
    _, q = bottom(v, q)
    b = geo.body(q)
    water = checker.zone.water_surface_z
    assert b["_flange"][0][0, 2] > water + 50 > b["_arm_bottom"][0][0, 2]
    assert "too close to the water" in checker.water_problem(b, in_air=False)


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


# ---------------------------------------------------------------- the facility as measured
def test_default_facility_dimensions():
    """The numbers the lab gave, converted to the lab frame (mm)."""
    z = SafeZone()
    assert z.y_min == pytest.approx(6.5 * 25.4 + 63.0)            # 228.1
    assert z.y_max - z.y_min == pytest.approx(24 * 25.4)          # 24 in wide
    assert z.z_ceiling == pytest.approx(23.75 * 25.4)             # above the arm base
    assert z.z_wall_top == pytest.approx(-0.25 * 25.4)            # base 1/4 in above the walls
    assert z.z_wall_top - z.z_floor == pytest.approx(31.875 * 25.4)
    assert z.water_surface_z - z.z_floor == pytest.approx(24 * 25.4)
    assert z.station_y == pytest.approx((z.y_min + z.y_max) / 2)  # midway between the walls
    assert z.station_x == 0.0                                     # abeam of the arm base
    assert z.confirmed is False
    assert Attachment().loadcell_to_flange_mm == pytest.approx(5.25 * 25.4)


def test_default_settings_are_usable():
    chk = MotionChecker(RigConfig(), SafeZone(), Attachment())
    assert chk.check_rig() == [] and chk.warnings() == []
    assert chk.check_case(make_case(**GENTLE)).ok
    assert chk.geo.tip_immersion_at_neutral_mm() < 0             # tip clear of the water


def test_low_ceiling_limits_the_neutral_pose():
    """A long propulsor cannot be lifted clear under the real ceiling: the
    neutral pose is then as high as the arm goes, and the user is told."""
    short = MotionChecker(RigConfig(), SafeZone(), Attachment())
    long_ = MotionChecker(RigConfig(), SafeZone(), Attachment(span_mm=300.0))
    assert short.geo.neutral_shortfall_mm == pytest.approx(0.0, abs=0.5)
    assert long_.geo.neutral_shortfall_mm > 100
    assert long_.geo.tip_immersion_at_neutral_mm() > 0
    assert long_.check_rig() == []                               # still usable...
    assert "under water" in long_.warnings()[0]                  # ...with a warning
    assert long_.check_case(make_case(**GENTLE)).ok
    # The neutral pose itself respects the ceiling, padding and margin.
    body = long_.geo.body(long_.neutral_joints())
    assert long_.zone_problem(body) is None
    # With the same propulsor under a high ceiling there is no shortfall.
    assert MotionChecker(RigConfig(), roomy(), Attachment(span_mm=300.0)
                         ).geo.neutral_shortfall_mm == 0.0


def test_low_ceiling_limits_runs_in_air():
    chk = MotionChecker(RigConfig(), SafeZone(), Attachment())
    # A gentle case fits under the ceiling when raised out of the water...
    assert chk.check_case(make_case(**GENTLE), inertial=True).ok
    # ...one that needs much more height does not.
    result = chk.check_case(make_case(plunge=DofMotion(40, 0.3, mean=-40)), inertial=True)
    assert not result.ok
    assert "in-air position" in result.summary() and "ceiling" in result.summary()


def test_ceiling_has_its_own_small_margin():
    """Drop-tile ceiling: 5 mm is enough there; walls and floor keep 20 mm."""
    zone = SafeZone()
    assert (zone.ceiling_margin_mm, zone.margin_mm) == (5.0, 20.0)
    chk = MotionChecker(RigConfig(), zone, Attachment())
    pad = chk.arm.link_radius_mm

    def body_with_top_at(z_top):
        inside = chk.geo.to_base([[zone.station_x, zone.station_y, 100.0]])
        body = {name: (inside, 0.0) for name in _MOVING_PARTS}
        body["forearm"] = (chk.geo.to_base([[0.0, 300.0, z_top - pad]]), pad)
        return body
    assert chk.zone_problem(body_with_top_at(zone.z_ceiling - 6.0)) is None
    assert chk.zone_problem(body_with_top_at(zone.z_ceiling - 4.0)) == \
        "forearm would hit the ceiling"
    # The margin is a setting.
    cautious = MotionChecker(RigConfig(), SafeZone(ceiling_margin_mm=30.0), Attachment())
    assert cautious.zone_problem(body_with_top_at(zone.z_ceiling - 6.0)) is not None
    # With 5 mm the default neutral pose has room to spare under the ceiling.
    q = chk.neutral_joints()
    top = max((pts[:, 2] + r).max() for name, (pts, r) in chk.geo.body(q).items()
              if name in ("upper_arm", "forearm", "wrist"))
    assert zone.z_ceiling - 5.0 - top > 10.0


# ---------------------------------------------------------------- resting poses
def test_resting_poses():
    zone, att, rig = SafeZone(), Attachment(), RigConfig()
    geo = RigGeometry(rig, zone, att)
    top_below_tcp = att.top_to_flange_mm - att.loadcell_to_flange_mm
    # Zero: the top of the propulsor is at the water surface.
    zero = geo.zero_pose()
    assert zero[2] - top_below_tcp == pytest.approx(zone.water_surface_z)
    # ...midway between the walls and abeam of the arm base. In the ARM frame
    # lab y is +X and lab x is -Y.
    assert np.allclose(zero[:2], [zone.station_y, -zone.station_x])
    assert np.allclose(zero[3:], rig.arm.equilibrium_rpy_deg)
    # Neutral: the tip of the propulsor is one clearance above the water.
    assert geo.neutral_pose()[2] - top_below_tcp - att.span_mm == pytest.approx(
        zone.water_surface_z + rig.arm.air_clearance_mm)
    # Dry: the load cell (the TCP) is one clearance above the water.
    assert geo.dry_pose()[2] == pytest.approx(zone.water_surface_z
                                              + rig.arm.air_clearance_mm)
    assert geo.tcp_offset == [0, 0, pytest.approx(133.35), 0, 0, 142.2]
    # A lifted zero and an offset resting pose.
    assert geo.zero_pose(25.0)[2] == pytest.approx(zero[2] + 25.0)
    rest = geo.rest_pose([5, 6, 7, 10, 20, -30])     # rotations are not applied
    assert np.allclose(rest[:3] - zero[:3], [20, -10, -30]) and np.allclose(rest[3:], zero[3:])


def test_station_line():
    geo = RigGeometry(RigConfig(), SafeZone(), Attachment())
    zero = geo.zero_pose()
    assert geo.on_station_line(zero) and geo.on_station_line(geo.neutral_pose())
    assert geo.on_station_line(geo.rest_pose([0, 0, 0, 0, 0, -70]))
    assert not geo.on_station_line(geo.rest_pose([0, 0, 0, 0, 5, -70]))
    tilted = zero.copy()
    tilted[5] += 3.0
    assert not geo.on_station_line(tilted)
    wrapped = zero.copy()
    wrapped[3] = -180.0                              # the arm reports roll wrapped
    assert geo.on_station_line(wrapped)


def test_air_run_clears_the_water(checker):
    """The in-air run is raised until the lowest point of the motion is clear."""
    geo, att = checker.geo, checker.att
    clearance = checker.arm.air_clearance_mm
    still = checker.air_lift_for(make_case(plunge=-50, yaw=DofMotion(10, 0.5)))
    assert still == pytest.approx(50 + att.span_mm + clearance)
    # Already clear of the water: no lift needed.
    assert checker.air_lift_for(make_case(plunge=att.span_mm + clearance + 5,
                                          yaw=DofMotion(10, 0.5))) == 0.0
    case = make_case(plunge=DofMotion(40, 0.5, mean=-50), roll=DofMotion(15, 0.5))
    lift = checker.air_lift_for(case)
    assert lift > still + 20
    # Verify directly: simulate and find the lowest propulsor point.
    plan = checker.plan(case, lift)
    lowest = np.inf
    q = checker.neutral_joints()
    for tau in np.arange(0, case.t_total, 0.02):
        T = kin.pose_to_matrix(plan.pose(tau))
        q = kin.inverse(T, q, geo.tool)
        lowest = min(lowest, geo.body(q)["propulsor"][0][:, 2].min())
    assert lowest - checker.zone.water_surface_z == pytest.approx(clearance, abs=1.0)


# ---------------------------------------------------------------- propulsor geometry
def test_propulsor_span_matters():
    """A longer propulsor reaches the floor sooner."""
    zone = roomy(z_floor=-500.0)
    small = MotionChecker(RigConfig(), zone, Attachment(span_mm=140))
    big = MotionChecker(RigConfig(), zone, Attachment(span_mm=300))
    case = make_case(plunge=-100, **GENTLE)
    assert small.check_case(case).ok
    assert "floor" in big.check_case(case).summary()


def test_propulsor_chord_matters():
    """Yawed across the flow, a long chord reaches a nearby wall."""
    zone = roomy()
    zone.y_max = zone.station_y + 120.0
    case = make_case(yaw=DofMotion(80, 0.05))
    assert MotionChecker(RigConfig(), zone, Attachment(chord_mm=90)).check_case(case).ok
    result = MotionChecker(RigConfig(), zone, Attachment(chord_mm=300)).check_case(case)
    assert "propulsor would hit the far wall" in result.summary()


def box_in_lab(att):
    """Propulsor box corners at rest, in lab axes relative to the TCP."""
    geo = RigGeometry(RigConfig(), SafeZone(), att)
    return (kin.rpy_to_matrix(geo.rpy) @ geo.box_corners.T).T @ geo.L


def test_propulsor_box_dimensions():
    att = Attachment(top_to_flange_mm=180, span_mm=250, chord_mm=100, thickness_mm=30,
                     flange_axis_from_le_mm=50)
    box = box_in_lab(att)
    # At rest: chord along the flow (x), thickness across (y), span down (z).
    assert (box[:, 0].min(), box[:, 0].max()) == (pytest.approx(-50), pytest.approx(50))
    assert (box[:, 1].min(), box[:, 1].max()) == (pytest.approx(-15), pytest.approx(15))
    # The box starts at the propulsor top (below the TCP at the load cell).
    top = -(180 - att.loadcell_to_flange_mm)
    assert box[:, 2].max() == pytest.approx(top) and box[:, 2].min() == pytest.approx(top - 250)
    # Mounted at quarter chord: the leading edge is 25 mm upstream of the
    # flange axis and the trailing edge 75 mm downstream.
    att.flange_axis_from_le_mm = 25.0
    box = box_in_lab(att)
    assert (box[:, 0].min(), box[:, 0].max()) == (pytest.approx(-25), pytest.approx(75))


def test_rotation_axes_are_measured_from_the_leading_edge_corner():
    att = Attachment()
    geo = RigGeometry(RigConfig(), SafeZone(), att)
    top = -(att.top_to_flange_mm - att.loadcell_to_flange_mm)      # propulsor top, below the TCP
    assert np.allclose(geo.le_corner, [-att.flange_axis_from_le_mm, 0, top])
    # Defaults: all three through the point where the flange axis meets the top.
    a_roll, a_pitch, a_yaw = geo.rotation_axes()
    assert np.allclose(a_roll[1:], [0, top])                       # y, z
    assert np.allclose(a_pitch[[0, 2]], [0, top])                  # x, z
    assert np.allclose(a_yaw[:2], [0, 0])                          # x, y
    # Quarter-chord yaw axis, roll axis 20 mm above the top, pitch axis at mid-span.
    att = Attachment(yaw_axis_x_mm=22.5, yaw_axis_y_mm=3.0, roll_axis_y_mm=-4.0,
                     roll_axis_z_mm=20.0, pitch_axis_x_mm=60.0, pitch_axis_z_mm=-70.0)
    a_roll, a_pitch, a_yaw = RigGeometry(RigConfig(), SafeZone(), att).rotation_axes()
    assert np.allclose(a_yaw[:2], [-45 + 22.5, 3.0])
    assert np.allclose(a_roll[1:], [-4.0, top + 20.0])
    assert np.allclose(a_pitch[[0, 2]], [-45 + 60.0, top - 70.0])


def test_axis_positions_change_what_is_checked():
    """Yawing about the leading edge swings the whole propulsor and sting sideways."""
    zone = roomy()
    zone.y_max = zone.station_y + 115.0
    case = make_case(yaw=DofMotion(60, 0.05))
    centred = MotionChecker(RigConfig(), zone, Attachment())
    assert centred.check_case(case).ok
    forward = MotionChecker(RigConfig(), zone, Attachment(yaw_axis_x_mm=-60.0))
    assert "far wall" in forward.check_case(case).summary()
    # The checker's frame is the one the runner will use.
    assert np.allclose(forward.frame().axes[2][:2], [-105.0, 0.0])


def test_nonsense_settings_are_reported():
    chk = MotionChecker(RigConfig(), SafeZone(), Attachment(top_to_flange_mm=100.0))
    assert "closer to the arm than the load cell" in chk.check_rig()[0]
    chk = MotionChecker(RigConfig(), SafeZone(station_y=100.0), Attachment())
    assert "station is outside" in chk.check_rig()[0]
    chk = MotionChecker(RigConfig(), SafeZone(z_floor=10.0), Attachment())
    assert "not in order" in chk.check_rig()[0]
    chk = MotionChecker(RigConfig(), SafeZone(), Attachment(span_mm=0.0))
    assert "greater than zero" in chk.check_rig()[0]


# ---------------------------------------------------------------- manual moves
def test_go_to_position_check(checker):
    assert checker.check_goto([0, 0, 20, 0, 50, -100]) == []
    assert checker.check_goto([15, -10, 30, 20, -20, -60]) == []
    assert "exceeds" in checker.check_goto([70, 0, 0, 0, 0, -50])[0]
    assert "reach" in checker.check_goto([0, 0, 0, 0, 500, 0])[0]
    assert "too close to the water" in checker.check_goto([0, 0, 0, 0, 0, -300])[0]


def test_rotation_in_place_is_simulated():
    """Rolling swings the tip sideways: caught during the rotation, not the travel."""
    zone = roomy()
    zone.y_max = zone.station_y + 110.0
    chk = MotionChecker(RigConfig(), zone, Attachment())
    assert chk.check_goto([0, 0, 0, 0, 0, -50]) == []
    problem = chk.check_goto([45, 0, 0, 0, 0, -50])[0]
    assert problem.startswith("rotate to the position") and "far wall" in problem


def test_approach_has_two_orders():
    """Under the low ceiling, lifting first fails nearer the arm; going across first works."""
    chk = MotionChecker(RigConfig(), SafeZone(), Attachment())
    geo, zone = chk.geo, chk.zone
    neutral = geo.neutral_pose()
    assert chk.APPROACH_ORDERS == ("lift first", "across first")

    start = geo.zero_pose()
    start[:3] = geo.to_base([0.0, zone.station_y - 100.0, zone.water_surface_z + 30.0])
    q = kin.inverse(kin.pose_to_matrix(start), chk.neutral_joints(), geo.tool)
    lift = chk.check_approach(q, start, "lift first")
    assert lift and "lift to the neutral height" in lift[0] and "ceiling" in lift[0]
    assert chk.check_approach(q, start, "across first") == []

    # The waypoints: one coordinate group changes per move.
    (what1, via), (what2, end) = chk.approach_waypoints(start, "lift first")
    assert np.allclose(via[:2], start[:2]) and via[2] == neutral[2]
    assert np.allclose(end, neutral) and "lift" in what1 and "across" in what2
    (what1, via), (what2, end) = chk.approach_waypoints(start, "across first")
    assert np.allclose(via[:2], neutral[:2]) and via[2] == start[2]
    assert np.allclose(end, neutral) and "across" in what1 and "lift" in what2
    # Starting above the neutral height, "lift first" never goes higher still.
    high = neutral.copy()
    high[:3] += [0.0, -40.0, 15.0]
    assert chk.approach_waypoints(high, "lift first")[0][1][2] == high[2]
    with pytest.raises(ValueError):
        chk.approach_waypoints(start, "sideways")


def test_neutral_position_set_from_the_arm():
    """rig.json -> arm.neutral_joints_deg replaces the default neutral pose."""
    rig, zone, att = RigConfig(), SafeZone(), Attachment()
    default = MotionChecker(rig, zone, att)
    assert not default.geo.neutral_is_taught
    # Teach: the arm upright, 60 mm upstream and 40 mm toward the arm, low.
    frame = default.frame()
    pose = frame.to_pose([0, 0, 0, -60, -40, -30])
    q = kin.inverse(kin.pose_to_matrix(pose), default.neutral_joints(), default.geo.tool)
    rig.arm.neutral_joints_deg = np.degrees(q).round(3).tolist()
    taught = MotionChecker(rig, zone, att)
    geo = taught.geo
    assert geo.neutral_is_taught
    assert np.allclose(geo.neutral_pose(), pose, atol=0.01)
    assert np.allclose(np.degrees(taught.neutral_joints()), np.degrees(q), atol=0.01)
    assert not geo.on_station_line(geo.neutral_pose())
    # Everything is checked from there: the rig, the dry height, a case.
    assert taught.check_rig() == []
    assert geo.dry_pose()[2] == pytest.approx(zone.water_surface_z + rig.arm.air_clearance_mm)
    assert taught.check_case(make_case(**GENTLE)).ok
    # The propulsor is partly in the water there: the user is told.
    assert geo.tip_immersion_at_neutral_mm() > 0
    assert "neutral position you set" in taught.warnings()[0]
    # A taught position that breaks a rule is reported by the same checks.
    bad = frame.to_pose([0, 0, 0, 0, 0, -200])               # arm too close to the water
    q_bad = kin.inverse(kin.pose_to_matrix(bad), q, default.geo.tool)
    rig2 = RigConfig()
    rig2.arm.neutral_joints_deg = np.degrees(q_bad).tolist()
    assert "too close to the water" in MotionChecker(rig2, zone, att).check_rig()[0]


def test_approach_check(checker):
    geo, frame = checker.geo, checker.frame()
    start = geo.rest_pose([0, 0, 0, 0, 0, -50])
    q = kin.inverse(kin.pose_to_matrix(start), checker.neutral_joints(), geo.tool)
    assert checker.check_approach(q, start) == []
    # From a tilted, offset pose: straighten, lift, move across.
    tilted = frame.to_pose([12, 0, 25, 0, 40, -60])
    q = kin.inverse(kin.pose_to_matrix(tilted), q, geo.tool)
    assert checker.check_approach(q, tilted) == []
    far = start.copy()
    far[:3] = geo.to_base([0.0, 900.0, start[2]])     # beyond the far wall
    assert checker.check_approach(q, far) != []


def test_sample_poses_cover_water_and_air(checker):
    poses = checker.sample_poses(make_case(**GENTLE), inertial=True, n=8)
    labels = [label for label, _ in poses]
    assert labels.count("in water") == 9 and labels.count("in air") == 9
    assert labels[0] == "neutral"
