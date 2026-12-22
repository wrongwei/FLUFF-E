"""
Whole series on the simulated rig: the normal path, and every way a series
can end early (stop, E-stop, arm fault, load-cell overload, impossible cases).
Also the manual jobs: zero the load cell, go to a position, return to neutral.
"""

import threading

import numpy as np
import pytest
from scipy.io import loadmat

from fluffe import config as cfg
from fluffe.cases import CaseSheet
from fluffe.datafile import read_txt
from fluffe.hardware.vfd import DisabledPumps
from fluffe.runner import (Control, FlumeRequest, FlumeRunner, MoveRequest, MoveRunner,
                           NeutralRequest, NeutralRunner, SeriesRequest, SeriesRunner,
                           ZeroRequest, ZeroRunner, describe_position)
from fluffe.safety import MotionChecker
from fluffe.zeroing import read_zeros
from conftest import quick_case

# Column positions in the data files.
V, F, DEM, ACT = slice(1, 7), slice(7, 13), slice(13, 19), slice(19, 25)
ROLL, PITCH, YAW, SURGE, SWAY, PLUNGE = range(6)
REST = [0, 0, 0, 0, 0, -50]          # resting DoF values of quick_case()


def moves(env):
    return [call[1] for call in env.rig.arm.log if call[0] == "move_line"]


def calls(env):
    return [call[0] for call in env.rig.arm.log]


def at(env, pose, tol=1.0):
    return np.allclose(env.rig.arm.get_pose()[:3], pose[:3], atol=tol)


def dof_values(env):
    """Where the simulated arm is, as DoF values from the zero position."""
    checker = MotionChecker(cfg.load(cfg.RigConfig, env.config_dir), env.zone,
                            cfg.load(cfg.Attachment, env.config_dir))
    return checker.frame().from_pose(env.rig.arm.get_pose())


def data_of(env, index=0):
    return read_txt(env.out_dir / "series" / env.files()[index])


def on_status(text, action):
    """Event hook: run `action` once, the first time a status contains `text`."""
    fired = []

    def hook(kind, data):
        if kind == "status" and text in data["text"] and not fired:
            fired.append(True)
            action()
    return hook


# ---------------------------------------------------------------- normal path
def test_series_records_every_case(env):
    path = env.sheet([quick_case(), quick_case(sway_amp=10, sway_freq=2, sway_phase=90,
                                               flume_speed_cm_s=30)])
    assert env.run(path) == "completed"
    assert env.flags(path) == [(1, 0), (1, 0)]
    assert env.flags(env.out_dir / "series" / "series.xlsx") == [(1, 0), (1, 0)]
    txt = env.files()
    assert len(txt) == 2 and len(env.files("*.mat")) == 2
    assert txt[0].startswith("series_0001_") and txt[1].startswith("series_0002_")

    # Order of events for the GUI.
    started = env.kinds("case_started")
    assert [(d["index"], d["k"], d["n"]) for d in started] == [(0, 1, 2), (1, 2, 2)]
    statuses = [d["text"] for d in env.kinds("status")]
    for a, b in zip(("Ramping up", "Measuring", "Ramping down", "Saving"),
                    ("Measuring", "Ramping down", "Saving", "Series complete.")):
        assert statuses.index(a) < statuses.index(b)
    finished = env.kinds("finished")[-1]
    assert finished["outcome"] == "completed" and finished["job"] == "series"
    assert "2 case(s) recorded in 0:00:" in finished["message"]
    progress = env.kinds("progress")
    assert progress and progress[-1]["n_cases"] == 2 and progress[-1]["case_k"] == 2

    # Rig left safe: pumps were set per case, then stopped; arm at neutral.
    assert env.rig.pumps.history == [1000, 1500, 0]
    assert at(env, env.geometry().neutral_pose())
    assert not env.rig.arm.servo_mode


def test_case_data_event_feeds_the_displays(env):
    """Time history, phase average and mean loads of the finished case."""
    path = env.sheet([quick_case()])
    assert env.run(path) == "completed"
    d = env.kinds("case_data")[0]
    _, _, data = data_of(env)
    assert d["number"] == 1 and d["inertial"] is False and d["zeroed"] is False
    assert d["wrench"].shape == (1000, 6) and len(d["t"]) == 1000
    assert np.allclose(d["mean"], data[:, F].mean(axis=0), atol=1e-4)
    assert d["phase"].shape == (250,) and d["phase_wrench"].shape == (250, 6)
    assert d["n_periods"] == 2
    # Each phase bin is the mean of that phase over both periods (0.5 s each).
    k = np.arange(1000)
    in_bin_7 = (k % 500) // 2 == 7
    assert np.allclose(d["phase_wrench"][7], data[in_bin_7, F].mean(axis=0), atol=1e-4)


def test_recorded_data_are_on_the_daq_clock(env):
    path = env.sheet([quick_case(sway_amp=10, sway_freq=2, sway_phase=90)])
    assert env.run(path) == "completed"
    header, names, data = data_of(env)
    t = data[:, 0]
    assert len(t) == 1000                                    # 2 periods at 2 Hz, 1 kHz
    assert abs(t[0]) < 0.5e-3 and np.allclose(np.diff(t), 1e-3)
    demand, actual = data[:, DEM], data[:, ACT]
    assert names[13 + YAW] == "yaw_dem_deg" and names[19 + SWAY] == "sway_act_mm"
    assert np.allclose(demand[:, YAW], 3 * np.sin(2 * np.pi * 2 * t), atol=1e-4)
    assert np.allclose(demand[:, SWAY], 10 * np.sin(2 * np.pi * 2 * t + np.pi / 2), atol=1e-4)
    assert np.allclose(demand[:, PLUNGE], -50) and np.allclose(demand[:, ROLL], 0)
    # The simulated arm lags its set-points by ~30 ms; the recorded actual
    # motion must show that lag (and no more), i.e. the two are in sync.
    lags = np.arange(0, 120)
    err = [np.mean((actual[k:, YAW] - demand[:len(t) - k, YAW]) ** 2) for k in lags]
    assert 10 <= lags[int(np.argmin(err))] <= 60
    assert np.abs(actual[:, YAW]).max() == pytest.approx(3.0, abs=0.4)
    assert np.allclose(actual[:, PLUNGE], -50, atol=0.05)
    # Not zeroed: forces are the calibration matrix applied to the voltages.
    cal = env.rig.calibration
    assert np.allclose(data[:, F], cal.wrench(data[:, V]), atol=1e-3)
    text = "\n".join(header)
    for expected in ("pump_setting_hz_x100: 1000", str(path), "sample_rate_hz: 1000",
                     "zero_source: none", "zero_offsets_V: 0.000000",
                     "zero_position: propulsor midway between the walls",
                     "rotation_order: R = Rx(roll) Ry(pitch) Rz(yaw)", "air_lift_mm: 0.000"):
        assert expected in text


def test_static_offsets(env):
    """Mean translations are reached before the run; mean rotations ramp in."""
    path = env.sheet([quick_case(yaw_mean=10, sway_mean=30, plunge_mean=-60)])
    sent = []
    runner = env.runner(path)
    real_servo = env.rig.arm.servo
    env.rig.arm.servo = lambda pose: (sent.append(np.array(pose)), real_servo(pose))[1]
    assert runner.run() == "completed"
    geo = env.geometry()
    rest = geo.rest_pose([0, 0, 0, 0, 30, -60])
    # One travel to the (upright) resting pose, one back to neutral.
    assert np.allclose(moves(env), [rest, geo.neutral_pose()], atol=1e-3)
    # The run starts and ends upright at the resting pose: no step in angle.
    sent = np.array(sent)
    assert np.allclose(sent[0], rest, atol=1e-6) and np.allclose(sent[-1], rest, atol=1e-6)
    assert np.abs(np.diff(sent[:, 5])).max() < 0.5
    _, _, data = data_of(env)
    t = data[:, 0]
    assert np.allclose(data[:, DEM][:, YAW], 10 + 3 * np.sin(2 * np.pi * 2 * t), atol=1e-4)
    assert np.allclose(data[:, DEM][:, SWAY], 30) and np.allclose(data[:, DEM][:, PLUNGE], -60)
    actual = data[:, ACT]
    assert actual[:, YAW].mean() == pytest.approx(10, abs=0.3)
    assert np.allclose(actual[:, SWAY], 30, atol=0.05)
    assert np.allclose(actual[:, PLUNGE], -60, atol=0.05)


def test_rotation_axes_are_used_and_recorded(env):
    """Yaw about an axis at the leading edge: the load cell swings, the DoFs do not."""
    att = cfg.Attachment(yaw_axis_x_mm=0.0, yaw_axis_y_mm=5.0, roll_axis_z_mm=-12.5,
                         pitch_axis_x_mm=30.0)
    cfg.save(att, env.config_dir)
    path = env.sheet([quick_case(yaw_amp=10, yaw_freq=0.5)])
    sent = []
    runner = env.runner(path)
    real_servo = env.rig.arm.servo
    env.rig.arm.servo = lambda pose: (sent.append(np.array(pose)), real_servo(pose))[1]
    assert runner.run() == "completed"
    # The TCP (on the flange axis, 45 mm behind the yaw axis) moves on an arc...
    sent = np.array(sent)
    swing = np.linalg.norm(sent[:, :2] - sent[0, :2], axis=1).max()
    assert swing == pytest.approx(2 * np.hypot(45, 5) * np.sin(np.radians(5)), rel=0.05)
    # ...while the recorded kinematics are pure yaw.
    header, _, data = data_of(env)
    actual = data[:, ACT]
    assert np.abs(actual[:, YAW]).max() == pytest.approx(10, abs=1.0)
    assert np.abs(actual[:, [SURGE, SWAY]]).max() < 0.05
    assert np.allclose(actual[:, PLUNGE], -50, atol=0.05)
    # The axis positions and the propulsor size are in the header of both files.
    text = "\n".join(header)
    for expected in ("rotation_axes: positions from the top corner of the propulsor on its "
                     "leading edge", "roll_axis_y_mm: 0.0", "roll_axis_z_mm: -12.5",
                     "pitch_axis_x_mm: 30.0", "pitch_axis_z_mm: 0.0", "yaw_axis_x_mm: 0.0",
                     "yaw_axis_y_mm: 5.0", "propulsor_span_mm: 140.0",
                     "propulsor_chord_mm: 90.0", "flange_axis_from_le_mm: 45.0",
                     "flange_to_propulsor_top_mm: 160.0"):
        assert expected in text
    m = loadmat(env.out_dir / "series" / env.files("*.mat")[0], squeeze_me=True,
                struct_as_record=False)
    h = m["header"]
    assert (h.yaw_axis_x_mm, h.yaw_axis_y_mm, h.roll_axis_z_mm) == (0.0, 5.0, -12.5)
    assert h.pitch_axis_x_mm == 30.0 and h.propulsor_chord_mm == 90.0
    assert h.flange_axis_from_le_mm == 45.0 and h.flange_to_propulsor_top_mm == 160.0


def test_travel_between_cases_uses_checked_paths(env):
    """On the station line: straight up or down. Anywhere else: via neutral."""
    path = env.sheet([quick_case(), quick_case(plunge_mean=-80),
                      quick_case(sway_mean=40), quick_case(sway_mean=-40)])
    assert env.run(path) == "completed"
    geo = env.geometry()
    n = geo.neutral_pose()
    expected = [geo.rest_pose(REST), geo.rest_pose([0, 0, 0, 0, 0, -80]),   # direct
                n, geo.rest_pose([0, 0, 0, 0, 40, -50]),                     # via neutral
                n, geo.rest_pose([0, 0, 0, 0, -40, -50]), n]
    assert np.allclose(moves(env), expected, atol=1e-3)


def test_inertial_and_dry_options(env):
    path = env.sheet([quick_case(), quick_case()])
    assert env.run(path, include_inertial=True, dry_between_runs=True) == "completed"
    txt = env.files()
    assert len(txt) == 4 and sum("in_" in name for name in txt) == 2
    assert any(name.startswith("series_0002in_") for name in txt)
    in_air = [n for n in env.files("*.mat") if "in_" in n][0]
    m = loadmat(env.out_dir / "series" / in_air, squeeze_me=True, struct_as_record=False)
    assert m["header"].inertial == 1
    # The air run is raised by tip immersion + clearance; kinematics are the same.
    att, clearance = env.geometry().att, env.rig_cfg.arm.air_clearance_mm
    assert float(m["header"].air_lift_mm) == pytest.approx(50 + att.span_mm + clearance)
    assert np.allclose(m["demand"][:, PLUNGE], -50)

    geo = env.geometry()
    z = [round(pose[2], 1) for pose in moves(env)]
    z_rest = round(geo.rest_pose(REST)[2], 1)
    z_air = round(geo.zero_pose(50 + att.span_mm + clearance)[2] - 50, 1)
    # Case 1: down to the resting pose, up for the air run. Case 2: (already
    # up, so it dries where it is) down, up again.
    assert z == [z_rest, z_air, z_rest, z_air]
    statuses = " | ".join(d["text"] for d in env.kinds("status"))
    assert "load cell drying" in statuses and "Inertial run: Measuring" in statuses


def test_dry_option_lifts_the_load_cell_between_cases(env):
    path = env.sheet([quick_case(), quick_case()])
    assert env.run(path, dry_between_runs=True) == "completed"
    geo = env.geometry()
    z = [round(pose[2], 1) for pose in moves(env)]
    z_rest, z_dry = round(geo.rest_pose(REST)[2], 1), round(geo.dry_pose()[2], 1)
    assert z == [z_rest, z_dry, z_rest, round(geo.neutral_pose()[2], 1)]


def test_flume_change_adds_settling_time(env):
    """Extra wait only in the cases that change the flow speed."""
    path = env.sheet([quick_case(flume_speed_cm_s=20), quick_case(flume_speed_cm_s=20),
                      quick_case(flume_speed_cm_s=30)])
    assert env.run(path) == "completed"
    settling = {d["case"] for d in env.kinds("status") if "flume settling" in d["text"]}
    assert settling == {1, 3}
    assert env.rig.pumps.history == [1000, 1500, 0]


def test_flume_already_at_speed_needs_no_settling(env):
    path = env.sheet([quick_case(flume_speed_cm_s=20)])
    runner = env.runner(path)
    env.rig.pumps.setting = 1000                 # someone set it before the series
    assert runner.run() == "completed"
    assert not [d for d in env.kinds("status") if "flume settling" in d["text"]]
    # No change was needed during the series; the flume is stopped at its end.
    assert env.rig.pumps.history == [0]


def test_file_name_addendum(env):
    path = env.sheet([quick_case()])
    assert env.run(path, addendum="run 2") == "completed"
    assert env.files()[0].startswith("series_run-2_0001_")
    assert env.files("*.mat")[0].startswith("series_run-2_0001_")
    assert any("file_name_addendum: run-2" in line for line in data_of(env)[0])


@pytest.mark.parametrize("blank", ["", "   ", "_", " - "])
def test_blank_addendum_leaves_a_single_underscore(env, blank):
    """series_0001_YYMMDD-HHmm: exactly one underscore before the case number."""
    import re
    path = env.sheet([quick_case()])
    assert env.run(path, addendum=blank) == "completed"
    for name in env.files() + env.files("*.mat"):
        assert re.fullmatch(r"series_0001_\d{6}-\d{4}\.(txt|mat)", name), name


def test_sampling_rate_is_set_per_series(env):
    path = env.sheet([quick_case()])
    events = []
    request = SeriesRequest(str(path), str(env.out_dir), wait_s=0.05, simulate=True,
                            config_dir=str(env.config_dir), sim_time_scale=200.0,
                            sample_rate_hz=500.0)
    assert SeriesRunner(request, lambda k, d: events.append((k, d)), Control()).run() \
        == "completed"
    header, _, data = data_of(env)
    assert len(data) == 500 and np.allclose(np.diff(data[:, 0]), 0.002)
    assert any(line == "sample_rate_hz: 500" for line in header)
    # A silly rate is refused before anything is touched.
    request.sample_rate_hz = 0.5
    assert SeriesRunner(request, lambda k, d: events.append((k, d)), Control()).run() == "error"
    assert "sampling rate" in events[-1][1]["message"]


# ---------------------------------------------------------------- zeroing
def test_auto_zero_at_each_immersion(env):
    path = env.sheet([quick_case(), quick_case(plunge_mean=-90), quick_case()])
    runner = env.runner(path, auto_zero=True)
    env.rig.pumps.setting = 1500                 # the flume is running beforehand
    assert runner.run() == "completed"

    # The flume was stopped first and the water given time to settle.
    assert env.rig.pumps.history == [0, 1000, 0]
    statuses = [d["text"] for d in env.kinds("status")]
    assert any("waiting for the water to settle" in s for s in statuses)
    order = [next(i for i, s in enumerate(statuses) if text in s) for text in
             ("Zeroing: stopping the flume", "Zeroing at plunge -50 mm: measuring",
              "Zeroing at plunge -90 mm: measuring", "Ramping up")]
    assert order == sorted(order)

    # One zeros file, one row per immersion, taken at that case's resting pose.
    (zeros_file,) = env.zero_files()
    assert zeros_file.name.startswith("zeros_") and zeros_file.parent.name == "Zeros"
    zeros = read_zeros(zeros_file)
    assert [z.plunge_mm for z in zeros] == [-50.0, -90.0]
    assert not np.allclose(zeros[0].volts, zeros[1].volts, atol=1e-3)
    event = env.kinds("zero")[0]
    assert event["name"] == zeros_file.name and event["plunge"] == [-50.0, -90.0]
    geo = env.geometry()
    assert np.allclose(moves(env)[:2], [geo.rest_pose(REST),
                                        geo.rest_pose([0, 0, 0, 0, 0, -90])], atol=1e-3)

    # Every case uses the zero of its own immersion.
    cal = env.rig.calibration
    for index, zero in ((0, zeros[0]), (1, zeros[1]), (2, zeros[0])):
        header, _, data = data_of(env, index)
        assert np.allclose(data[:, F], cal.wrench(data[:, V] - zero.volts), atol=1e-3)
        assert any(line == f"zero_source: {zeros_file.name}" for line in header)
        assert abs(data[:, F][:, 2].mean()) < 0.01          # static load removed
    assert all(d["zeroed"] for d in env.kinds("case_data"))


def test_auto_zero_skips_the_wait_when_the_flume_is_stopped(env):
    path = env.sheet([quick_case(flume_speed_cm_s=0)])
    assert env.run(path, auto_zero=True) == "completed"
    statuses = [d["text"] for d in env.kinds("status")]
    assert not any("water to settle" in s for s in statuses)
    assert env.rig.pumps.history == []           # nothing to stop, nothing started
    assert len(env.zero_files()) == 1


def test_manual_zero_is_applied_to_the_series(env):
    path = env.sheet([quick_case()])
    zero = [0.1, -0.2, 0.3, 0.05, -0.05, 0.0]
    assert env.run(path, zero_volts=zero, zero_source="zeros_261222_0900.txt") == "completed"
    header, _, data = data_of(env)
    cal = env.rig.calibration
    assert np.allclose(data[:, F], cal.wrench(data[:, V] - np.array(zero)), atol=1e-3)
    assert any(line == "zero_source: zeros_261222_0900.txt" for line in header)
    assert env.zero_files() == []                # no auto zero was asked for


def test_stop_during_auto_zero(env):
    path = env.sheet([quick_case()])
    hook = on_status("measuring", lambda: env.control.stop.set())
    assert env.run(path, auto_zero=True, on_event=hook) == "stopped"
    assert env.zero_files() == [] and env.files() == []
    assert at(env, env.geometry().neutral_pose())


def test_zero_button_reads_only_the_daq(env):
    env.new_rig()
    load = np.array([0.5, -1.0, 12.0, 0.02, -0.04, 0.01])
    env.rig.daq.source = lambda: load
    request = ZeroRequest(str(env.out_dir), simulate=True, config_dir=str(env.config_dir))
    assert env.job(ZeroRunner, request).run() == "completed"
    (zeros_file,) = env.zero_files()
    (zero,) = read_zeros(zeros_file)
    assert zero.plunge_mm is None                # the arm was not positioned
    assert np.allclose(env.rig.calibration.wrench(zero.volts), load, atol=0.005)
    event = env.kinds("zero")[0]
    assert event["name"] == zeros_file.name and np.allclose(event["volts"][0], zero.volts)
    finished = env.kinds("finished")[-1]
    assert finished["job"] == "zero" and zeros_file.name in finished["message"]
    # The arm and the pumps were never contacted.
    assert not env.rig.arm.connected and env.rig.arm.log == []
    assert env.rig.pumps.history == []


def test_zero_button_can_be_cancelled(env):
    env.rig_cfg.daq.zero_duration_s = 5.0
    cfg.save(env.rig_cfg, env.config_dir)
    request = ZeroRequest(str(env.out_dir), simulate=True, config_dir=str(env.config_dir))
    job = env.job(ZeroRunner, request, on_event=on_status(
        "Zeroing the load cell", lambda: env.control.stop.set()))
    assert job.run() == "stopped"
    assert env.zero_files() == [] and env.kinds("zero") == []


# ---------------------------------------------------------------- pre-check
def test_impossible_cases_are_flagged_and_skipped(env):
    path = env.sheet([quick_case(), quick_case(sway_amp=700, sway_freq=0.5),
                      quick_case(yaw_amp="oops"), quick_case()])
    assert env.run(path, answers=True) == "completed"
    assert env.questions == ["Problem cases"]
    assert env.flags(path) == [(1, 0), (0, 1), (0, 1), (1, 0)]
    assert [n[:11] for n in env.files()] == ["series_0001", "series_0004"]
    warnings = [d for d in env.kinds("log") if d["level"] == "warning"]
    assert any(d["case"] == 2 and "Not possible" in d["message"] for d in warnings)


def test_user_can_cancel_when_cases_are_impossible(env):
    path = env.sheet([quick_case(), quick_case(sway_amp=700, sway_freq=0.5)])
    assert env.run(path, answers=False) == "cancelled"
    assert env.flags(path) == [(0, 0), (0, 1)]
    assert env.files() == [] and moves(env) == []           # nothing moved
    assert env.rig.pumps.history == []


def test_controller_veto_marks_case_infeasible(env):
    path = env.sheet([quick_case()])
    runner = env.runner(path)
    env.rig.arm.controller_reachable = lambda pose: False
    assert runner.run() == "error"
    assert env.flags(path) == [(0, 1)]
    assert moves(env) == []


def test_real_hardware_refused_until_safe_zone_confirmed(env):
    path = env.sheet([quick_case()])
    runner = env.runner(path)
    runner.req.simulate = False
    assert runner.run() == "error"
    assert "safe zone" in env.kinds("finished")[-1]["message"].lower()
    assert not env.rig.arm.connected and moves(env) == []


def test_model_mismatch_stops_before_moving(env):
    """If the controller's TCP differs from this code's arm model, do nothing."""
    path = env.sheet([quick_case()])
    runner = env.runner(path)
    env.rig.arm._pose[0] += 30.0                 # arm is not where the model says
    env.rig.arm.get_joints = lambda: np.array(cfg.RigConfig().arm.seed_joints_deg)
    assert runner.run() == "error"
    assert "does not match the controller" in env.kinds("finished")[-1]["message"]
    assert moves(env) == []


def test_low_ceiling_warning_reaches_the_log(env):
    """Under the real ceiling a long propulsor cannot be lifted clear: say so."""
    cfg.save(cfg.SafeZone(), env.config_dir)
    cfg.save(cfg.Attachment(span_mm=300.0), env.config_dir)
    env.zone = cfg.SafeZone()
    path = env.sheet([quick_case()])
    assert env.run(path) == "completed"
    warnings = [d["message"] for d in env.kinds("log") if d["level"] == "warning"]
    assert any("ceiling" in m and "under water" in m for m in warnings)
    assert at(env, env.geometry().neutral_pose())
    # In-air runs are then impossible, and reported as such.
    assert env.run(path, mode="overwrite", include_inertial=True) == "error"
    assert env.flags(path) == [(0, 1)]


# ---------------------------------------------------------------- resuming
def test_append_resumes_and_overwrite_restarts(env):
    path = env.sheet([quick_case(), quick_case()])
    stop_after_first = lambda kind, d: kind == "case_finished" and env.control.stop.set()
    assert env.run(path, on_event=stop_after_first) == "stopped"
    assert env.flags(path) == [(1, 0), (0, 0)]
    first = env.files()

    assert env.run(path, mode="append") == "completed"
    assert env.flags(path) == [(1, 0), (1, 0)]
    assert env.files()[0] == first[0] and len(env.files()) == 2
    assert [d["index"] for d in env.kinds("case_started")] == [1]

    assert env.run(path, mode="overwrite") == "completed"
    assert [d["index"] for d in env.kinds("case_started")] == [0, 1]
    assert len(env.files()) == 2


def test_nothing_to_do(env):
    path = env.sheet([quick_case(isDone=1)])
    assert env.run(path) == "completed"
    assert moves(env) == [] and env.files() == []


# ---------------------------------------------------------------- stopping
def test_stop_fades_out_and_returns_to_neutral(env):
    path = env.sheet([quick_case(n_periods=20, yaw_mean=5), quick_case()])
    sent = []
    runner = env.runner(path, on_event=on_status("Measuring", lambda: env.control.stop.set()))
    real_servo = env.rig.arm.servo
    env.rig.arm.servo = lambda pose: (sent.append(np.array(pose)), real_servo(pose))[1]
    assert runner.run() == "stopped"

    assert env.flags(path) == [(0, 0), (0, 0)] and env.files() == []
    assert [d["index"] for d in env.kinds("case_started")] == [0]     # series ended
    assert at(env, env.geometry().neutral_pose())
    assert env.rig.pumps.history[-1] == 0
    # The motion faded out: the last set-point is the upright resting pose
    # (the mean yaw has gone too) and no two consecutive set-points are far
    # apart (3 deg at 2 Hz, 200 Hz -> < 0.3 deg).
    sent = np.array(sent)
    assert np.allclose(sent[-1], env.geometry().rest_pose(REST), atol=1e-6)
    assert np.abs(np.diff(sent[:, 5])).max() < 0.3
    assert len(sent) < 0.5 * 200 * 12            # nowhere near the full 12 s run


def test_stop_during_a_wait(env):
    path = env.sheet([quick_case()])
    hook = on_status("Waiting", lambda: env.control.stop.set())
    assert env.run(path, wait_s=5.0, on_event=hook) == "stopped"
    assert env.rig.arm.servo_count == 0 and at(env, env.geometry().neutral_pose())


def test_estop_halts_everything_at_once(env):
    path = env.sheet([quick_case(n_periods=20)])
    hook = on_status("Measuring", lambda: env.control.estop.set())
    assert env.run(path, on_event=hook) == "estop"
    arm = env.rig.arm
    assert arm.estopped
    log = calls(env)
    # Nothing was commanded after the emergency stop: no return to neutral.
    after = log[log.index("emergency_stop") + 1:]
    assert "move_line" not in after and "enter_servo" not in after
    assert not at(env, env.geometry().neutral_pose())
    assert env.flags(path) == [(0, 2)] and env.files() == []
    # The flume was stopped too (once), and the log says so.
    assert env.rig.pumps.history == [1000, 0]
    assert any("Flume stopped (emergency stop)" in d["message"] for d in env.kinds("log"))


def test_estop_stops_the_flume_even_if_the_series_did_not_start_it(env):
    path = env.sheet([quick_case(n_periods=20)])
    hook = on_status("Measuring", lambda: env.control.estop.set())
    runner = env.runner(path, on_event=hook)
    env.rig.pumps.setting = 1000                 # already running at the case's speed
    assert runner.run() == "estop"
    assert env.rig.pumps.history == [0] and env.rig.pumps.setting == 0


def test_flume_always_stops_when_a_series_ends(env):
    """Finished, stopped or failed: once the hardware was reached, the flume is stopped."""
    assert not hasattr(SeriesRequest("s.xlsx", "out"), "stop_pumps_at_end")   # no option
    path = env.sheet([quick_case(n_periods=20)])
    # Stopped by the user.
    hook = on_status("Measuring", lambda: env.control.stop.set())
    assert env.run(path, on_event=hook) == "stopped"
    assert env.rig.pumps.history == [1000, 0] and env.rig.pumps.setting == 0
    assert "Flume stopped." in [d["message"] for d in env.kinds("log")]
    # A fatal error during a run (arm fault).
    runner = env.runner(path, mode="overwrite")
    env.rig.arm.fault_at_servo_count = 150
    assert runner.run() == "error"
    assert env.rig.pumps.history == [1000, 0]
    # A fatal error before any case, with the flume left running beforehand.
    runner = env.runner(path, mode="overwrite")
    env.rig.pumps.setting = 1500
    env.rig.arm.controller_reachable = lambda pose: False    # no case can be run
    assert runner.run() == "error"
    assert env.rig.pumps.history == [0]
    # Cancelled at the "problem cases" question: also the end of the series.
    two = env.sheet([quick_case(), quick_case(sway_amp=700, sway_freq=0.5)], "two.xlsx")
    runner = env.runner(two, answers=False)
    env.rig.pumps.setting = 1500
    assert runner.run() == "cancelled"
    assert env.rig.pumps.history == [0]


def test_flume_is_left_alone_if_the_hardware_was_never_reached(env):
    """A series refused before connecting (here: unconfirmed safe zone) touches nothing."""
    path = env.sheet([quick_case()])
    runner = env.runner(path)
    runner.req.simulate = False
    env.rig.pumps.setting = 1500
    assert runner.run() == "error"
    assert env.rig.pumps.history == [] and env.rig.pumps.setting == 1500


# ---------------------------------------------------------------- faults
def test_collision_flags_error_recovers_and_ends_series(env):
    path = env.sheet([quick_case(), quick_case()])
    runner = env.runner(path)
    env.rig.arm.fault_at_servo_count = 150       # mid ramp-up of case 1
    assert runner.run() == "error"

    assert env.flags(path) == [(0, 2), (0, 0)]   # error 2; case 2 never started
    assert env.files() == []
    assert [d["index"] for d in env.kinds("case_started")] == [0]
    errors = [d["message"] for d in env.kinds("log") if d["level"] == "error"]
    assert any("C31" in m and "Collision" in m for m in errors)
    log = calls(env)
    # Recovery: clear the fault, then lift slowly back to neutral.
    after = log[log.index("clear_fault") + 1:]
    assert "move_line" in after
    assert at(env, env.geometry().neutral_pose())
    assert np.abs(dof_values(env)[:3]).max() < 0.3           # upright again
    assert env.rig.pumps.history[-1] == 0


def test_no_auto_recovery_when_disabled(env):
    env.rig_cfg.arm.auto_recover_after_error = False
    cfg.save(env.rig_cfg, env.config_dir)
    path = env.sheet([quick_case()])
    runner = env.runner(path)
    env.rig.arm.fault_at_servo_count = 150
    assert runner.run() == "error"
    assert "clear_fault" not in calls(env)
    assert not at(env, env.geometry().neutral_pose())        # left where it stopped
    assert env.flags(path) == [(0, 2)]


def test_load_cell_overload_stops_gently(env):
    path = env.sheet([quick_case(n_periods=20)])
    runner = env.runner(path)
    daq = env.rig.daq
    normal = daq.source
    state = {"overload": False}
    daq.source = lambda: normal() + (np.array([0, 0, 0, 1.95, 0, 0]) if state["overload"]
                                     else 0)
    runner._emit = (lambda emit: lambda kind, data: (
        emit(kind, data),
        state.update(overload=state["overload"] or (kind == "status"
                                                    and "Measuring" in data["text"]))
    ))(runner._emit)
    assert runner.run() == "error"
    assert env.flags(path) == [(0, 2)]
    message = env.kinds("finished")[-1]["message"]
    assert "load cell near its rated range" in message
    assert env.rig.arm.fault() is None and at(env, env.geometry().neutral_pose())


def test_pump_failure_is_a_runtime_error(env):
    from fluffe.hardware.base import PumpError
    path = env.sheet([quick_case()])
    runner = env.runner(path)

    def broken(setting):
        raise PumpError("drive offline")
    env.rig.pumps.set_setting = broken
    assert runner.run() == "error"
    assert env.flags(path) == [(0, 2)]
    assert env.rig.arm.servo_count == 0


def test_unreachable_pump_drives_stop_the_series_before_it_moves(env):
    from fluffe.hardware.base import PumpError
    path = env.sheet([quick_case()])
    runner = env.runner(path)

    def offline():
        raise PumpError("could not open pump drive on COM3")
    env.rig.pumps.get_settings = offline
    assert runner.run() == "error"
    assert "COM3" in env.kinds("finished")[-1]["message"]
    assert moves(env) == [] and env.flags(path) == [(0, 0)]


def test_bad_spreadsheets_are_refused(env):
    sheet = CaseSheet(headers=["yaw_amp_deg", "yaw_freq_hz"], rows=[[5, 1]])
    path = sheet.save(env.tmp / "series.xlsx")
    assert env.run(path) == "error"
    assert "no column for" in env.kinds("finished")[-1]["message"]
    # A spreadsheet from the first version of the program (other DoF names).
    old = CaseSheet(headers=["pitch_amp_deg", "pitch_freq_hz", "heave_amp_mm",
                             "n_periods", "n_startup", "depth_mm", "flume_speed_cm_s"],
                    rows=[[5, 1, 0, 4, 2, 150, 20]])
    path = old.save(env.tmp / "old.xlsx")
    assert env.run(path) == "error"
    message = env.kinds("finished")[-1]["message"]
    assert "old degree-of-freedom names" in message and "plunge_mean_mm" in message
    assert not env.rig.arm.connected


# ---------------------------------------------------------------- manual moves
def move(env, target, **kwargs):
    request = MoveRequest(target, simulate=True, config_dir=str(env.config_dir))
    return env.job(MoveRunner, request, **kwargs)


def test_go_to_position(env):
    target = [10, 0, 20, 0, 40, -60]
    assert move(env, target).run() == "completed"
    assert np.allclose(dof_values(env), target, atol=0.05)
    geo = env.geometry()
    # Already at neutral, so no question; one straight move with the
    # propulsor upright, then the rotation in place as streamed set-points.
    assert env.questions == []
    assert np.allclose(moves(env), [geo.rest_pose([0, 0, 0, 0, 40, -60])], atol=1e-3)
    log = calls(env)
    assert log.index("move_line") < log.index("enter_servo") < log.index("exit_servo")
    finished = env.kinds("finished")[-1]
    assert finished["job"] == "move"
    assert finished["message"] == "The arm is at roll 10 deg, yaw 20 deg, sway 40 mm, plunge -60 mm."
    assert not env.rig.arm.servo_mode and env.rig.pumps.history == []
    assert describe_position([0] * 6) == "the zero position"


def test_rotation_is_slow_and_smooth(env):
    env.rig_cfg.arm.transit_speed_deg_s = 20.0
    cfg.save(env.rig_cfg, env.config_dir)
    sent, stamps = [], []
    job = move(env, [0, 0, 30, 0, 0, -50])
    real_servo = env.rig.arm.servo
    import time
    env.rig.arm.servo = lambda pose: (sent.append(pose[5]), stamps.append(time.perf_counter()),
                                      real_servo(pose))[1]
    assert job.run() == "completed"
    yaw = np.array(sent) - sent[0]
    assert yaw[0] == 0.0 and yaw[-1] == pytest.approx(30.0)
    assert np.all(np.diff(yaw) >= -1e-9)                     # never backs up
    duration = stamps[-1] - stamps[0]
    assert duration == pytest.approx(1.875 * 30.0 / 20.0, abs=0.3)
    assert np.abs(np.diff(yaw)).max() < 20.0 / 200.0 * 2.0   # peak ~20 deg/s at 200 Hz


def test_return_to_neutral_from_a_tilted_position(env):
    assert move(env, [12, 0, 25, 0, 40, -60]).run() == "completed"
    env.rig.arm.log.clear()
    assert move(env, None).run() == "completed"
    assert env.questions == ["Move to neutral"]              # asked before moving
    assert at(env, env.geometry().neutral_pose())
    assert np.abs(dof_values(env)[:3]).max() < 0.05
    statuses = [d["text"] for d in env.kinds("status")]
    order = [statuses.index(s) for s in ("Straightening up", "Lift to the neutral height",
                                         "Move across to the neutral pose")]
    assert order == sorted(order)
    # Straighten (set-points), then lift, then across.
    log = calls(env)
    assert log.index("exit_servo") < log.index("move_line") and log.count("move_line") == 2
    assert env.kinds("finished")[-1]["message"] == "The arm is at the neutral pose."


def test_declining_the_question_moves_nothing(env):
    assert move(env, [0, 0, 0, 0, 30, -60]).run() == "completed"
    env.rig.arm.log.clear()
    assert move(env, None, answers=False).run() == "error"
    assert "Cancelled before moving" in env.kinds("finished")[-1]["message"]
    assert "move_line" not in calls(env) and "enter_servo" not in calls(env)


def test_unsafe_position_is_refused_without_moving(env):
    for target, reason in (([0, 0, 0, 0, 500, 0], "reach"),
                           ([75, 0, 0, 0, 0, -50], "exceeds"),
                           ([0, 0, 0, 0, 0, -300], "too close to the water"),
                           ([0, 0, 0, 0, -280, -50], "near wall")):
        assert move(env, target, rig="new").run() == "error"
        message = env.kinds("finished")[-1]["message"]
        assert reason in message and "Nothing was moved" in message
        assert "move_line" not in calls(env) and "enter_servo" not in calls(env)
    assert move(env, [1, 2, 3], rig="new").run() == "error"   # not six numbers


def test_stop_halts_a_manual_move_where_it_is(env):
    job = move(env, [0, 0, 0, 0, 0, -100])
    env.rig.arm.time_scale = 5.0                 # slow enough to interrupt
    hook = on_status("Moving to plunge -100 mm",
                     lambda: threading.Timer(0.3, env.control.stop.set).start())
    job._emit = (lambda emit: lambda kind, data: (emit(kind, data), hook(kind, data)))(job._emit)
    assert job.run() == "stopped"
    assert "halt" in calls(env)
    geo = env.geometry()
    assert not at(env, geo.neutral_pose()) and not at(env, geo.rest_pose([0, 0, 0, 0, 0, -100]))
    assert "halted where it is" in env.kinds("finished")[-1]["message"]


def test_stop_during_the_rotation_decelerates_and_holds(env):
    env.rig_cfg.arm.transit_speed_deg_s = 10.0
    cfg.save(env.rig_cfg, env.config_dir)
    job = move(env, [0, 0, 40, 0, 0, -50],
               on_event=on_status("Rotating", lambda: threading.Timer(
                   0.4, env.control.stop.set).start()))
    sent = []
    real_servo = env.rig.arm.servo
    env.rig.arm.servo = lambda pose: (sent.append(pose[5]), real_servo(pose))[1]
    assert job.run() == "stopped"
    yaw = np.array(sent) - sent[0]
    assert 0.0 < yaw[-1] < 20.0                  # stopped part-way
    assert np.abs(np.diff(yaw)).max() < 0.2      # no jump
    assert abs(yaw[-1] - yaw[-2]) < 1e-3         # came to rest before holding
    assert dof_values(env)[YAW] == pytest.approx(yaw[-1], abs=0.3)
    assert not env.rig.arm.servo_mode


def test_estop_during_a_manual_move(env):
    job = move(env, [0, 0, 0, 0, 0, -100])
    env.rig.arm.time_scale = 5.0
    hook = on_status("Moving to plunge -100 mm", lambda: env.control.estop.set())
    job._emit = (lambda emit: lambda kind, data: (emit(kind, data), hook(kind, data)))(job._emit)
    env.rig.pumps.setting = 2000                 # flume running during the move
    assert job.run() == "estop"
    assert env.rig.arm.estopped
    log = calls(env)
    assert "move_line" not in log[log.index("emergency_stop") + 1:]
    assert env.rig.pumps.history == [0]          # the flume was stopped as well


def test_manual_move_needs_a_confirmed_safe_zone_on_real_hardware(env):
    job = move(env, [0, 0, 0, 0, 0, -50])
    job.req.simulate = False
    assert job.run() == "error"
    assert "safe zone" in env.kinds("finished")[-1]["message"].lower()
    assert not env.rig.arm.connected and calls(env) == []


# ---------------------------------------------------------------- flume by hand
def flume(env, hz, **kwargs):
    request = FlumeRequest(hz, simulate=True, config_dir=str(env.config_dir))
    return env.job(FlumeRunner, request, **kwargs)


def test_set_flume_speed_by_motor_frequency(env):
    assert flume(env, 25.0).run() == "completed"
    assert env.rig.pumps.history == [2500]       # Hz x 100, to every drive
    event = env.kinds("flume")[0]
    assert event == {"motor_hz": 25.0, "setting": 2500, "speed_cm_s": 50.0}
    finished = env.kinds("finished")[-1]
    assert finished["job"] == "flume"
    assert finished["message"] == "Flume set to 25 Hz (pump setting 2500, about 50 cm/s)."
    # Only the pump drives were contacted.
    assert not env.rig.arm.connected and env.rig.arm.log == []
    assert flume(env, 0.0).run() == "completed"
    assert env.rig.pumps.history == [2500, 0]
    assert env.kinds("finished")[-1]["message"] == "Flume stopped (0 Hz)."


@pytest.mark.parametrize("hz", [-1.0, 50.5, float("nan")])
def test_flume_speed_out_of_range_is_refused(env, hz):
    assert flume(env, hz).run() == "error"
    assert "between 0 and 50 Hz" in env.kinds("finished")[-1]["message"]
    assert env.rig.pumps.history == []


def test_flume_button_reports_failures(env):
    from fluffe.hardware.base import PumpError
    job = flume(env, 10.0)
    env.rig.pumps.get_settings = lambda: [1000, 0]           # one drive did not follow
    assert job.run() == "error"
    assert "drives report [1000, 0]" in env.kinds("finished")[-1]["message"]

    def offline(setting):
        raise PumpError("could not open pump drive on COM4")
    job = flume(env, 10.0, rig="new")
    env.rig.pumps.set_setting = offline
    assert job.run() == "error" and "COM4" in env.kinds("finished")[-1]["message"]

    job = flume(env, 10.0, rig="new")
    env.rig.pumps = DisabledPumps()                          # switched off in rig.json
    assert job.run() == "error"
    assert "switched off" in env.kinds("finished")[-1]["message"]


def test_estop_while_setting_the_flume_stops_it(env):
    job = flume(env, 30.0)
    env.rig.pumps.setting = 1500
    env.control.estop.set()
    assert job.run() == "estop"
    assert env.rig.pumps.history == [0]


def test_estop_during_a_zero_stops_the_flume(env):
    env.rig_cfg.daq.zero_duration_s = 5.0
    cfg.save(env.rig_cfg, env.config_dir)
    request = ZeroRequest(str(env.out_dir), simulate=True, config_dir=str(env.config_dir))
    job = env.job(ZeroRunner, request, on_event=on_status(
        "Zeroing the load cell", lambda: env.control.estop.set()))
    env.rig.pumps.setting = 1500
    assert job.run() == "estop"
    assert env.rig.pumps.history == [0] and env.zero_files() == []


# ---------------------------------------------------------------- neutral position
def use_real_ceiling(env):
    env.zone = cfg.SafeZone()
    cfg.save(env.zone, env.config_dir)


def place_arm(env, values):
    """Put the simulated arm (upright or not) at the given DoF values, as if jogged there."""
    env.new_rig()
    checker = MotionChecker(cfg.load(cfg.RigConfig, env.config_dir), env.zone,
                            cfg.load(cfg.Attachment, env.config_dir))
    env.rig.arm._pose = checker.frame().to_pose(values)
    env.rig.arm._target = env.rig.arm._pose.copy()


def test_approach_goes_across_first_when_lifting_first_is_not_possible(env):
    """Under the real ceiling, from nearer the arm: across at the present height, then up."""
    use_real_ceiling(env)
    place_arm(env, [0, 0, 0, 0, -100, 30])
    start = env.rig.arm.get_pose()
    assert move(env, None).run() == "completed"
    geo = env.geometry()
    neutral = geo.neutral_pose()
    beside = neutral.copy()
    beside[2] = start[2]
    assert np.allclose(moves(env), [beside, neutral], atol=1e-3)
    statuses = [d["text"] for d in env.kinds("status")]
    assert statuses.index("Move across at the present height") \
        < statuses.index("Lift to the neutral pose")
    assert at(env, neutral)
    # From straight below the neutral pose the usual order is used.
    place_arm(env, [0, 0, 0, 0, 0, -40])
    assert move(env, None).run() == "completed"
    assert "Lift to the neutral height" in [d["text"] for d in env.kinds("status")]


def test_impossible_approach_explains_itself(env):
    """The message says where the arm is, where neutral is, and what failed each way."""
    use_real_ceiling(env)
    place_arm(env, [0, 0, 0, 0, -100, 30])
    env.rig.arm._pose[2] += 260.0                # far too high for this ceiling
    assert move(env, None).run() == "error"
    message = env.kinds("finished")[-1]["message"]
    for expected in ("load cell at x 0, y 433, z ", "to the neutral position (x 0, y 533, z ",
                     "Lift first: ", "Across first: ", "ceiling", "'Neutral position...'"):
        assert expected in message
    assert "move_line" not in calls(env) and "enter_servo" not in calls(env)


def teach(env, **kwargs):
    request = NeutralRequest(simulate=True, config_dir=str(env.config_dir))
    return env.job(NeutralRunner, request, **kwargs)


def test_neutral_position_can_be_set_to_where_the_arm_is(env):
    place_arm(env, [0, 0, 0, -60, -40, -30])
    here = env.rig.arm.get_pose()
    assert cfg.load(cfg.RigConfig, env.config_dir).arm.neutral_joints_deg is None
    assert teach(env).run() == "completed"
    # Nothing moved; the posture is now in rig.json.
    assert "move_line" not in calls(env) and "enter_servo" not in calls(env)
    saved = cfg.load(cfg.RigConfig, env.config_dir)
    assert np.allclose(saved.arm.neutral_joints_deg, env.rig.arm.get_joints(), atol=0.01)
    geo = env.geometry()
    assert geo.neutral_is_taught and np.allclose(geo.neutral_pose()[:3], here[:3], atol=0.05)
    event = env.kinds("neutral")[0]
    assert np.allclose(event["lab_xyz"], geo.to_lab(here[:3]), atol=0.05) and event["tip_mm"] < 0
    finished = env.kinds("finished")[-1]
    assert finished["job"] == "neutral"
    assert finished["message"].startswith(
        "Neutral position set to where the arm is now: load cell at x -60, y 493, z ")
    assert "UNDER water" in finished["message"]
    # Other settings in rig.json survive (the test config's quick rotation speed).
    assert saved.arm.transit_speed_deg_s == 60.0

    # A series now starts from there without any approach move, and returns there.
    path = env.sheet([quick_case()])
    runner = env.job(SeriesRunner, SeriesRequest(
        str(path), str(env.out_dir), wait_s=0.05, simulate=True,
        config_dir=str(env.config_dir)))
    env.rig.arm.log.clear()
    assert runner.run() == "completed"
    assert env.questions == []                   # already at neutral: nothing to ask
    assert np.allclose(moves(env), [geo.rest_pose(REST), geo.neutral_pose()], atol=1e-3)
    assert at(env, here)
    warnings = [d["message"] for d in env.kinds("log") if d["level"] == "warning"]
    assert any("neutral position you set" in m for m in warnings)


def test_neutral_position_is_refused_if_unsafe_or_tilted(env):
    use_real_ceiling(env)
    before = (env.config_dir / "rig.json").read_text()
    # Tilted: the neutral position must be upright.
    place_arm(env, [0, 0, 12, 0, 0, -40])
    assert teach(env).run() == "error"
    message = env.kinds("finished")[-1]["message"]
    assert "not upright" in message and "12.0 deg" in message
    # Upright, but the arm is too close to the water there.
    place_arm(env, [0, 0, 0, 0, 0, -200])
    assert teach(env).run() == "error"
    message = env.kinds("finished")[-1]["message"]
    assert "cannot be the neutral position" in message and "too close to the water" in message
    assert "pads the arm links by 65 mm" in message and "5 mm from the ceiling" in message
    # Outside the test section.
    place_arm(env, [0, 0, 0, 0, -290, -40])
    assert teach(env).run() == "error"
    assert "near wall" in env.kinds("finished")[-1]["message"]
    # Nothing was written by any of them.
    assert (env.config_dir / "rig.json").read_text() == before
    # Real hardware: only with a confirmed safe zone, as for every arm job.
    job = teach(env)
    job.req.simulate = False
    env.zone.confirmed = False
    cfg.save(env.zone, env.config_dir)
    assert job.run() == "error" and "safe zone" in env.kinds("finished")[-1]["message"].lower()
