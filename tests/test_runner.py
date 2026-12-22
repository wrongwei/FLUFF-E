"""
Whole series on the simulated rig: the normal path, and every way a series
can end early (stop, E-stop, arm fault, load-cell overload, impossible cases).
"""

import numpy as np
import pytest
from scipy.io import loadmat

from fluffe import config as cfg
from fluffe.datafile import read_txt
from conftest import quick_case


def moves(env):
    return [call[1] for call in env.rig.arm.log if call[0] == "move_line"]


def at(env, pose):
    return np.allclose(env.rig.arm.get_pose()[:3], pose[:3], atol=1.0)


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
    path = env.sheet([quick_case(), quick_case(heave_amp=10, heave_freq=2, heave_phase=90,
                                               flume_speed_cm_s=30)])
    assert env.run(path) == "completed"
    assert env.flags(path) == [(1, 0), (1, 0)]
    assert env.flags(env.out_dir / "series" / "series.xlsx") == [(1, 0), (1, 0)]
    txt = env.files("*.txt")
    assert len(txt) == 2 and len(env.files("*.mat")) == 2
    assert txt[0].startswith("series_0001_") and txt[1].startswith("series_0002_")

    # Order of events for the GUI.
    assert [d["index"] for d in env.kinds("case_started")] == [0, 1]
    statuses = [d["text"] for d in env.kinds("status")]
    for a, b in zip(("Ramping up", "Measuring", "Ramping down", "Saving"),
                    ("Measuring", "Ramping down", "Saving", "Series complete.")):
        assert statuses.index(a) < statuses.index(b)
    assert env.kinds("finished")[-1]["outcome"] == "completed"
    assert env.kinds("progress") and env.kinds("case_data")[0]["wrench"].shape[1] == 6

    # Rig left safe: pumps were set per case, then stopped; arm at neutral.
    assert env.rig.pumps.history == [1000, 1500, 0]
    assert at(env, env.geometry().neutral_pose())
    assert not env.rig.arm.servo_mode


def test_recorded_data_are_on_the_daq_clock(env):
    path = env.sheet([quick_case(heave_amp=10, heave_freq=2, heave_phase=90)])
    assert env.run(path) == "completed"
    header, names, data = read_txt(env.out_dir / "series" / env.files()[0])
    t = data[:, 0]
    assert len(t) == 1000                                    # 2 periods at 2 Hz, 1 kHz
    assert abs(t[0]) < 0.5e-3 and np.allclose(np.diff(t), 1e-3)
    demand, actual = data[:, 13:19], data[:, 19:25]
    assert np.allclose(demand[:, 0], 3 * np.sin(2 * np.pi * 2 * t), atol=1e-4)
    assert np.allclose(demand[:, 4], 10 * np.sin(2 * np.pi * 2 * t + np.pi / 2), atol=1e-4)
    # The simulated arm lags its set-points by ~30 ms; the recorded actual
    # motion must show that lag (and no more), i.e. the two are in sync.
    lags = np.arange(0, 120)
    err = [np.mean((actual[k:, 0] - demand[:len(t) - k, 0]) ** 2) for k in lags]
    assert 10 <= lags[int(np.argmin(err))] <= 60
    assert np.abs(actual[:, 0]).max() == pytest.approx(3.0, abs=0.4)
    # Forces are the calibration matrix applied to the voltages.
    cal = env.rig.calibration
    assert np.allclose(data[:, 7:13], cal.wrench(data[:, 1:7]), atol=1e-3)
    assert any("pump_setting_hz_x100: 1000" in line for line in header)
    assert any(str(path) in line for line in header)


def test_inertial_and_dry_options(env):
    path = env.sheet([quick_case(), quick_case()])
    assert env.run(path, include_inertial=True, dry_between_runs=True) == "completed"
    txt = env.files()
    assert len(txt) == 4 and sum("in_" in name for name in txt) == 2
    assert any(name.startswith("series_0002in_") for name in txt)
    m = loadmat(env.out_dir / "series" / [n for n in env.files("*.mat") if "in_" in n][0],
                squeeze_me=True, struct_as_record=False)
    assert m["header"].inertial == 1

    geo = env.geometry()
    z = [round(pose[2], 1) for pose in moves(env)]
    z_water, z_dry, z_air = (geo.water_pose(150)[2], geo.dry_pose()[2],
                             geo.neutral_pose()[2])
    # Case 1: down to depth, up for the air run. Case 2: (already up, so it
    # dries where it is) down, up again.
    assert z == [z_water, z_air, z_water, z_air]
    statuses = " | ".join(d["text"] for d in env.kinds("status"))
    assert "load cell drying" in statuses and "Inertial run: Measuring" in statuses


def test_dry_option_lifts_the_load_cell_between_cases(env):
    path = env.sheet([quick_case(), quick_case()])
    assert env.run(path, dry_between_runs=True) == "completed"
    geo = env.geometry()
    z = [round(pose[2], 1) for pose in moves(env)]
    assert z == [geo.water_pose(150)[2], geo.dry_pose()[2], geo.water_pose(150)[2],
                 geo.neutral_pose()[2]]


# ---------------------------------------------------------------- pre-check
def test_impossible_cases_are_flagged_and_skipped(env):
    path = env.sheet([quick_case(), quick_case(heave_amp=700, heave_freq=0.5),
                      quick_case(pitch_amp="oops"), quick_case()])
    assert env.run(path, answers=True) == "completed"
    assert env.questions == ["Problem cases"]
    assert env.flags(path) == [(1, 0), (0, 1), (0, 1), (1, 0)]
    assert [n[:11] for n in env.files()] == ["series_0001", "series_0004"]
    warnings = [d for d in env.kinds("log") if d["level"] == "warning"]
    assert any(d["case"] == 2 and "Not possible" in d["message"] for d in warnings)


def test_user_can_cancel_when_cases_are_impossible(env):
    path = env.sheet([quick_case(), quick_case(heave_amp=700, heave_freq=0.5)])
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
    path = env.sheet([quick_case(n_periods=20), quick_case()])
    sent = []
    runner = env.runner(path, on_event=on_status("Measuring", lambda: env.control.stop.set()))
    real_servo = env.rig.arm.servo
    env.rig.arm.servo = lambda pose: (sent.append(np.array(pose)), real_servo(pose))[1]
    assert runner.run() == "stopped"

    assert env.flags(path) == [(0, 0), (0, 0)] and env.files() == []
    assert [d["index"] for d in env.kinds("case_started")] == [0]     # series ended
    assert at(env, env.geometry().neutral_pose())
    assert env.rig.pumps.history[-1] == 0
    # The motion faded out: the last set-point is the rest pose and no two
    # consecutive set-points are far apart (3 deg at 2 Hz, 200 Hz -> < 0.3 deg).
    sent = np.array(sent)
    assert np.allclose(sent[-1], env.geometry().water_pose(150), atol=1e-6)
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
    log = [call[0] for call in arm.log]
    # Nothing was commanded after the emergency stop: no return to neutral.
    assert log[log.index("emergency_stop") + 1:].count("move_line") == 0
    assert not at(env, env.geometry().neutral_pose())
    assert env.flags(path) == [(0, 2)] and env.files() == []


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
    log = [call[0] for call in env.rig.arm.log]
    assert "clear_fault" in log
    assert log[log.index("clear_fault") + 1:].count("move_line") == 2   # straighten, lift
    assert at(env, env.geometry().neutral_pose())
    assert env.rig.pumps.history[-1] == 0


def test_no_auto_recovery_when_disabled(env):
    env.rig_cfg.arm.auto_recover_after_error = False
    cfg.save(env.rig_cfg, env.config_dir)
    path = env.sheet([quick_case()])
    runner = env.runner(path)
    env.rig.arm.fault_at_servo_count = 150
    assert runner.run() == "error"
    log = [call[0] for call in env.rig.arm.log]
    assert "clear_fault" not in log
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


def test_bad_spreadsheet_is_reported(env):
    from fluffe.cases import CaseSheet
    sheet = CaseSheet(headers=["pitch_amp_deg", "pitch_freq_hz"], rows=[[5, 1]])
    path = sheet.save(env.tmp / "series.xlsx")
    assert env.run(path) == "error"
    assert "no column for" in env.kinds("finished")[-1]["message"]
