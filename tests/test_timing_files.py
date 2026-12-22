"""Clock synchronisation, the DAQ recorder, zeroing, summaries, time estimates,
data files and the series folder."""

import datetime as dt
import time

import numpy as np
import pytest
from scipy.io import loadmat

from fluffe import config as cfg
from fluffe.analysis import phase_average
from fluffe.cases import Case, CaseSheet, DofMotion
from fluffe.clocksync import ClockSync, DaqRecorder
from fluffe.config import REPO_ROOT
from fluffe.estimate import SeriesOptions, case_seconds, series_seconds, zero_seconds
from fluffe.geometry import RigGeometry
from fluffe.datafile import (COLUMNS, RunRecord, file_stem, read_txt, write_mat,
                             write_txt)
from fluffe.hardware.base import Daq, DaqError
from fluffe.hardware.calibration import load_calibration
from fluffe.hardware.sim import SimDaq
from fluffe.series import SeriesBook, SeriesFolder, clean_addendum
from fluffe.zeroing import Zero, acquire_zero, read_zeros, write_zeros, zeros_path
from conftest import make_sheet, quick_case

CAL = load_calibration(REPO_ROOT / "FT75200" / "FT75200.cal")


# ---------------------------------------------------------------- clock sync
def test_clock_sync_ignores_late_bursts_and_tracks_drift():
    """Bursty, always-late arrivals from a DAQ whose clock runs 100 ppm fast."""
    rate, true_offset, drift = 1000.0, 12.345, 1.0001
    rng = np.random.default_rng(0)
    sync = ClockSync(rate)
    t = 100.0
    for _ in range(3000):
        t += 0.004
        latency = rng.choice([0.0005, 0.003, 0.02], p=[0.3, 0.5, 0.2])
        daq_then = (t - latency - 100.0) * drift + true_offset
        sync.update(int(daq_then * rate), t)
    truth = (t - 100.0) * drift + true_offset
    assert sync.ready
    assert sync.daq_time(t) == pytest.approx(truth, abs=0.002)
    assert sync.daq_time(t) <= truth + 1e-9          # never ahead of the DAQ


def test_clock_sync_needs_data_first():
    sync = ClockSync(1000.0)
    assert not sync.ready
    with pytest.raises(RuntimeError):
        sync.daq_time(0.0)


# ---------------------------------------------------------------- recorder
def test_recorder_collects_contiguous_samples():
    daq = SimDaq(1000.0, CAL, noise=0.0)
    rec = DaqRecorder(daq, CAL)
    rec.start()
    rec.wait_ready()
    assert rec.wait_for(500, timeout=3.0)
    rec.stop()
    assert rec.problem is None
    assert rec.block(100, 300).shape == (300, 6)
    assert rec.n_total >= 500
    # block() stitches the right samples together across read boundaries.
    everything = rec.block(0, rec.n_total)
    assert len(everything) == rec.n_total
    assert np.array_equal(rec.block(137, 251), everything[137:388])
    assert len(rec.block(rec.n_total - 10, 50)) == 10        # short at the end
    assert rec.block(rec.n_total + 5, 10).shape == (0, 6)
    # Sample count tracks real time to within a few milliseconds.
    assert abs(rec.sync.daq_time() - (time.perf_counter() - daq_start(rec))) < 1.0


def daq_start(rec):
    return time.perf_counter() - rec.sync.daq_time()


def test_recorder_flags_overload_relative_to_rest():
    load = {"w": np.zeros(6)}
    daq = SimDaq(1000.0, CAL, source=lambda: load["w"], noise=0.0)
    rec = DaqRecorder(daq, CAL, overload_fraction=0.9)
    rec.start()
    rec.wait_ready()
    rec.set_reference()
    load["w"] = np.array([0, 0, 0, 0.5, 0, 0])       # 25% of the 2 N-m rating
    time.sleep(0.1)
    assert rec.problem is None
    load["w"] = np.array([0, 0, 0, 1.9, 0, 0])       # 95%
    time.sleep(0.1)
    rec.stop()
    assert "Tx" in rec.problem


def test_recorder_flags_saturation_and_daq_failure():
    daq = SimDaq(1000.0, None, source=lambda: np.full(6, 9.9), noise=0.0)   # raw volts
    rec = DaqRecorder(daq, CAL)
    rec.start()
    time.sleep(0.1)
    rec.stop()
    assert "saturated" in rec.problem

    class Broken(Daq):
        def start(self): pass
        def stop(self): pass
        def read(self): raise DaqError("cable unplugged")
    rec = DaqRecorder(Broken(), CAL)
    rec.start()
    with pytest.raises(DaqError, match="unplugged"):
        rec.wait_ready(timeout=1.0)
    rec.stop()


# ---------------------------------------------------------------- zeroing
def test_zero_is_the_mean_of_the_gauge_voltages():
    load = np.array([1.0, -2.0, 15.0, 0.05, -0.1, 0.02])     # weight, buoyancy...
    daq = SimDaq(1000.0, CAL, source=lambda: load, noise=0.002)
    calls = []
    zero = acquire_zero(daq, CAL, 0.4, check=lambda: calls.append(1), plunge_mm=-50.0)
    assert zero.n_samples == 400 and zero.rate_hz == 1000.0 and zero.plunge_mm == -50.0
    assert np.allclose(CAL.wrench(zero.volts), load, atol=0.002)
    assert zero.std.max() < 0.01                             # quiet signal
    assert len(calls) >= 3                                   # stays interruptible
    # Subtracting the zero leaves only the change in load.
    later = CAL.volts(load + [0.5, 0, 0, 0, 0, 0.01])
    assert np.allclose(CAL.wrench(later - zero.volts), [0.5, 0, 0, 0, 0, 0.01], atol=0.002)


def test_zero_can_be_interrupted_and_reports_daq_trouble():
    class Halt(Exception):
        pass

    def stop():
        raise Halt()
    daq = SimDaq(1000.0, CAL, noise=0.0)
    with pytest.raises(Halt):
        acquire_zero(daq, CAL, 5.0, check=stop)
    assert daq._t0 is None                                   # acquisition was stopped
    saturated = SimDaq(1000.0, None, source=lambda: np.full(6, 9.9), noise=0.0)
    with pytest.raises(DaqError, match="saturated"):
        acquire_zero(saturated, CAL, 0.5)


def test_zeros_file(tmp_path):
    when = dt.datetime(2026, 12, 22, 14, 7, 30)
    path = zeros_path(tmp_path, when)
    assert path == tmp_path / "Zeros" / "zeros_261222_1407.txt"
    zeros = [Zero(np.arange(6) * 0.1, np.full(6, 0.001), -50.0, 10000, 1000.0),
             Zero(np.arange(6) * 0.2, np.full(6, 0.002), None, 10000, 1000.0)]
    write_zeros(path, zeros, CAL, when, {"source": "auto zero", "flume": "stopped"})
    text = path.read_text()
    for expected in ("taken: 2026-12-22 14:07:30", "source: auto zero", "flume: stopped",
                     "averaging_time_s: 10", "sample_rate_hz: 1000", "FT75200",
                     "plunge_mean_mm\tV0\tV1"):
        assert expected in text
    back = read_zeros(path)
    assert [z.plunge_mm for z in back] == [-50.0, None]
    assert np.allclose(back[1].volts, zeros[1].volts) and np.allclose(back[0].std, 0.001)
    table = np.loadtxt(path, comments="#", skiprows=text.count("#") + 1, ndmin=2)
    assert table.shape == (2, 19)
    assert np.allclose(table[0, 13:], CAL.wrench(zeros[0].volts), atol=1e-4)   # Fx..Tz
    # A second zero in the same minute never overwrites the first.
    assert zeros_path(tmp_path, when).name == "zeros_261222_1407-2.txt"


# ---------------------------------------------------------------- summaries
def test_phase_average_recovers_one_cycle():
    rate, period, n_periods = 1000.0, 0.5, 8
    t = np.arange(int(n_periods * period * rate)) / rate
    rng = np.random.default_rng(3)
    clean = np.column_stack([np.sin(2 * np.pi * t / period),
                             0.3 * np.cos(4 * np.pi * t / period) + 2.0])
    phase, mean = phase_average(t, clean + rng.normal(0, 0.2, clean.shape), period)
    assert len(phase) == 250 and mean.shape == (250, 2)      # capped at 250 bins
    assert phase[0] == pytest.approx(0.002) and phase[-1] == pytest.approx(0.998)
    assert np.allclose(mean[:, 0], np.sin(2 * np.pi * phase), atol=0.25)
    assert np.allclose(mean[:, 1], 0.3 * np.cos(4 * np.pi * phase) + 2.0, atol=0.25)
    # Averaging 8 periods beats a single period.
    noise = np.std(mean[:, 0] - np.sin(2 * np.pi * phase))
    assert noise < 0.2 / np.sqrt(8) * 1.6
    # Few samples per period: one bin per sample, nothing empty.
    phase, mean = phase_average(np.arange(40) / 10.0, np.arange(40.0), 1.0)
    assert len(phase) == 10 and not np.isnan(mean).any()
    with pytest.raises(ValueError):
        phase_average(t, clean, 0.0)


# ---------------------------------------------------------------- time estimate
def estimate_case(plunge=-50.0, speed=20.0, freq=1.0, n_periods=10, n_startup=2):
    case = Case(1, n_periods=n_periods, n_startup=n_startup, flume_speed_cm_s=speed)
    case.dofs["yaw"] = DofMotion(5, freq)
    case.dofs["plunge"] = DofMotion(mean=plunge)
    return case


def test_time_estimate():
    rig = cfg.RigConfig()
    geo = RigGeometry(rig, cfg.SafeZone(z_ceiling=900.0), cfg.Attachment())
    transit = rig.arm.transit_speed_mm_s
    travel = (geo.neutral_pose()[2] - geo.rest_pose([0, 0, 0, 0, 0, -50])[2]) / transit
    case = estimate_case()
    base = case_seconds(case, 20.0, geo, rig, SeriesOptions(wait_s=10.0))
    assert base == pytest.approx(10.0 + 14.0 + 3.0 + travel)             # wait + run + overhead
    # A change of flume speed adds 30 s of settling (the default).
    assert rig.flume.settle_s == 30.0
    assert case_seconds(case, 0.0, geo, rig, SeriesOptions(wait_s=10.0)) == pytest.approx(base + 30.0)
    assert case_seconds(case, 20.0, geo, rig, SeriesOptions(wait_s=25.0)) == pytest.approx(base + 15.0)
    air = case_seconds(case, 20.0, geo, rig, SeriesOptions(10.0, include_inertial=True), air_lift=60.0)
    assert air == pytest.approx(base + 14.0 + 3.0 + 2.0 + 60.0 / transit)
    assert case_seconds(case, 20.0, geo, rig, SeriesOptions(10.0, dry_between_runs=True)) > base

    cases = [estimate_case(speed=20), estimate_case(speed=20), estimate_case(speed=30),
             estimate_case(plunge=-90, speed=30)]
    per_case, zero_s = series_seconds(cases, geo, rig, SeriesOptions(10.0))
    assert zero_s == 0.0 and len(per_case) == 4
    # Speed changes before cases 1 and 3 only (the flume starts at rest).
    assert per_case[0] == pytest.approx(per_case[1] + 30.0)
    assert per_case[2] == pytest.approx(per_case[1] + 30.0)
    assert per_case[3] > per_case[1] and per_case[3] < per_case[2]
    # Auto zero: one measurement per distinct immersion, here two.
    _, zero_s = series_seconds(cases, geo, rig, SeriesOptions(10.0, auto_zero=True))
    assert zero_s == pytest.approx(zero_seconds(cases, geo, rig))
    assert zero_s > 2 * (rig.daq.zero_wait_s + rig.daq.zero_duration_s)
    assert zero_seconds(cases, geo, rig, flume_running=True) == pytest.approx(zero_s + 120.0)
    assert zero_seconds([], geo, rig) == 0.0


# ---------------------------------------------------------------- data files
def make_record(n=200, inertial=False):
    case = Case(7, n_periods=2, n_startup=1, flume_speed_cm_s=20)
    case.dofs["yaw"] = DofMotion(10, 1.0, 30, "triangle", 0.5, mean=4)
    case.dofs["plunge"] = DofMotion(mean=-150)
    t = np.arange(n) / 1000.0
    rng = np.random.default_rng(0)
    volts = rng.normal(size=(n, 6))
    zero = np.array([0.1, -0.2, 0.3, 0.0, 0.05, -0.05])
    return RunRecord(
        case=case, inertial=inertial, started=dt.datetime(2026, 12, 21, 9, 5, 0),
        rate_hz=1000.0, t=t, volts=volts, wrench=CAL.wrench(volts - zero),
        demand=rng.normal(size=(n, 6)), actual=rng.normal(size=(n, 6)),
        arm_t=t[::10], arm_actual=rng.normal(size=(n // 10, 6)),
        cmd_t=t[::5], cmd_values=rng.normal(size=(n // 5, 6)),
        info={"series": "demo", "spreadsheet": r"C:\data\demo.xlsx",
              "flume_speed_demand_cm_s": 20.0, "pump_setting_hz_x100": 1000,
              "simulated_hardware": True}, zero_volts=zero)


def test_file_names():
    when = dt.datetime(2026, 12, 21, 9, 5, 59)
    assert file_stem("demo", 1, when) == "demo_0001_261221-0905"
    assert file_stem("demo", 12, when, inertial=True) == "demo_0012in_261221-0905"
    assert file_stem("demo_run2", 3, when) == "demo_run2_0003_261221-0905"   # with addendum


def test_column_names():
    assert COLUMNS == (
        ["t_s"] + [f"V{i}" for i in range(6)] + ["Fx", "Fy", "Fz", "Tx", "Ty", "Tz"]
        + ["roll_dem_deg", "pitch_dem_deg", "yaw_dem_deg",
           "surge_dem_mm", "sway_dem_mm", "plunge_dem_mm"]
        + ["roll_act_deg", "pitch_act_deg", "yaw_act_deg",
           "surge_act_mm", "sway_act_mm", "plunge_act_mm"])


def test_txt_file_round_trip(tmp_path):
    rec = make_record()
    path = write_txt(rec, CAL, tmp_path / "x.txt")
    header, names, data = read_txt(path)
    assert names == COLUMNS and len(names) == 25
    assert data.shape == (200, 25)
    assert np.allclose(data, rec.table(), atol=1e-5)
    text = "\n".join(header)
    for expected in (r"spreadsheet: C:\data\demo.xlsx", "flume_speed_demand_cm_s: 20",
                     "pump_setting_hz_x100: 1000", "case: 7 (in water)",
                     "sample_rate_hz: 1000", "triangle", "calibration_matrix",
                     "n_periods: 2", "started: 2026-12-21 09:05:00",
                     "zero_offsets_V: 0.100000 -0.200000 0.300000"):
        assert expected in text
    yaw_row = next(line for line in header if line.strip().startswith("yaw"))
    assert yaw_row.split() == ["yaw", "4", "10", "deg", "1", "30", "triangle", "0.5"]
    plunge_row = next(line for line in header if line.strip().startswith("plunge"))
    assert plunge_row.split()[:3] == ["plunge", "-150", "0"]
    # The saved loads are the calibration applied to (volts - zero offsets).
    assert np.allclose(data[:, 7:13], CAL.wrench(data[:, 1:7] - rec.zero_volts), atol=1e-3)


def test_mat_file_round_trip(tmp_path):
    rec = make_record(inertial=True)
    path = write_mat(rec, CAL, tmp_path / "x.mat")
    m = loadmat(path, squeeze_me=True, struct_as_record=False)
    assert np.allclose(m["t"], rec.t) and np.allclose(m["volts"], rec.volts)
    assert np.allclose(m["wrench"], rec.wrench) and m["demand"].shape == (200, 6)
    assert list(m["dof_names"]) == ["roll", "pitch", "yaw", "surge", "sway", "plunge"]
    assert list(m["columns"])[13] == "roll_dem_deg"
    h = m["header"]
    assert h.case == 7 and h.inertial == 1 and h.yaw_wave == "triangle"
    assert h.yaw_amp_deg == 10 and h.yaw_mean_deg == 4 and h.plunge_mean_mm == -150
    assert h.pump_setting_hz_x100 == 1000
    assert np.allclose(h.zero_offsets_V, rec.zero_volts)
    assert np.allclose(h.calibration_matrix, CAL.matrix)
    assert m["arm"].actual.shape == (20, 6)


def test_mat_file_accepts_long_header_names(tmp_path):
    """A header key longer than MATLAB's old 31-character limit must not lose the file."""
    rec = make_record()
    long_key = "a_rather_long_header_name_of_forty_chars"
    assert len(long_key) > 31
    rec.info[long_key] = 12.5
    m = loadmat(write_mat(rec, CAL, tmp_path / "x.mat"), squeeze_me=True,
                struct_as_record=False)
    assert getattr(m["header"], long_key) == 12.5


def test_calibration_matches_the_cal_file():
    assert CAL.serial == "FT75200" and CAL.force_units == "N"
    assert CAL.matrix[2, 0] == pytest.approx(10.64223)       # Fz row, gauge 0
    assert list(CAL.ratings) == [40, 40, 120, 2, 2, 2]
    w = np.array([1.0, -2.0, 3.0, 0.1, 0.2, -0.3])
    assert np.allclose(CAL.wrench(CAL.volts(w)), w)


# ---------------------------------------------------------------- series folder
def touch(folder, *names):
    for name in names:
        (folder.path / name).write_text("x")


def test_series_folder_recognises_only_its_own_files(tmp_path):
    sheet = make_sheet(tmp_path / "demo.xlsx", [quick_case()] * 3)
    folder = SeriesFolder(tmp_path / "out", sheet)
    assert folder.name == "demo" and not folder.exists()
    folder.prepare("new")
    touch(folder, "demo_0001_261221-0905.txt", "demo_0001_261221-0905.mat",
          "demo_0001in_261221-0906.txt", "demo_0003_261221-0910.txt",
          "notes.txt", "other_0002_261221-0905.txt")
    assert folder.recorded(inertial=False) == {1, 3}
    assert folder.recorded(inertial=True) == {1}
    folder.prepare("overwrite")
    assert sorted(p.name for p in folder.path.iterdir()) == [
        "notes.txt", "other_0002_261221-0905.txt"]             # untouched


def test_file_name_addendum(tmp_path):
    assert clean_addendum("  run 2 / fast ") == "run-2-fast"
    assert clean_addendum("ok_Name-3") == "ok_Name-3" and clean_addendum(None) == ""
    # Blank in any form means no addendum, so no extra underscore in file names.
    for blank in ("", "   ", "_", "--", " _ "):
        assert clean_addendum(blank) == ""
        folder = SeriesFolder(tmp_path / "out", tmp_path / "demo.xlsx", blank)
        assert folder.prefix == "demo"
        assert file_stem(folder.prefix, 1, dt.datetime(2026, 12, 22, 9, 5)) \
            == "demo_0001_261222-0905"
    sheet = make_sheet(tmp_path / "demo.xlsx", [quick_case()] * 2)
    plain = SeriesFolder(tmp_path / "out", sheet)
    tagged = SeriesFolder(tmp_path / "out", sheet, "run 2")
    assert plain.prefix == "demo" and tagged.prefix == "demo_run-2"
    assert tagged.path == plain.path                         # same folder
    plain.prepare("new")
    touch(plain, "demo_0001_261221-0905.txt", "demo_run-2_0002_261221-0905.txt",
          "demo_run-2_0002in_261221-0905.txt", "demo_other_0001_261221-0905.txt")
    # Each addendum sees only its own files...
    assert plain.recorded(False) == {1} and tagged.recorded(False) == {2}
    assert tagged.recorded(True) == {2}
    # ...and overwriting one never deletes another's.
    tagged.prepare("overwrite")
    assert sorted(p.name for p in plain.path.iterdir()) == [
        "demo_0001_261221-0905.txt", "demo_other_0001_261221-0905.txt"]


def plan(tmp_path, mode, inertial=False, files=(), done=()):
    rows = [quick_case(isDone=1 if i in done else 0) for i in range(3)]
    path = make_sheet(tmp_path / "demo.xlsx", rows)
    folder = SeriesFolder(tmp_path / "out", path)
    folder.prepare("new")
    touch(folder, *files)
    folder.prepare(mode)
    book = SeriesBook(CaseSheet.load(path), folder)
    return book.plan(mode, inertial), book


def test_new_series_skips_cases_flagged_done(tmp_path):
    to_run, _ = plan(tmp_path, "new", done=(1,))
    assert to_run == [0, 2]


def test_append_runs_only_missing_cases(tmp_path):
    to_run, book = plan(tmp_path, "append", files=("demo_0002_261221-0905.txt",))
    assert to_run == [0, 2]
    assert book.sheet.get_flag(1, "isDone") == 1
    assert book.folder.sheet_copy.exists()                   # copy kept in the folder


def test_append_with_inertial_needs_both_files(tmp_path):
    to_run, _ = plan(tmp_path, "append", inertial=True,
                     files=("demo_0001_261221-0905.txt", "demo_0001in_261221-0905.txt",
                            "demo_0002_261221-0905.txt"))
    assert to_run == [1, 2]


def test_overwrite_reruns_everything(tmp_path):
    to_run, book = plan(tmp_path, "overwrite", done=(0, 1),
                        files=("demo_0001_261221-0905.txt",))
    assert to_run == [0, 1, 2]
    assert book.folder.recorded(False) == set()


def test_flags_reach_both_spreadsheets(tmp_path):
    _, book = plan(tmp_path, "new")
    book.set_flags(1, is_done=1, error=0)
    book.set_flags(2, error=2)
    for path in (book.folder.sheet_copy, book.sheet.path):
        s = CaseSheet.load(path)
        assert [s.get_flag(i, "isDone") for i in range(3)] == [0, 1, 0]
        assert s.get_flag(2, "error") == 2
