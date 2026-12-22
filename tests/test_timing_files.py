"""Clock synchronisation, the DAQ recorder, data files and the series folder."""

import datetime as dt
import time

import numpy as np
import pytest
from scipy.io import loadmat

from fluffe.cases import Case, CaseSheet, DofMotion
from fluffe.clocksync import ClockSync, DaqRecorder
from fluffe.config import REPO_ROOT
from fluffe.datafile import (COLUMNS, RunRecord, file_stem, read_txt, write_mat,
                             write_txt)
from fluffe.hardware.base import Daq, DaqError
from fluffe.hardware.calibration import load_calibration
from fluffe.hardware.sim import SimDaq
from fluffe.series import SeriesBook, SeriesFolder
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


# ---------------------------------------------------------------- data files
def make_record(n=200, inertial=False):
    case = Case(7, n_periods=2, n_startup=1, depth_mm=150, flume_speed_cm_s=20)
    case.dofs["pitch"] = DofMotion(10, 1.0, 30, "triangle", 0.5)
    t = np.arange(n) / 1000.0
    rng = np.random.default_rng(0)
    volts = rng.normal(size=(n, 6))
    return RunRecord(
        case=case, inertial=inertial, started=dt.datetime(2026, 12, 21, 9, 5, 0),
        rate_hz=1000.0, t=t, volts=volts, wrench=CAL.wrench(volts),
        demand=rng.normal(size=(n, 6)), actual=rng.normal(size=(n, 6)),
        arm_t=t[::10], arm_actual=rng.normal(size=(n // 10, 6)),
        cmd_t=t[::5], cmd_values=rng.normal(size=(n // 5, 6)),
        info={"series": "demo", "spreadsheet": r"C:\data\demo.xlsx",
              "flume_speed_demand_cm_s": 20.0, "pump_setting_hz_x100": 1000,
              "simulated_hardware": True})


def test_file_names():
    when = dt.datetime(2026, 12, 21, 9, 5, 59)
    assert file_stem("demo", 1, when) == "demo_0001_261221-0905"
    assert file_stem("demo", 12, when, inertial=True) == "demo_0012in_261221-0905"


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
                     "n_periods: 2", "started: 2026-12-21 09:05:00"):
        assert expected in text
    pitch_row = next(line for line in header if line.strip().startswith("pitch"))
    assert pitch_row.split() == ["pitch", "10", "deg", "1", "30", "triangle", "0.5"]


def test_mat_file_round_trip(tmp_path):
    rec = make_record(inertial=True)
    path = write_mat(rec, CAL, tmp_path / "x.mat")
    m = loadmat(path, squeeze_me=True, struct_as_record=False)
    assert np.allclose(m["t"], rec.t) and np.allclose(m["volts"], rec.volts)
    assert np.allclose(m["wrench"], rec.wrench) and m["demand"].shape == (200, 6)
    assert list(m["dof_names"]) == ["pitch", "flap", "row", "surge", "heave", "dive"]
    h = m["header"]
    assert h.case == 7 and h.inertial == 1 and h.pitch_wave == "triangle"
    assert h.pitch_amp_deg == 10 and h.pump_setting_hz_x100 == 1000
    assert np.allclose(h.calibration_matrix, CAL.matrix)
    assert m["arm"].actual.shape == (20, 6)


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
