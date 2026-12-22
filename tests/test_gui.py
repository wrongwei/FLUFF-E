"""GUI smoke tests (offscreen): the window builds, edits reach the sheet, and
jobs driven from the window update every display."""

import time

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QDialog, QLabel, QMessageBox   # noqa: E402

from fluffe import config as cfg                            # noqa: E402
from fluffe.cases import CaseSheet                          # noqa: E402
from fluffe.gui import main_window as mw                    # noqa: E402
from fluffe.gui.dialogs import (AttachmentDialog, GoToDialog, SafeZoneDialog,   # noqa: E402
                                SketchDialog)
from fluffe.gui.main_window import MainWindow               # noqa: E402
from fluffe.gui.widgets import PenguinProgress              # noqa: E402
from conftest import quick_case                             # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app, env, monkeypatch):
    # Dialogs would block an unattended test: answer Yes, record warnings.
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    # "Series folder exists": choose Overwrite when a test runs a second series.
    monkeypatch.setattr(MainWindow, "_existing_series_mode",
                        lambda self, folder: "overwrite" if folder.exists() else "new")
    path = env.sheet([quick_case(), quick_case(sway_amp=700, sway_freq=0.5),
                      quick_case()])
    cfg.save(cfg.GuiState(spreadsheet=str(path), output_dir=str(env.out_dir),
                          wait_s=0.1, simulate=True), env.config_dir)
    w = MainWindow(config_dir=env.config_dir, inline_runner=True)
    w.path = path
    yield w
    w.dirty = False
    w.close()


def pump(app, condition, timeout=60.0):
    t_end = time.perf_counter() + timeout
    while not condition() and time.perf_counter() < t_end:
        app.processEvents()
        time.sleep(0.01)
    assert condition()


def seconds(label) -> int:
    """'Estimated runtime 0:01:05' -> 65."""
    h, m, s = label.text().split()[-1].split(":")
    return int(h) * 3600 + int(m) * 60 + int(s)


# ---------------------------------------------------------------- the window
def test_window_loads_the_saved_state(window):
    assert window.table.rowCount() == 3
    assert window.table.columnCount() == len(window.sheet.headers)
    assert window.sim_box.isChecked() and window.wait_spin.value() == 0.1
    assert window.rate_spin.value() == 1000.0                # default sampling rate
    assert window.addendum_edit.text() == "" and not window.auto_zero_box.isChecked()
    assert window.start_btn.isEnabled() and not window.stop_btn.isEnabled()
    assert window.goto_btn.isEnabled() and window.neutral_btn.isEnabled()
    assert window.zero_btn.isEnabled() and not window.zero_clear.isEnabled()
    assert window.zero_label.text() == "Zero: none"
    assert window.flume_btn.isEnabled()
    assert window.estop_btn.isEnabled()                      # always available
    labels = {label.text() for label in window.findChildren(QLabel)}
    assert "Sampling rate" in labels and "Force sampling rate" not in labels


def test_default_options(app, env):
    """A first start: 10 s between cases, 1000 Hz, no addendum."""
    state = cfg.GuiState()
    assert (state.wait_s, state.sample_rate_hz, state.addendum) == (10.0, 1000.0, "")
    w = MainWindow(config_dir=env.tmp / "fresh_config", inline_runner=True)
    assert w.wait_spin.value() == 10.0 and w.rate_spin.value() == 1000.0
    assert w.addendum_edit.text() == ""
    w.close()


def test_editing_a_cell_updates_the_sheet(window):
    col = window.sheet.column("yaw_amp")
    window.table.item(0, col).setText("7.5")
    assert window.sheet.rows[0][col] == 7.5 and window.dirty
    assert window.windowTitle().endswith("*")
    assert window._save_sheet() and not window.dirty
    assert CaseSheet.load(window.path).rows[0][col] == 7.5


def test_add_duplicate_delete_rows(window):
    window.table.selectRow(0)
    window._add_row(duplicate=True)
    assert window.table.rowCount() == 4
    assert window.sheet.rows[3][window.sheet.column("yaw_amp")] == 3
    window.table.selectRow(3)
    window._delete_row()
    assert len(window.sheet.rows) == 3


def test_selecting_a_row_previews_its_waveforms(window):
    window.table.selectRow(0)
    window._preview_row(0)
    x, y = window.plots.rotation.curves[2].getData()        # yaw
    assert x[-1] == pytest.approx(0.5) and max(y) == pytest.approx(3.0, rel=1e-3)
    x, y = window.plots.translation.curves[2].getData()     # plunge: its static offset
    assert np.allclose(y, -50)


# ---------------------------------------------------------------- run-time estimate
def test_estimate_follows_every_change_to_the_table(window):
    assert window.runtime_label.text().startswith("Estimated runtime 0:0")
    assert window.cases_label.text() == "3 cases to run"
    assert window.eta_label.text() == ""
    base = seconds(window.runtime_label)

    # Longer cases: edit a cell.
    col = window.sheet.column("n_periods")
    window.table.item(0, col).setText("40")                 # + 38 periods of 0.5 s
    assert seconds(window.runtime_label) == pytest.approx(base + 19, abs=1)
    # One more case: add a row.
    window.table.selectRow(0)
    window._add_row(duplicate=True)
    assert window.cases_label.text() == "4 cases to run"
    longer = seconds(window.runtime_label)
    assert longer > base + 19 + 19
    # A finished case no longer counts.
    window.table.item(3, window.sheet.column("isDone")).setText("1")
    assert window.cases_label.text() == "3 cases to run (of 4)"
    assert seconds(window.runtime_label) < longer
    # Deleting rows.
    window.table.selectRow(3)
    window._delete_row()
    assert window.cases_label.text() == "3 cases to run"


def test_estimate_follows_the_options(window):
    base = seconds(window.runtime_label)
    window.wait_spin.setValue(20.1)                          # + 20 s for each of 3 cases
    assert seconds(window.runtime_label) == pytest.approx(base + 60, abs=1)
    window.wait_spin.setValue(0.1)
    window.inertial_box.setChecked(True)
    assert seconds(window.runtime_label) > base
    window.inertial_box.setChecked(False)
    window.auto_zero_box.setChecked(True)                    # one immersion to zero
    assert seconds(window.runtime_label) > base
    window.auto_zero_box.setChecked(False)
    assert seconds(window.runtime_label) == base


def test_estimate_without_a_spreadsheet(app, env):
    cfg.save(cfg.GuiState(), env.config_dir)
    w = MainWindow(config_dir=env.config_dir, inline_runner=True)
    assert w.runtime_label.text() == "Estimated runtime --:--:--"
    assert w.cases_label.text() == "No spreadsheet"
    assert not w.start_btn.isEnabled()
    w.close()


# ---------------------------------------------------------------- jobs
def test_offline_check_flags_impossible_cases(app, window):
    window._check_cases()
    pump(app, lambda: window._checker is None)
    assert [window.sheet.get_flag(i, "error") for i in range(3)] == [0, 1, 0]
    assert "2 of 3" in window.status_box.toPlainText()


def test_simulated_series_from_the_window(app, window, env):
    window.addendum_edit.setText("trial")
    window.rate_spin.setValue(500)
    window._start()
    assert window.running and window.job == "series" and window.stop_btn.isEnabled()
    assert not window.start_btn.isEnabled() and not window.goto_btn.isEnabled()
    assert not window.zero_btn.isEnabled() and not window.rate_spin.isEnabled()
    pump(app, lambda: "Case 1 of 2" in window.cases_label.text())
    pump(app, lambda: not window.running)
    assert [window.sheet.get_flag(i, "isDone") for i in range(3)] == [1, 0, 1]
    assert window.sheet.get_flag(1, "error") == 1
    assert window.progress._fraction == 1.0
    assert "Series complete" in window.status_box.toPlainText()
    files = env.files()
    assert len(files) == 2 and files[0].startswith("series_trial_0001_")
    messages = [window.log.item(r, 3).text() for r in range(window.log.rowCount())]
    assert any("Not possible" in m for m in messages)
    assert any("500 samples" in m for m in messages)         # 1 s at 500 Hz
    assert window.log.item(0, 0).text().count(":") == 2      # time stamp
    # Back to the estimate, for the one case still to run.
    assert window.cases_label.text() == "1 case to run (of 3)"
    assert window.eta_label.text().startswith("Last series ran 0:0")


def test_load_displays(app, window):
    """Mean-load table and the time-history / phase-average selector."""
    plots = window.plots
    assert plots.summary.mean_text(0) == "" and "no case" in plots.summary.title.text()
    assert [plots.summary.table.item(r, 0).text() for r in range(6)] == [
        "Fx (N)", "Fy (N)", "Fz (N)", "Tx (N-m)", "Ty (N-m)", "Tz (N-m)"]
    window._start()
    pump(app, lambda: not window.running)

    x, y = plots.forces.curves[0].getData()
    assert len(x) == 1000 and x[-1] == pytest.approx(0.999)  # full time history
    assert "previous case 0003" in plots.summary.title.text() or "0003" in plots.summary.title.text()
    assert "not zeroed" in plots.summary.title.text()
    means = [float(plots.summary.mean_text(r)) for r in range(6)]
    assert means[0] == pytest.approx(np.mean(y), rel=1e-3, abs=1e-4)   # Fx mean

    plots.summary.view.setCurrentIndex(1)                    # phase average
    assert plots.phase_average
    x, y = plots.moments.curves[2].getData()
    assert len(x) == 250 and 0 < x[0] < x[-1] < 1            # one cycle, phase 0..1
    assert "average of 2 periods" in plots.moments.title_text
    assert "phase" in plots.moments.getAxis("bottom").labelText
    plots.summary.view.setCurrentIndex(0)
    assert len(plots.forces.curves[0].getData()[0]) == 1000
    assert plots.forces.getAxis("bottom").labelText == "time (s)"


def test_stop_button_ends_the_series(app, window):
    col = window.sheet.column("n_periods")
    window.table.item(0, col).setText("40")
    window._start()
    pump(app, lambda: "Measuring" in window.status_box.toPlainText())
    assert window.table._running == 0
    assert window.runtime_label.text().startswith("Runtime 0:0")
    window._stop()
    pump(app, lambda: not window.running)
    assert "Stopped" in window.status_box.toPlainText()
    assert window.sheet.get_flag(0, "isDone") == 0


def test_zero_button_and_auto_zero(app, window, env):
    window._zero()
    assert window.running and window.job == "zero"
    pump(app, lambda: not window.running)
    (zeros_file,) = env.zero_files()
    assert window.zero["name"] == zeros_file.name and len(window.zero["volts"]) == 6
    assert zeros_file.name in window.zero_label.text()
    assert window.zero_clear.isEnabled()
    # The stored zero goes with the next series...
    captured = []
    real_start = window.handle.start
    window.handle.start = lambda request: (captured.append(request), real_start(request))[1]
    window._start()
    pump(app, lambda: not window.running)
    assert captured[0].zero_volts == window.zero["volts"]
    assert captured[0].zero_source == zeros_file.name and not captured[0].auto_zero
    assert "(zeroed)" in window.plots.summary.title.text()
    # ...until it is cleared.
    window._clear_zero()
    assert window.zero is None and window.zero_label.text() == "Zero: none"
    assert not window.zero_clear.isEnabled()
    # Auto zero: taken by the series itself, and not kept afterwards.
    for i in range(3):
        window.table.set_flags(i, 0, 0)
    window.auto_zero_box.setChecked(True)
    window._start()
    pump(app, lambda: not window.running)
    assert captured[1].auto_zero and captured[1].zero_volts is None
    assert len(env.zero_files()) == 2 and window.zero is None
    assert window.zero_label.text().startswith("Zero: auto")


def test_go_to_position_and_return_to_neutral(app, window, monkeypatch):
    captured = []
    real_start = window.handle.start
    window.handle.start = lambda request: (captured.append(request), real_start(request))[1]

    class FakeDialog:
        def __init__(self, values, parent):
            self.given = values

        def exec(self):
            return QDialog.Accepted

        def values(self):
            return [0.0, 0.0, 15.0, 0.0, 20.0, -60.0]
    monkeypatch.setattr(mw, "GoToDialog", FakeDialog)
    window._goto()
    assert window.running and window.job == "move" and window.stop_btn.isEnabled()
    pump(app, lambda: not window.running)
    assert captured[0].target == [0.0, 0.0, 15.0, 0.0, 20.0, -60.0]
    assert "The arm is at yaw 15 deg, sway 20 mm, plunge -60 mm." in window.status_box.toPlainText()
    assert window._goto_values == captured[0].target         # remembered for next time

    window._return_neutral()
    pump(app, lambda: not window.running)
    assert captured[1].target is None
    assert "neutral pose" in window.status_box.toPlainText()
    messages = [window.log.item(r, 3).text() for r in range(window.log.rowCount())]
    assert any(m.startswith("Go to position: yaw 15 deg") for m in messages)

    # Cancelling the dialog starts nothing.
    FakeDialog.exec = lambda self: QDialog.Rejected
    window._goto()
    assert not window.running and len(captured) == 2


def test_set_flume_speed_button(app, window, monkeypatch):
    captured = []
    real_start = window.handle.start
    window.handle.start = lambda request: (captured.append(request), real_start(request))[1]
    monkeypatch.setattr(MainWindow, "_ask_motor_hz", lambda self: 12.5)
    window._set_flume()
    assert window.running and window.job == "flume"
    pump(app, lambda: not window.running)
    assert captured[0].motor_hz == 12.5 and captured[0].simulate
    assert "Flume set to 12.5 Hz (pump setting 1250, about 25 cm/s)." \
        in window.status_box.toPlainText()
    assert window._flume_hz == 12.5                          # offered again next time
    # Cancelling the prompt changes nothing.
    monkeypatch.setattr(MainWindow, "_ask_motor_hz", lambda self: None)
    window._set_flume()
    assert not window.running and len(captured) == 1


def test_estop_with_nothing_running_stops_the_flume(app, window):
    captured = []
    real_start = window.handle.start
    window.handle.start = lambda request: (captured.append(request), real_start(request))[1]
    window._estop()
    assert window.running and window.job == "flume"
    pump(app, lambda: not window.running)
    assert captured[0].motor_hz == 0.0
    assert "Flume stopped (0 Hz)." in window.status_box.toPlainText()
    messages = [window.log.item(r, 3).text() for r in range(window.log.rowCount())]
    assert "EMERGENCY STOP requested." in messages


def test_estop_during_a_series_goes_to_the_running_job(app, window, monkeypatch):
    warned = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: warned.append(a[2]))
    window.table.item(0, window.sheet.column("n_periods")).setText("40")
    window._start()
    pump(app, lambda: "Measuring" in window.status_box.toPlainText())
    window._estop()
    pump(app, lambda: not window.running)
    assert "EMERGENCY STOP" in window.status_box.toPlainText()
    assert warned == ["Emergency stop."]
    messages = [window.log.item(r, 3).text() for r in range(window.log.rowCount())]
    assert "Flume stopped (emergency stop)." in messages
    assert window.sheet.get_flag(0, "error") == 2


def test_neutral_position_button(app, window, env, monkeypatch):
    text = window.describe_neutral()
    assert "load cell at x 0, y 533, z " in text and "This is the default" in text
    assert "above the water" in text
    # Closing the dialog does nothing.
    monkeypatch.setattr(MainWindow, "_ask_neutral_choice", lambda self: None)
    window._neutral_position()
    assert not window.running
    # "Use the arm's current position": a job that reads the arm and saves.
    captured = []
    real_start = window.handle.start
    window.handle.start = lambda request: (captured.append(request), real_start(request))[1]
    monkeypatch.setattr(MainWindow, "_ask_neutral_choice", lambda self: "teach")
    window._neutral_position()
    assert window.running and window.job == "neutral"
    pump(app, lambda: not window.running)
    assert type(captured[0]).__name__ == "NeutralRequest" and captured[0].simulate
    assert "Neutral position set to where the arm is now" in window.status_box.toPlainText()
    assert cfg.load(cfg.RigConfig, env.config_dir).arm.neutral_joints_deg is not None
    # The window picked up the change (the estimate uses the new geometry).
    assert window.rig_cfg.arm.neutral_joints_deg is not None
    assert "It was set from the arm's position." in window.describe_neutral()
    # "Use the default" just clears the setting.
    monkeypatch.setattr(MainWindow, "_ask_neutral_choice", lambda self: "default")
    window._neutral_position()
    assert not window.running and len(captured) == 1
    assert cfg.load(cfg.RigConfig, env.config_dir).arm.neutral_joints_deg is None
    assert "This is the default" in window.describe_neutral()


def test_log_is_also_written_to_a_file(app, window, env):
    window._info("warning", "something worth keeping", case=3)
    window._ev_log({"time": "12:34:56", "case": None, "level": "error",
                    "message": "Cannot move safely from the arm's current position"})
    (log_file,) = (env.tmp / "logs").glob("fluffe_*.log")
    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert lines[0].endswith("\tinfo\tLoaded series.xlsx: 3 case(s).")
    assert lines[-2].split("\t")[1:] == ["0003", "warning", "something worth keeping"]
    assert lines[-1] == "12:34:56\t\terror\tCannot move safely from the arm's current position"


def test_real_hardware_needs_a_confirmed_safe_zone(app, window):
    """Nothing is launched for Start or the manual moves while unconfirmed."""
    started = []
    window.handle.start = lambda request: started.append(request)
    window.sim_box.setChecked(False)
    window._start()
    window._return_neutral()
    assert started == [] and not window.running


def test_old_spreadsheet_is_not_started(app, env, monkeypatch):
    warned = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: warned.append(a[2]))
    old = CaseSheet(headers=["pitch_amp_deg", "pitch_freq_hz", "heave_amp_mm", "n_periods",
                             "n_startup", "depth_mm", "flume_speed_cm_s"],
                    rows=[[5, 1, 0, 4, 2, 150, 20]])
    path = old.save(env.tmp / "old.xlsx")
    cfg.save(cfg.GuiState(spreadsheet=str(path), output_dir=str(env.out_dir), simulate=True),
             env.config_dir)
    w = MainWindow(config_dir=env.config_dir, inline_runner=True)
    messages = [w.log.item(r, 3).text() for r in range(w.log.rowCount())]
    assert any("old degree-of-freedom names" in m for m in messages)
    w._start()
    assert not w.running and "old degree-of-freedom names" in warned[0]
    w.close()


# ---------------------------------------------------------------- widgets and dialogs
def test_dialogs_write_back(app):
    zone = cfg.SafeZone()
    dialog = SafeZoneDialog(zone)
    assert dialog._spins["z_ceiling"].value() == 603.25      # two decimals kept
    assert dialog._spins["ceiling_margin_mm"].value() == 5.0
    assert dialog._spins["margin_mm"].value() == 20.0
    dialog._spins["y_max"].setValue(700.0)
    dialog.confirm.setChecked(True)
    dialog.apply()
    assert zone.y_max == 700.0 and zone.confirmed is True
    att = cfg.Attachment()
    dialog = AttachmentDialog(att)
    assert set(dialog._spins) == {
        "top_to_flange_mm", "span_mm", "chord_mm", "thickness_mm",
        "flange_axis_from_le_mm", "loadcell_to_flange_mm",
        "roll_axis_y_mm", "roll_axis_z_mm", "pitch_axis_x_mm", "pitch_axis_z_mm",
        "yaw_axis_x_mm", "yaw_axis_y_mm"}
    dialog._spins["span_mm"].setValue(250.0)
    dialog._spins["chord_mm"].setValue(110.0)
    dialog._spins["top_to_flange_mm"].setValue(175.0)
    # Rotation axes, from the top corner on the leading edge (may be negative).
    dialog._spins["yaw_axis_x_mm"].setValue(27.5)
    dialog._spins["roll_axis_z_mm"].setValue(-40.0)
    dialog._spins["pitch_axis_x_mm"].setValue(-10.25)
    dialog._spins["span_mm"].setValue(-5.0)                  # sizes cannot be negative
    assert dialog._spins["span_mm"].value() == 0.0
    dialog._spins["span_mm"].setValue(250.0)
    dialog.apply()
    assert (att.span_mm, att.chord_mm, att.top_to_flange_mm) == (250.0, 110.0, 175.0)
    assert (att.yaw_axis_x_mm, att.roll_axis_z_mm, att.pitch_axis_x_mm) == (27.5, -40.0, -10.25)
    assert att.yaw_axis_y_mm == 0.0 and att.flange_axis_from_le_mm == 45.0


def test_sketch_is_drawn_from_the_form_values(app, env):
    """The sketch uses what is typed in the form, without saving it."""
    dialog = SafeZoneDialog(cfg.load(cfg.SafeZone, env.config_dir), env.config_dir)
    dialog._spins["z_ceiling"].setValue(700.0)
    rig, zone, att = dialog._settings()
    assert zone.z_ceiling == 700.0 and dialog.obj.z_ceiling == 900.0
    assert cfg.load(cfg.SafeZone, env.config_dir).z_ceiling == 900.0
    sketch = SketchDialog(rig, zone, att)
    label = sketch.findChild(type(sketch.layout().itemAt(0).widget())).widget()
    assert label.pixmap().width() > 800 and label.pixmap().height() > 400
    att_dialog = AttachmentDialog(cfg.load(cfg.Attachment, env.config_dir), env.config_dir)
    att_dialog._spins["span_mm"].setValue(222.0)
    assert att_dialog._settings()[2].span_mm == 222.0


def test_go_to_dialog(app):
    dialog = GoToDialog([1, 2, 3, 4, 5, -6])
    assert dialog.values() == [1, 2, 3, 4, 5, -6]
    assert [s.suffix().strip() for s in dialog._spins] == ["deg"] * 3 + ["mm"] * 3
    assert GoToDialog().values() == [0.0] * 6


def test_penguin_centre_marks_the_progress(app):
    """0 % and 100 % put the penguin's centre exactly on the ends of the bar."""
    bar = PenguinProgress()
    bar.resize(500, 60)
    left, right = bar.bar_span()
    assert left > 20 and right < 500 - 20        # the bar is shorter than the widget
    bar.set_fraction(0.0)
    assert bar.marker_x() == pytest.approx(left)
    bar.set_fraction(1.7)                         # clamped
    assert bar._fraction == 1.0 and bar.marker_x() == pytest.approx(right)
    bar.set_fraction(0.4)
    x = bar.marker_x()
    assert x == pytest.approx(left + 0.4 * (right - left))
    bar.set_swimming(True)
    bar._tick()
    image = bar.grab().toImage()
    bar.set_swimming(False)
    # A blue vertical line marks the position, visible above and below the penguin...
    scale = image.width() / 500.0
    is_marker = lambda c: c.blue() > 180 and c.blue() > c.red() + 60
    for y in (4, 56):
        assert is_marker(image.pixelColor(int(round(x * scale)), int(y * scale)))
    assert not is_marker(image.pixelColor(int((x + 40) * scale), int(4 * scale)))
    # ...and BEHIND it: at its centre the penguin's body covers the line.
    assert not is_marker(image.pixelColor(int(round(x * scale)), int(30 * scale)))
