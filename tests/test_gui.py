"""GUI smoke tests (offscreen): the window builds, edits reach the sheet, and
a simulated series driven from the window updates every display."""

import time

import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication, QMessageBox     # noqa: E402

from fluffe import config as cfg                            # noqa: E402
from fluffe.cases import CaseSheet                          # noqa: E402
from fluffe.gui.dialogs import AttachmentDialog, SafeZoneDialog   # noqa: E402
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
    path = env.sheet([quick_case(), quick_case(heave_amp=700, heave_freq=0.5),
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


def test_window_loads_the_saved_state(window):
    assert window.table.rowCount() == 3
    assert window.table.columnCount() == len(window.sheet.headers)
    assert window.sim_box.isChecked() and window.wait_spin.value() == 0.1
    assert window.start_btn.isEnabled() and not window.stop_btn.isEnabled()


def test_editing_a_cell_updates_the_sheet(window):
    col = window.sheet.column("pitch_amp")
    window.table.item(0, col).setText("7.5")
    assert window.sheet.rows[0][col] == 7.5 and window.dirty
    assert window.windowTitle().endswith("*")
    assert window._save_sheet() and not window.dirty
    assert CaseSheet.load(window.path).rows[0][col] == 7.5


def test_add_duplicate_delete_rows(window):
    window.table.selectRow(0)
    window._add_row(duplicate=True)
    assert window.table.rowCount() == 4
    assert window.sheet.rows[3][window.sheet.column("pitch_amp")] == 3
    window.table.selectRow(3)
    window._delete_row()
    assert len(window.sheet.rows) == 3


def test_selecting_a_row_previews_its_waveforms(window):
    window.table.selectRow(0)
    window._preview_row(0)
    x, y = window.plots.rotation.curves[0].getData()        # pitch
    assert x[-1] == pytest.approx(0.5) and max(y) == pytest.approx(3.0, rel=1e-3)


def test_offline_check_flags_impossible_cases(app, window):
    window._check_cases()
    pump(app, lambda: window._checker is None)
    assert [window.sheet.get_flag(i, "error") for i in range(3)] == [0, 1, 0]
    assert "2 of 3" in window.status_box.toPlainText()


def test_simulated_series_from_the_window(app, window, env):
    window._start()
    assert window.running and window.stop_btn.isEnabled()
    assert not window.start_btn.isEnabled()
    pump(app, lambda: not window.running)
    assert [window.sheet.get_flag(i, "isDone") for i in range(3)] == [1, 0, 1]
    assert window.sheet.get_flag(1, "error") == 1
    assert window.progress._fraction == 1.0
    assert "Series complete" in window.status_box.toPlainText()
    assert len(env.files()) == 2
    x, y = window.plots.forces.curves[0].getData()
    assert len(x) > 100                                     # previous-case forces shown
    messages = [window.log.item(r, 3).text() for r in range(window.log.rowCount())]
    assert any("Not possible" in m for m in messages)
    assert window.log.item(0, 0).text().count(":") == 2     # time stamp


def test_stop_button_ends_the_series(app, window):
    col = window.sheet.column("n_periods")
    window.table.item(0, col).setText("40")
    window._start()
    pump(app, lambda: "Measuring" in window.status_box.toPlainText())
    assert window.table._running == 0
    window._stop()
    pump(app, lambda: not window.running)
    assert "Stopped" in window.status_box.toPlainText()
    assert window.sheet.get_flag(0, "isDone") == 0


def test_dialogs_write_back(app):
    zone = cfg.SafeZone()
    dialog = SafeZoneDialog(zone)
    dialog._spins["x_max"].setValue(700.0)
    dialog.confirm.setChecked(True)
    dialog.apply()
    assert zone.x_max == 700.0 and zone.confirmed is True
    att = cfg.Attachment()
    dialog = AttachmentDialog(att)
    dialog._spins["height_mm"].setValue(250.0)
    dialog.apply()
    assert att.height_mm == 250.0


def test_penguin_bar_paints(app):
    bar = PenguinProgress()
    bar.resize(400, 60)
    bar.set_fraction(1.7)
    assert bar._fraction == 1.0
    bar.set_fraction(0.4)
    bar.set_swimming(True)
    bar._tick()
    assert not bar.grab().isNull()
    bar.set_swimming(False)
