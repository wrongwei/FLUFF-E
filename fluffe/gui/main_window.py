"""
main_window.py -- the FLUFF-E window.

The window never touches hardware. Pressing Start hands a SeriesRequest to a
RunnerHandle (a separate process); a timer then polls the handle for events
and updates the table, status box, progress bar, graphs and log. Stop and
E-STOP only set flags that the runner acts on.
"""

from __future__ import annotations

import datetime as dt
import time
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (QCheckBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QGridLayout, QGroupBox, QHBoxLayout, QLabel,
                               QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit,
                               QPushButton, QSplitter, QVBoxLayout, QWidget)

from .. import config as cfg
from ..cases import CaseSheet, CaseError, write_template
from ..runner import SeriesRequest
from ..runner_process import RunnerHandle
from ..safety import MotionChecker
from ..series import SeriesFolder
from .dialogs import AttachmentDialog, SafeZoneDialog
from .plots import PlotPanel
from .widgets import CaseTable, LogTable, PenguinProgress

_SHEET_FILTER = "Spreadsheets (*.xlsx *.csv)"


def _hms(seconds: float) -> str:
    seconds = int(max(0, seconds))
    return f"{seconds // 3600:d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


class CheckWorker(QThread):
    """Runs the offline pre-check off the GUI thread."""
    result = Signal(int, list)          # row index, problems

    def __init__(self, sheet: CaseSheet, inertial: bool, config_dir, parent=None):
        super().__init__(parent)
        self.sheet, self.inertial, self.config_dir = sheet.copy(), inertial, config_dir

    def run(self):
        checker = MotionChecker(cfg.load(cfg.RigConfig, self.config_dir),
                                cfg.load(cfg.SafeZone, self.config_dir),
                                cfg.load(cfg.Attachment, self.config_dir))
        rig_problems = checker.check_rig()
        for i in range(len(self.sheet.rows)):
            if self.isInterruptionRequested():
                return
            if self.sheet.get_flag(i, "isDone") == 1:
                continue
            if rig_problems:
                problems = ["neutral pose not usable: " + "; ".join(rig_problems)]
            else:
                try:
                    problems = checker.check_case(self.sheet.parse_row(i),
                                                  self.inertial).problems
                except CaseError as e:
                    problems = [str(e)]
            self.result.emit(i, problems)


class MainWindow(QMainWindow):
    def __init__(self, config_dir=None, inline_runner=False):
        super().__init__()
        self.config_dir = config_dir
        self.state = cfg.load(cfg.GuiState, config_dir)
        self.rig_cfg = cfg.load(cfg.RigConfig, config_dir)
        self.sheet = None
        self.dirty = False
        self.handle = RunnerHandle(inline=inline_runner)
        self.running = False
        self._t_start = None
        self._checker = None
        self._in_poll = False

        self.setWindowTitle("FLUFF-E")
        self.resize(1560, 960)
        self._build()
        self._apply_state()
        self._set_running(False)

        self._poll = QTimer(self)
        self._poll.setInterval(50)
        self._poll.timeout.connect(self._on_poll)
        self._poll.start()

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------
    def _build(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        # --- files -----------------------------------------------------
        files = QGridLayout()
        self.sheet_edit = QLineEdit()
        self.sheet_edit.setReadOnly(True)
        self.sheet_edit.setPlaceholderText("Select the spreadsheet of test cases")
        self.out_edit = QLineEdit()
        self.out_edit.setReadOnly(True)
        self.out_edit.setPlaceholderText("Select the folder where data are saved")
        self.browse_sheet = QPushButton("Browse...")
        self.template_btn = QPushButton("New from template...")
        self.reload_btn = QPushButton("Reload")
        self.save_btn = QPushButton("Save")
        self.browse_out = QPushButton("Browse...")
        files.addWidget(QLabel("Spreadsheet"), 0, 0)
        files.addWidget(self.sheet_edit, 0, 1)
        for col, b in enumerate((self.browse_sheet, self.template_btn,
                                 self.reload_btn, self.save_btn), start=2):
            files.addWidget(b, 0, col)
        files.addWidget(QLabel("Data folder"), 1, 0)
        files.addWidget(self.out_edit, 1, 1)
        files.addWidget(self.browse_out, 1, 2)
        root.addLayout(files)
        self.browse_sheet.clicked.connect(self._choose_sheet)
        self.template_btn.clicked.connect(self._new_template)
        self.reload_btn.clicked.connect(lambda: self._load_sheet(self.state.spreadsheet))
        self.save_btn.clicked.connect(self._save_sheet)
        self.browse_out.clicked.connect(self._choose_output)

        # --- cases (left) ----------------------------------------------
        self.table = CaseTable()
        self.table.edited.connect(self._on_edit)
        self.table.row_selected.connect(self._preview_row)
        self.add_btn = QPushButton("Add case")
        self.dup_btn = QPushButton("Duplicate")
        self.del_btn = QPushButton("Delete")
        self.check_btn = QPushButton("Check cases")
        self.check_btn.setToolTip("Simulate every case and flag the ones that are "
                                  "not possible (no hardware is used)")
        row_buttons = QHBoxLayout()
        for b in (self.add_btn, self.dup_btn, self.del_btn):
            row_buttons.addWidget(b)
        key = QLabel("Row colours:  blue = running,  green = done,  "
                     "orange = not possible (error 1),  red = run-time error (error 2)")
        key.setStyleSheet("color: #666666;")
        row_buttons.addSpacing(12)
        row_buttons.addWidget(key)
        row_buttons.addStretch(1)
        row_buttons.addWidget(self.check_btn)
        self.add_btn.clicked.connect(lambda: self._add_row(False))
        self.dup_btn.clicked.connect(lambda: self._add_row(True))
        self.del_btn.clicked.connect(self._delete_row)
        self.check_btn.clicked.connect(self._check_cases)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.addWidget(self.table)
        left_layout.addLayout(row_buttons)

        # --- options + run controls (right) ----------------------------
        options = QGroupBox("Series options")
        form = QFormLayout(options)
        self.wait_spin = QDoubleSpinBox()
        self.wait_spin.setRange(0.0, 3600.0)
        self.wait_spin.setDecimals(1)
        self.wait_spin.setSuffix(" s")
        form.addRow("Wait between cases", self.wait_spin)
        self.inertial_box = QCheckBox("Include inertial measurements (repeat each case in air)")
        self.dry_box = QCheckBox("Let load cell dry between runs")
        self.pumps_box = QCheckBox("Stop pumps when the series ends")
        self.sim_box = QCheckBox("Simulate hardware (no arm, DAQ or pumps)")
        for box in (self.inertial_box, self.dry_box, self.pumps_box, self.sim_box):
            form.addRow(box)
        self.zone_btn = QPushButton("Safe zone...")
        self.att_btn = QPushButton("Attachment...")
        geometry_row = QHBoxLayout()
        geometry_row.addWidget(self.zone_btn)
        geometry_row.addWidget(self.att_btn)
        form.addRow(geometry_row)
        self.zone_btn.clicked.connect(self._edit_zone)
        self.att_btn.clicked.connect(self._edit_attachment)

        run_box = QGroupBox("Run")
        run_layout = QVBoxLayout(run_box)
        self.start_btn = QPushButton("Start series")
        self.stop_btn = QPushButton("Stop")
        self.estop_btn = QPushButton("E-STOP")
        self.start_btn.setMinimumHeight(40)
        self.stop_btn.setMinimumHeight(40)
        self.estop_btn.setMinimumHeight(40)
        self.stop_btn.setToolTip("Fade the motion out, return the arm to neutral "
                                 "and end the series")
        self.estop_btn.setToolTip("Halt the arm immediately, where it is")
        self.estop_btn.setStyleSheet(
            "QPushButton { background: #c62828; color: white; font-weight: bold; }"
            "QPushButton:disabled { background: #e3b7b7; }")
        buttons = QHBoxLayout()
        buttons.addWidget(self.start_btn, 2)
        buttons.addWidget(self.stop_btn, 2)
        buttons.addWidget(self.estop_btn, 1)
        run_layout.addLayout(buttons)
        self.start_btn.clicked.connect(self._start)
        self.stop_btn.clicked.connect(self._stop)
        self.estop_btn.clicked.connect(self._estop)

        self.status_box = QPlainTextEdit()
        self.status_box.setReadOnly(True)
        self.status_box.setMaximumHeight(78)
        self.status_box.setPlaceholderText("Status of the current case")
        run_layout.addWidget(self.status_box)
        times = QHBoxLayout()
        self.runtime_label = QLabel("Runtime 0:00:00")
        self.eta_label = QLabel("Remaining --:--:--")
        times.addWidget(self.runtime_label)
        times.addStretch(1)
        times.addWidget(self.eta_label)
        run_layout.addLayout(times)
        self.progress = PenguinProgress()
        run_layout.addWidget(self.progress)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.addWidget(options)
        right_layout.addWidget(run_box)
        right_layout.addStretch(1)

        top = QSplitter(Qt.Horizontal)
        top.addWidget(left)
        top.addWidget(right)
        top.setStretchFactor(0, 3)
        top.setStretchFactor(1, 2)

        # --- graphs and log --------------------------------------------
        self.plots = PlotPanel()
        self.log = LogTable()
        self.errors_only = QCheckBox("Errors and warnings only")
        self.errors_only.toggled.connect(self.log.set_errors_only)
        log_panel = QWidget()
        log_layout = QVBoxLayout(log_panel)
        log_layout.setContentsMargins(0, 0, 0, 0)
        log_head = QHBoxLayout()
        log_head.addWidget(QLabel("Log"))
        log_head.addStretch(1)
        log_head.addWidget(self.errors_only)
        log_layout.addLayout(log_head)
        log_layout.addWidget(self.log)

        split = QSplitter(Qt.Vertical)
        split.addWidget(top)
        split.addWidget(self.plots)
        split.addWidget(log_panel)
        split.setSizes([380, 300, 180])
        root.addWidget(split, 1)

    # ------------------------------------------------------------------
    # Saved state
    # ------------------------------------------------------------------
    def _apply_state(self):
        s = self.state
        self.out_edit.setText(s.output_dir)
        self.wait_spin.setValue(s.wait_s)
        self.inertial_box.setChecked(s.include_inertial)
        self.dry_box.setChecked(s.dry_between_runs)
        self.pumps_box.setChecked(s.stop_pumps_at_end)
        self.sim_box.setChecked(s.simulate)
        if s.spreadsheet and Path(s.spreadsheet).exists():
            self._load_sheet(s.spreadsheet)

    def _store_state(self):
        s = self.state
        s.output_dir = self.out_edit.text()
        s.wait_s = self.wait_spin.value()
        s.include_inertial = self.inertial_box.isChecked()
        s.dry_between_runs = self.dry_box.isChecked()
        s.stop_pumps_at_end = self.pumps_box.isChecked()
        s.simulate = self.sim_box.isChecked()
        cfg.save(s, self.config_dir)

    def _info(self, level, message, case=None):
        self.log.add(dt.datetime.now().strftime("%H:%M:%S"), case, level, message)

    # ------------------------------------------------------------------
    # Spreadsheet
    # ------------------------------------------------------------------
    def _choose_sheet(self):
        if not self._confirm_discard():
            return
        start = str(Path(self.state.spreadsheet).parent) if self.state.spreadsheet else ""
        path, _ = QFileDialog.getOpenFileName(self, "Select spreadsheet", start,
                                              _SHEET_FILTER)
        if path:
            self._load_sheet(path)

    def _new_template(self):
        if not self._confirm_discard():
            return
        path, _ = QFileDialog.getSaveFileName(self, "Create example spreadsheet",
                                              "series.xlsx", _SHEET_FILTER)
        if path:
            try:
                write_template(path)
            except OSError as e:
                QMessageBox.warning(self, "Template", str(e))
                return
            self._load_sheet(path)

    def _load_sheet(self, path):
        if not path:
            return
        try:
            sheet = CaseSheet.load(path)
        except Exception as e:
            QMessageBox.warning(self, "Spreadsheet", f"Could not load {path}:\n{e}")
            return
        self.sheet = sheet
        self.dirty = False
        self.state.spreadsheet = str(path)
        self.sheet_edit.setText(str(path))
        self.table.set_sheet(sheet)
        self._info("info", f"Loaded {Path(path).name}: {len(sheet.rows)} case(s).")
        missing = sheet.missing_columns()
        if missing:
            self._info("warning", "Spreadsheet has no column for: " + ", ".join(missing))
        if sheet.has_formulas:
            self._info("warning", "The spreadsheet contains formulas. Saving from "
                                  "here replaces them with their values.")
        self._update_title()
        self._set_running(self.running)

    def _save_sheet(self) -> bool:
        if self.sheet is None:
            return False
        if self.sheet.has_formulas and QMessageBox.question(
                self, "Save", "This spreadsheet contains formulas. Saving will "
                "replace them with their current values. Save anyway?"
                ) != QMessageBox.Yes:
            return False
        try:
            self.sheet.save()
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Save", str(e))
            return False
        self.sheet.has_formulas = False
        self.dirty = False
        self._update_title()
        return True

    def _confirm_discard(self) -> bool:
        if not self.dirty:
            return True
        return QMessageBox.question(
            self, "Unsaved changes",
            "Discard the unsaved changes to the case table?") == QMessageBox.Yes

    def _on_edit(self):
        self.dirty = True
        self._update_title()
        self._preview_row(self.table.currentRow())

    def _update_title(self):
        name = Path(self.state.spreadsheet).name if self.sheet is not None else ""
        self.setWindowTitle(f"FLUFF-E  {name}{' *' if self.dirty else ''}")

    def _add_row(self, duplicate: bool):
        if self.sheet is None:
            return
        row = self.table.currentRow()
        self.sheet.add_row(row if duplicate and row >= 0 else None)
        self.table.set_sheet(self.sheet)
        self.table.selectRow(len(self.sheet.rows) - 1)
        self._on_edit()

    def _delete_row(self):
        row = self.table.currentRow()
        if self.sheet is None or row < 0:
            return
        self.sheet.delete_row(row)
        self.table.set_sheet(self.sheet)
        self._on_edit()

    def _preview_row(self, row):
        """Show the waveforms of the selected row (when nothing is running)."""
        if self.running or self.sheet is None:
            return
        self._show_waveforms(row, running=False)

    def _show_waveforms(self, row, running):
        case = None
        if self.sheet is not None and 0 <= row < len(self.sheet.rows):
            try:
                case = self.sheet.parse_row(row)
            except CaseError:
                case = None
        self.plots.show_waveforms(case, self.rig_cfg.motion, running)

    # ------------------------------------------------------------------
    # Settings dialogs
    # ------------------------------------------------------------------
    def _choose_output(self):
        path = QFileDialog.getExistingDirectory(self, "Select data folder",
                                                self.out_edit.text())
        if path:
            self.out_edit.setText(path)

    def _edit_zone(self):
        zone = cfg.load(cfg.SafeZone, self.config_dir)
        dialog = SafeZoneDialog(zone, self)
        if dialog.exec():
            dialog.apply()
            cfg.save(zone, self.config_dir)
            self._info("info", "Safe zone saved to "
                       f"{cfg.config_path(cfg.SafeZone, self.config_dir)}.")

    def _edit_attachment(self):
        att = cfg.load(cfg.Attachment, self.config_dir)
        dialog = AttachmentDialog(att, self)
        if dialog.exec():
            dialog.apply()
            cfg.save(att, self.config_dir)
            self._info("info", "Attachment saved to "
                       f"{cfg.config_path(cfg.Attachment, self.config_dir)}.")

    # ------------------------------------------------------------------
    # Offline check
    # ------------------------------------------------------------------
    def _check_cases(self):
        if self.sheet is None or self._checker is not None:
            return
        self._bad = 0
        self._checked = 0
        self.check_btn.setEnabled(False)
        self.status_box.setPlainText("Checking cases (simulation only)...")
        self._checker = CheckWorker(self.sheet, self.inertial_box.isChecked(),
                                    self.config_dir, self)
        self._checker.result.connect(self._on_check_result)
        self._checker.finished.connect(self._on_check_done)
        self._checker.start()

    def _on_check_result(self, index, problems):
        if self.sheet is None or index >= len(self.sheet.rows):
            return
        self._checked += 1
        error = 1 if problems else 0
        if problems:
            self._bad += 1
            self._info("warning", "Not possible: " + "; ".join(problems), index + 1)
        if self.sheet.get_flag(index, "error") != error:
            self.table.set_flags(index, self.sheet.get_flag(index, "isDone"), error)
            self._on_edit()

    def _on_check_done(self):
        self._checker = None
        self.check_btn.setEnabled(not self.running)
        text = (f"Check complete: {self._checked - self._bad} of {self._checked} "
                f"case(s) are possible.")
        self.status_box.setPlainText(text)
        self._info("info" if not self._bad else "warning", text)

    # ------------------------------------------------------------------
    # Running
    # ------------------------------------------------------------------
    def _set_running(self, running: bool):
        self.running = running
        have_sheet = self.sheet is not None
        for w in (self.browse_sheet, self.template_btn, self.browse_out,
                  self.wait_spin, self.inertial_box, self.dry_box, self.pumps_box,
                  self.sim_box, self.zone_btn, self.att_btn):
            w.setEnabled(not running)
        for w in (self.reload_btn, self.save_btn, self.add_btn, self.dup_btn,
                  self.del_btn, self.check_btn, self.start_btn):
            w.setEnabled(not running and have_sheet)
        self.stop_btn.setEnabled(running)
        self.estop_btn.setEnabled(running)
        self.table.set_locked(running)
        self.progress.set_swimming(running)

    def _start(self):
        if self.sheet is None or self.running:
            return
        if not self.out_edit.text():
            QMessageBox.information(self, "Start", "Select a data folder first.")
            return
        if self.dirty:
            if QMessageBox.question(
                    self, "Start", "Save the changes to the spreadsheet and start?"
                    ) != QMessageBox.Yes or not self._save_sheet():
                return
        simulate = self.sim_box.isChecked()
        if not simulate and not cfg.load(cfg.SafeZone, self.config_dir).confirmed:
            QMessageBox.warning(
                self, "Safe zone",
                "The safe zone has not been confirmed. Open 'Safe zone...', check "
                "every value against the facility, tick the confirmation and save.")
            return

        # Existing data for this series: overwrite, append or cancel.
        mode = "new"
        folder = SeriesFolder(self.out_edit.text(), self.state.spreadsheet)
        if folder.exists():
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Question)
            box.setWindowTitle("Series folder exists")
            box.setText(f"A folder for series '{folder.name}' already exists in the "
                        f"data folder.")
            box.setInformativeText(
                "Overwrite: delete this series' data files and run every case.\n"
                "Append: keep them and run only the cases that are missing.")
            overwrite = box.addButton("Overwrite", QMessageBox.DestructiveRole)
            append = box.addButton("Append missing cases", QMessageBox.AcceptRole)
            box.addButton(QMessageBox.Cancel)
            box.setDefaultButton(append)
            box.exec()
            if box.clickedButton() is overwrite:
                mode = "overwrite"
            elif box.clickedButton() is append:
                mode = "append"
            else:
                return

        self._store_state()
        request = SeriesRequest(
            spreadsheet=self.state.spreadsheet, output_dir=self.out_edit.text(),
            mode=mode, wait_s=self.wait_spin.value(),
            include_inertial=self.inertial_box.isChecked(),
            dry_between_runs=self.dry_box.isChecked(),
            stop_pumps_at_end=self.pumps_box.isChecked(),
            simulate=simulate,
            config_dir=str(self.config_dir) if self.config_dir else None)
        self.handle.poll()                      # drop anything stale
        self.progress.set_fraction(0.0)
        self.eta_label.setText("Remaining --:--:--")
        self._t_start = time.perf_counter()
        self._info("info", f"Series '{folder.name}' started"
                           f"{' (SIMULATED hardware)' if simulate else ''}.")
        self.handle.start(request)
        self._set_running(True)

    def _stop(self):
        if self.running:
            self.handle.stop()
            self.stop_btn.setEnabled(False)
            self._info("warning", "Stop requested.")

    def _estop(self):
        if self.running:
            self.handle.estop()
            self._info("error", "EMERGENCY STOP requested.")

    # ------------------------------------------------------------------
    # Events from the runner
    # ------------------------------------------------------------------
    def _on_poll(self):
        if self.running and self._t_start is not None:
            self.runtime_label.setText(
                f"Runtime {_hms(time.perf_counter() - self._t_start)}")
        if self._in_poll:               # a question dialog is open
            return
        self._in_poll = True
        try:
            alive = self.handle.running     # sample first: no event can be missed
            for kind, data in self.handle.poll():
                getattr(self, f"_ev_{kind}", lambda d: None)(data)
            if self.running and not alive:
                # The runner ended without a 'finished' event (it crashed).
                self._ev_finished({"outcome": "error",
                                   "message": "The runner process ended unexpectedly."})
        finally:
            self._in_poll = False

    def _ev_log(self, d):
        self.log.add(d["time"], d["case"], d["level"], d["message"])

    def _ev_status(self, d):
        prefix = f"Case {d['case']:04d}: " if d.get("case") else ""
        self.status_box.setPlainText(prefix + d["text"])

    def _ev_flags(self, d):
        self.table.set_flags(d["index"], d["is_done"], d["error"])

    def _ev_case_started(self, d):
        self.table.set_running(d["index"])
        self._show_waveforms(d["index"], running=True)

    def _ev_case_finished(self, d):
        self.table.set_running(None)

    def _ev_case_data(self, d):
        self.plots.show_loads(d["number"], d["inertial"], d["t"], d["wrench"], d["units"])

    def _ev_progress(self, d):
        self.progress.set_fraction(d["fraction"])
        self.eta_label.setText(f"Remaining {_hms(d['remaining_s'])}")

    def _ev_ask(self, d):
        answer = QMessageBox.question(self, d["title"], d["text"],
                                      QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        self.handle.answer(d["id"], answer == QMessageBox.Yes)

    def _ev_finished(self, d):
        if not self.running:
            return
        self.table.set_running(None)
        self._set_running(False)
        if d["outcome"] == "completed":
            self.progress.set_fraction(1.0)
            self.eta_label.setText("Remaining 0:00:00")
        elif d["outcome"] in ("error", "estop"):
            QMessageBox.warning(self, "Series ended", d["message"] or d["outcome"])

    # ------------------------------------------------------------------
    def closeEvent(self, event):
        if self.running:
            if QMessageBox.question(
                    self, "Quit", "A series is running. Stop it (the arm returns "
                    "to neutral) and quit?") != QMessageBox.Yes:
                event.ignore()
                return
            self.handle.stop()
            deadline = time.perf_counter() + 120.0
            while self.handle.running and time.perf_counter() < deadline:
                for kind, data in self.handle.poll():
                    if kind == "ask":           # no more questions: decline
                        self.handle.answer(data["id"], False)
                time.sleep(0.05)
        if self._checker is not None:
            self._checker.requestInterruption()
            self._checker.wait(5000)
        if not self._confirm_discard():
            event.ignore()
            return
        self._store_state()
        event.accept()
