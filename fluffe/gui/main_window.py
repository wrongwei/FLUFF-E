"""
main_window.py -- the FLUFF-E window.

The window never touches hardware. Start, Zero load cell, Go to position,
Return to neutral, Set flume speed and Neutral position each hand a request
to a RunnerHandle (a separate process); a timer then polls the handle for events and updates the table,
status box, progress bar, graphs and log. Stop and E-STOP only set flags that
the running job acts on.

Every log line is also appended to logs/fluffe_YYYY-MM-DD.log beside the
config folder, so an error can still be read after the window is closed.
"""

from __future__ import annotations

import datetime as dt
import time
from pathlib import Path

from PySide6.QtCore import QRegularExpression, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QRegularExpressionValidator
from PySide6.QtWidgets import (QCheckBox, QDoubleSpinBox, QFileDialog, QGridLayout,
                               QGroupBox, QHBoxLayout, QInputDialog, QLabel, QLineEdit,
                               QMainWindow, QMessageBox, QPlainTextEdit, QPushButton,
                               QSplitter, QVBoxLayout, QWidget)

from .. import config as cfg
from ..cases import CaseSheet, CaseError, write_template
from ..estimate import SeriesOptions, series_seconds
from ..geometry import RigGeometry
from ..flume import setting_to_speed
from ..runner import (FlumeRequest, MoveRequest, NeutralRequest, SeriesRequest,
                      ZeroRequest, describe_position)
from ..runner_process import RunnerHandle
from ..safety import MotionChecker
from ..series import SeriesFolder, clean_addendum
from .dialogs import AttachmentDialog, GoToDialog, SafeZoneDialog
from .plots import PlotPanel
from .widgets import CaseTable, LogTable, PenguinProgress

_SHEET_FILTER = "Spreadsheets (*.xlsx *.csv)"
_JOB_TITLES = {"series": "Series ended", "zero": "Zero load cell", "move": "Arm move",
               "flume": "Flume", "neutral": "Neutral position"}


def _hms(seconds: float) -> str:
    seconds = int(max(0, seconds))
    return f"{seconds // 3600:d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


class CheckWorker(QThread):
    """Runs the offline pre-check off the GUI thread."""
    result = Signal(int, list)          # row index, problems
    note = Signal(str)                  # a warning about the rig as a whole

    def __init__(self, sheet: CaseSheet, inertial: bool, config_dir, parent=None):
        super().__init__(parent)
        self.sheet, self.inertial, self.config_dir = sheet.copy(), inertial, config_dir

    def run(self):
        checker = MotionChecker(cfg.load(cfg.RigConfig, self.config_dir),
                                cfg.load(cfg.SafeZone, self.config_dir),
                                cfg.load(cfg.Attachment, self.config_dir))
        rig_problems = checker.check_rig()
        if not rig_problems:
            for warning in checker.warnings():
                self.note.emit(warning)
        for i in range(len(self.sheet.rows)):
            if self.isInterruptionRequested():
                return
            if self.sheet.get_flag(i, "isDone") == 1:
                continue
            if rig_problems:
                problems = ["rig settings not usable: " + "; ".join(rig_problems)]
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
        self.job = None                 # "series" | "zero" | "move" | "flume" while running
        self._flume_hz = 0.0            # last motor speed entered by hand
        self.zero = None                # last manual zero: {volts, name, time}
        self._goto_values = [0.0] * 6
        self._geo = None                # cached geometry, for the time estimate
        self._t_start = None
        self._checker = None
        self._in_poll = False

        self.setWindowTitle("FLUFF-E")
        self.resize(1600, 980)
        self._build()
        self._apply_state()
        self._set_running(False)
        self._update_estimate()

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

        # --- options (right) -------------------------------------------
        options = QGroupBox("Series options")
        grid = QGridLayout(options)
        self.wait_spin = QDoubleSpinBox()
        self.wait_spin.setRange(0.0, 3600.0)
        self.wait_spin.setDecimals(1)
        self.wait_spin.setSuffix(" s")
        self.rate_spin = QDoubleSpinBox()
        self.rate_spin.setRange(10.0, 20000.0)
        self.rate_spin.setDecimals(0)
        self.rate_spin.setSingleStep(100.0)
        self.rate_spin.setSuffix(" Hz")
        self.rate_spin.setToolTip(
            "Sampling rate of the load cell, on the DAQ's hardware clock. The "
            "arm's position is read back more slowly (about 100 Hz) and "
            "interpolated onto these sample times.")
        self.addendum_edit = QLineEdit()
        self.addendum_edit.setMaxLength(40)
        self.addendum_edit.setPlaceholderText("optional")
        self.addendum_edit.setValidator(QRegularExpressionValidator(
            QRegularExpression(r"[A-Za-z0-9_\-]*"), self))
        self.addendum_edit.setToolTip("Inserted in every data-file name: "
                                      "series_<addendum>_0001_...")
        self.inertial_box = QCheckBox("Include inertial measurements (repeat each case in air)")
        self.dry_box = QCheckBox("Let load cell dry between runs")
        self.auto_zero_box = QCheckBox("Auto zero at the start of the series")
        self.auto_zero_box.setToolTip(
            "Stop the flume, lower the propulsor to each immersion used in the "
            "series and zero the load cell there before the first case")
        self.sim_box = QCheckBox("Simulate hardware (no arm, DAQ or pumps)")
        self.zero_btn = QPushButton("Zero load cell")
        self.zero_btn.setToolTip("Average the load cell for a few seconds where it "
                                 "is now and use the result as the zero offsets")
        self.zero_label = QLabel()
        self.zero_clear = QPushButton("Clear")
        self.zero_clear.setToolTip("Forget the zero: record loads without offsets")
        self.zone_btn = QPushButton("Safe zone...")
        self.att_btn = QPushButton("Attachment...")
        self.neutral_pos_btn = QPushButton("Neutral position...")
        self.neutral_pos_btn.setToolTip(
            "Show where the arm parks, and make the arm's current position the "
            "neutral position")
        for row, (label, field, box) in enumerate((
                ("Wait between cases", self.wait_spin, self.inertial_box),
                ("Sampling rate", self.rate_spin, self.dry_box),
                ("File-name addendum", self.addendum_edit, self.auto_zero_box))):
            grid.addWidget(QLabel(label), row, 0)
            grid.addWidget(field, row, 1)
            grid.addWidget(box, row, 2)
        zero_row = QHBoxLayout()
        zero_row.addWidget(self.zero_label, 1)
        zero_row.addWidget(self.zero_clear)
        grid.addWidget(self.zero_btn, 3, 0)
        grid.addLayout(zero_row, 3, 1)
        grid.addWidget(self.sim_box, 3, 2)
        grid.addWidget(self.zone_btn, 4, 0)
        grid.addWidget(self.att_btn, 4, 1)
        grid.addWidget(self.neutral_pos_btn, 4, 2)
        self.neutral_pos_btn.clicked.connect(self._neutral_position)
        grid.setColumnStretch(1, 1)
        self.zone_btn.clicked.connect(self._edit_zone)
        self.att_btn.clicked.connect(self._edit_attachment)
        self.zero_btn.clicked.connect(self._zero)
        self.zero_clear.clicked.connect(self._clear_zero)
        self.wait_spin.valueChanged.connect(self._update_estimate)
        for box in (self.inertial_box, self.dry_box, self.auto_zero_box):
            box.toggled.connect(self._update_estimate)

        # --- run controls (right) --------------------------------------
        run_box = QGroupBox("Run")
        run_layout = QVBoxLayout(run_box)
        self.start_btn = QPushButton("Start series")
        self.stop_btn = QPushButton("Stop")
        self.estop_btn = QPushButton("E-STOP")
        self.start_btn.setMinimumHeight(40)
        self.stop_btn.setMinimumHeight(40)
        self.estop_btn.setMinimumHeight(40)
        self.stop_btn.setToolTip("Series: fade the motion out, return the arm to "
                                 "neutral and end the series. Manual move: halt "
                                 "the arm where it is.")
        self.estop_btn.setToolTip("Halt the arm immediately, where it is, and "
                                  "stop the flume. With nothing running: stop "
                                  "the flume.")
        self.estop_btn.setStyleSheet(
            "QPushButton { background: #c62828; color: white; font-weight: bold; }"
            "QPushButton:disabled { background: #e3b7b7; }")
        buttons = QHBoxLayout()
        buttons.addWidget(self.start_btn, 2)
        buttons.addWidget(self.stop_btn, 2)
        buttons.addWidget(self.estop_btn, 1)
        run_layout.addLayout(buttons)
        self.goto_btn = QPushButton("Go to position...")
        self.goto_btn.setToolTip("Move the propulsor slowly to a position you "
                                 "enter (simulated first) and hold it there")
        self.neutral_btn = QPushButton("Return to neutral")
        self.neutral_btn.setToolTip("Move the arm slowly to the neutral pose: "
                                    "propulsor out of the water, centred")
        self.flume_btn = QPushButton("Set flume speed...")
        self.flume_btn.setToolTip("Set the pump motor speed (Hz) by hand")
        manual = QHBoxLayout()
        manual.addWidget(self.goto_btn)
        manual.addWidget(self.neutral_btn)
        manual.addWidget(self.flume_btn)
        run_layout.addLayout(manual)
        self.start_btn.clicked.connect(self._start)
        self.stop_btn.clicked.connect(self._stop)
        self.estop_btn.clicked.connect(self._estop)
        self.goto_btn.clicked.connect(self._goto)
        self.neutral_btn.clicked.connect(self._return_neutral)
        self.flume_btn.clicked.connect(self._set_flume)

        self.status_box = QPlainTextEdit()
        self.status_box.setReadOnly(True)
        self.status_box.setMaximumHeight(62)
        self.status_box.setPlaceholderText("Status of the current case")
        run_layout.addWidget(self.status_box)
        times = QHBoxLayout()
        self.runtime_label = QLabel()
        self.cases_label = QLabel()
        self.eta_label = QLabel()
        times.addWidget(self.runtime_label)
        times.addStretch(1)
        times.addWidget(self.cases_label)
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
        split.setSizes([420, 290, 170])
        root.addWidget(split, 1)

    # ------------------------------------------------------------------
    # Saved state
    # ------------------------------------------------------------------
    def _apply_state(self):
        s = self.state
        self.out_edit.setText(s.output_dir)
        self.wait_spin.setValue(s.wait_s)
        self.rate_spin.setValue(s.sample_rate_hz)
        self.addendum_edit.setText(clean_addendum(s.addendum))
        self.inertial_box.setChecked(s.include_inertial)
        self.dry_box.setChecked(s.dry_between_runs)
        self.auto_zero_box.setChecked(s.auto_zero)
        self.sim_box.setChecked(s.simulate)
        self.plots.set_phase_average(s.phase_average)
        self._show_zero()
        if s.spreadsheet and Path(s.spreadsheet).exists():
            self._load_sheet(s.spreadsheet)

    def _store_state(self):
        s = self.state
        s.output_dir = self.out_edit.text()
        s.wait_s = self.wait_spin.value()
        s.sample_rate_hz = self.rate_spin.value()
        s.addendum = self.addendum_edit.text()
        s.include_inertial = self.inertial_box.isChecked()
        s.dry_between_runs = self.dry_box.isChecked()
        s.auto_zero = self.auto_zero_box.isChecked()
        s.simulate = self.sim_box.isChecked()
        s.phase_average = self.plots.phase_average
        cfg.save(s, self.config_dir)

    def _info(self, level, message, case=None):
        self._log_line(dt.datetime.now().strftime("%H:%M:%S"), case, level, message)

    def _log_line(self, time_text, case, level, message):
        """Show a log line and append it to today's log file."""
        self.log.add(time_text, case, level, message)
        try:
            folder = Path(self.config_dir or cfg.CONFIG_DIR).parent / "logs"
            folder.mkdir(parents=True, exist_ok=True)
            with open(folder / f"fluffe_{dt.date.today():%Y-%m-%d}.log", "a",
                      encoding="utf-8") as f:
                number = "" if case is None else f"{case:04d}"
                f.write(f"{time_text}\t{number}\t{level}\t{message}\n")
        except OSError:
            pass                        # a full or read-only disk must not stop a run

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
        for problem in sheet.problems():
            self._info("warning", "This spreadsheet cannot be run: " + problem + ".")
        if sheet.has_formulas:
            self._info("warning", "The spreadsheet contains formulas. Saving from "
                                  "here replaces them with their values.")
        self._update_title()
        self._set_running(self.running)
        self._update_estimate()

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
        """The case table changed (cell edit, row added or removed, flag set)."""
        self.dirty = True
        self._update_title()
        self._preview_row(self.table.currentRow())
        self._update_estimate()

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
    # Run-time estimate
    # ------------------------------------------------------------------
    def _geometry(self) -> RigGeometry:
        if self._geo is None:
            self._geo = RigGeometry(self.rig_cfg, cfg.load(cfg.SafeZone, self.config_dir),
                                    cfg.load(cfg.Attachment, self.config_dir))
        return self._geo

    def _options(self) -> SeriesOptions:
        return SeriesOptions(self.wait_spin.value(), self.inertial_box.isChecked(),
                             self.dry_box.isChecked(), self.auto_zero_box.isChecked())

    def _update_estimate(self, *_):
        """Refresh the estimated run time and case count (when nothing is running)."""
        if self.running:
            return
        self.eta_label.setText("")
        if self.sheet is None:
            self.runtime_label.setText("Estimated runtime --:--:--")
            self.cases_label.setText("No spreadsheet")
            return
        cases, n_to_run = [], 0
        for i in range(len(self.sheet.rows)):
            if self.sheet.get_flag(i, "isDone") == 1:
                continue
            n_to_run += 1
            try:
                case = self.sheet.parse_row(i)
            except CaseError:
                continue
            if case.ref_freq > 0 and case.n_periods > 0:
                cases.append(case)
        try:
            per_case, zero_s = series_seconds(cases, self._geometry(), self.rig_cfg,
                                              self._options())
            text = _hms(sum(per_case) + zero_s)
        except Exception:               # settings that make no geometric sense
            text = "--:--:--"
        total = len(self.sheet.rows)
        self.runtime_label.setText(f"Estimated runtime {text}")
        self.cases_label.setText(
            f"{n_to_run} case{'s' if n_to_run != 1 else ''} to run"
            + (f" (of {total})" if n_to_run != total else ""))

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
        dialog = SafeZoneDialog(zone, self.config_dir, self)
        if dialog.exec():
            dialog.apply()
            cfg.save(zone, self.config_dir)
            self._geo = None
            self._update_estimate()
            self._info("info", "Safe zone saved to "
                       f"{cfg.config_path(cfg.SafeZone, self.config_dir)}.")

    def _edit_attachment(self):
        att = cfg.load(cfg.Attachment, self.config_dir)
        dialog = AttachmentDialog(att, self.config_dir, self)
        if dialog.exec():
            dialog.apply()
            cfg.save(att, self.config_dir)
            self._geo = None
            self._update_estimate()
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
        self._checker.note.connect(lambda text: self._info("warning", text))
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
    # Starting jobs
    # ------------------------------------------------------------------
    def _set_running(self, running: bool, job: str = None):
        self.running = running
        self.job = job if running else None
        have_sheet = self.sheet is not None
        for w in (self.browse_sheet, self.template_btn, self.browse_out,
                  self.wait_spin, self.rate_spin, self.addendum_edit,
                  self.inertial_box, self.dry_box, self.auto_zero_box,
                  self.sim_box, self.zone_btn, self.att_btn, self.neutral_pos_btn,
                  self.zero_btn, self.goto_btn, self.neutral_btn, self.flume_btn):
            w.setEnabled(not running)
        self.zero_clear.setEnabled(not running and self.zero is not None)
        for w in (self.reload_btn, self.save_btn, self.add_btn, self.dup_btn,
                  self.del_btn, self.check_btn, self.start_btn):
            w.setEnabled(not running and have_sheet)
        self.stop_btn.setEnabled(running)
        self.estop_btn.setEnabled(True)         # always available
        self.table.set_locked(running)
        self.progress.set_swimming(running and job == "series")

    def _ready_for_hardware(self) -> bool:
        """Real hardware needs a confirmed safe zone."""
        if self.sim_box.isChecked():
            return True
        if cfg.load(cfg.SafeZone, self.config_dir).confirmed:
            return True
        QMessageBox.warning(
            self, "Safe zone",
            "The safe zone has not been confirmed. Open 'Safe zone...', check "
            "every value against the facility, tick the confirmation and save.")
        return False

    def _launch(self, job: str, request):
        self.handle.poll()                      # drop anything stale
        self._t_start = time.perf_counter()
        self.handle.start(request)
        self._set_running(True, job)

    def _config_arg(self):
        return str(self.config_dir) if self.config_dir else None

    def _start(self):
        if self.sheet is None or self.running:
            return
        if not self.out_edit.text():
            QMessageBox.information(self, "Start", "Select a data folder first.")
            return
        problems = self.sheet.problems()
        if problems:
            QMessageBox.warning(self, "Spreadsheet",
                                "This spreadsheet cannot be run: " + "; ".join(problems) + ".")
            return
        if self.dirty:
            if QMessageBox.question(
                    self, "Start", "Save the changes to the spreadsheet and start?"
                    ) != QMessageBox.Yes or not self._save_sheet():
                return
        if not self._ready_for_hardware():
            return
        simulate = self.sim_box.isChecked()
        addendum = clean_addendum(self.addendum_edit.text())

        folder = SeriesFolder(self.out_edit.text(), self.state.spreadsheet, addendum)
        mode = self._existing_series_mode(folder)
        if mode is None:
            return

        self._store_state()
        request = SeriesRequest(
            spreadsheet=self.state.spreadsheet, output_dir=self.out_edit.text(),
            mode=mode, wait_s=self.wait_spin.value(),
            include_inertial=self.inertial_box.isChecked(),
            dry_between_runs=self.dry_box.isChecked(),
            auto_zero=self.auto_zero_box.isChecked(),
            simulate=simulate, config_dir=self._config_arg(),
            addendum=addendum, sample_rate_hz=self.rate_spin.value(),
            zero_volts=self.zero["volts"] if self.zero else None,
            zero_source=self.zero["name"] if self.zero else "")
        self.progress.set_fraction(0.0)
        self.runtime_label.setText("Runtime 0:00:00")
        self.cases_label.setText("Preparing")
        self.eta_label.setText("Remaining --:--:--")
        self._info("info", f"Series '{folder.prefix}' started"
                           f"{' (SIMULATED hardware)' if simulate else ''}.")
        self._launch("series", request)

    def _existing_series_mode(self, folder: SeriesFolder):
        """
        How to treat data already in the series folder: "new" if there is no
        folder yet, else the user's choice of "overwrite" or "append", or
        None to cancel.
        """
        if not folder.exists():
            return "new"
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Question)
        box.setWindowTitle("Series folder exists")
        box.setText(f"A folder for series '{folder.name}' already exists in the "
                    f"data folder.")
        box.setInformativeText(
            f"Overwrite: delete the data files named {folder.prefix}_... and run "
            "every case.\n"
            "Append: keep them and run only the cases that are missing.")
        overwrite = box.addButton("Overwrite", QMessageBox.DestructiveRole)
        append = box.addButton("Append missing cases", QMessageBox.AcceptRole)
        box.addButton(QMessageBox.Cancel)
        box.setDefaultButton(append)
        box.exec()
        if box.clickedButton() is overwrite:
            return "overwrite"
        if box.clickedButton() is append:
            return "append"
        return None

    def _zero(self):
        """Zero load cell: average where it is now (DAQ only; nothing moves)."""
        if self.running:
            return
        if not self.out_edit.text():
            QMessageBox.information(self, "Zero load cell",
                                    "Select a data folder first: the zero is saved "
                                    "in its 'Zeros' subfolder.")
            return
        self._store_state()
        self._info("info", "Zeroing the load cell"
                           f"{' (SIMULATED hardware)' if self.sim_box.isChecked() else ''}.")
        self._launch("zero", ZeroRequest(
            output_dir=self.out_edit.text(), simulate=self.sim_box.isChecked(),
            config_dir=self._config_arg(), sample_rate_hz=self.rate_spin.value()))

    def _clear_zero(self):
        self.zero = None
        self._show_zero()
        self._set_running(self.running, self.job)
        self._info("info", "Load-cell zero cleared: loads are recorded without offsets.")

    def _show_zero(self, text: str = None):
        if text is None:
            text = (f"Zero: {self.zero['time']} ({self.zero['name']})" if self.zero
                    else "Zero: none")
        self.zero_label.setText(text)
        self.zero_label.setToolTip(text)

    def _goto(self):
        """Go to position: ask where, then hand the move to the runner."""
        if self.running:
            return
        dialog = GoToDialog(self._goto_values, self)
        if not dialog.exec():
            return
        self._goto_values = dialog.values()
        if not self._ready_for_hardware():
            return
        self._store_state()
        self._info("info", f"Go to position: {describe_position(self._goto_values)}"
                           f"{' (SIMULATED hardware)' if self.sim_box.isChecked() else ''}.")
        self._launch("move", MoveRequest(
            target=list(self._goto_values), simulate=self.sim_box.isChecked(),
            config_dir=self._config_arg()))

    def _return_neutral(self):
        if self.running or not self._ready_for_hardware():
            return
        self._store_state()
        self._info("info", "Return to neutral"
                           f"{' (SIMULATED hardware)' if self.sim_box.isChecked() else ''}.")
        self._launch("move", MoveRequest(
            target=None, simulate=self.sim_box.isChecked(),
            config_dir=self._config_arg()))

    # ------------------------------------------------------------------
    # Neutral position
    # ------------------------------------------------------------------
    def _reload_rig(self):
        """rig.json changed on disk (the neutral position lives there)."""
        self.rig_cfg = cfg.load(cfg.RigConfig, self.config_dir)
        self._geo = None
        self._update_estimate()

    def describe_neutral(self) -> str:
        try:
            geo = self._geometry()
            x, y, z = geo.to_lab(geo.neutral_pose()[:3])
            tip = geo.tip_immersion_at_neutral_mm()
        except Exception as e:
            return f"The neutral position cannot be worked out from the settings: {e}"
        source = ("It was set from the arm's position." if geo.neutral_is_taught else
                  "This is the default: straight above the zero position, high enough "
                  "for the propulsor to clear the water, or as high as the ceiling "
                  "allows.")
        tip_text = (f"{-tip:.0f} mm above the water" if tip <= 0
                    else f"{tip:.0f} mm UNDER water")
        return (f"The arm parks with the load cell at x {x:.0f}, y {y:.0f}, z {z:.0f} mm "
                f"(lab frame), propulsor upright, its tip {tip_text}. {source}")

    def _ask_neutral_choice(self):
        """Show the neutral position. Returns "teach", "default" or None."""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Information)
        box.setWindowTitle("Neutral position")
        box.setText(self.describe_neutral())
        box.setInformativeText(
            "The neutral position is where the arm starts from, returns to after "
            "a series, and goes when stopped.\n\n"
            "'Use the arm's current position' reads where the arm is now and, if "
            "the safety checks accept it, parks there from now on. The arm is not "
            "moved. The propulsor must be upright.")
        teach = box.addButton("Use the arm's current position", QMessageBox.AcceptRole)
        default = box.addButton("Use the default", QMessageBox.ResetRole)
        box.addButton(QMessageBox.Close)
        box.exec()
        if box.clickedButton() is teach:
            return "teach"
        if box.clickedButton() is default:
            return "default"
        return None

    def _neutral_position(self):
        if self.running:
            return
        choice = self._ask_neutral_choice()
        if choice == "default":
            rig = cfg.load(cfg.RigConfig, self.config_dir)
            rig.arm.neutral_joints_deg = None
            cfg.save(rig, self.config_dir)
            self._reload_rig()
            self._info("info", "Neutral position back to the default. "
                               + self.describe_neutral())
        elif choice == "teach" and self._ready_for_hardware():
            self._store_state()
            self._info("info", "Neutral position: reading where the arm is"
                       + (" (SIMULATED hardware)." if self.sim_box.isChecked() else "."))
            self._launch("neutral", NeutralRequest(
                simulate=self.sim_box.isChecked(), config_dir=self._config_arg()))

    def _ask_motor_hz(self):
        """Ask for a pump motor speed. Returns Hz, or None if cancelled."""
        flume = self.rig_cfg.flume
        top = flume.max_setting / 100.0
        hz, ok = QInputDialog.getDouble(
            self, "Set flume speed",
            f"Motor speed for the pumps, 0 to {top:g} Hz (0 stops the flume).\n"
            f"40 Hz is about {setting_to_speed(4000, flume):g} cm/s.",
            self._flume_hz, 0.0, top, 2)
        return hz if ok else None

    def _set_flume(self):
        """Set flume speed: ask for the motor speed, hand it to the runner."""
        if self.running:
            return
        hz = self._ask_motor_hz()
        if hz is None:
            return
        self._flume_hz = hz
        self._launch_flume(hz, f"Set flume speed: {hz:g} Hz")

    def _launch_flume(self, hz: float, note: str):
        self._store_state()
        self._info("info", note
                   + (" (SIMULATED hardware)." if self.sim_box.isChecked() else "."))
        self._launch("flume", FlumeRequest(
            motor_hz=hz, simulate=self.sim_box.isChecked(),
            config_dir=self._config_arg()))

    def _stop(self):
        if self.running:
            self.handle.stop()
            self.stop_btn.setEnabled(False)
            self._info("warning", "Stop requested.")

    def _estop(self):
        """Running: the job halts the arm and stops the flume. Idle: stop the flume."""
        self._info("error", "EMERGENCY STOP requested.")
        if self.running:
            self.handle.estop()
        else:
            self._launch_flume(0.0, "Emergency stop with nothing running: "
                                    "stopping the flume")

    # ------------------------------------------------------------------
    # Events from the runner
    # ------------------------------------------------------------------
    def _on_poll(self):
        if self.running and self.job == "series" and self._t_start is not None:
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
                self._ev_finished({"outcome": "error", "job": self.job,
                                   "message": "The runner process ended unexpectedly."})
        finally:
            self._in_poll = False

    def _ev_log(self, d):
        self._log_line(d["time"], d["case"], d["level"], d["message"])

    def _ev_status(self, d):
        prefix = f"Case {d['case']:04d}: " if d.get("case") else ""
        self.status_box.setPlainText(prefix + d["text"])

    def _ev_flags(self, d):
        self.table.set_flags(d["index"], d["is_done"], d["error"])

    def _ev_case_started(self, d):
        self.table.set_running(d["index"])
        self._show_waveforms(d["index"], running=True)
        self.cases_label.setText(f"Case {d['k']} of {d['n']}")

    def _ev_case_finished(self, d):
        self.table.set_running(None)

    def _ev_case_data(self, d):
        self.plots.show_loads(d)

    def _ev_progress(self, d):
        self.progress.set_fraction(d["fraction"])
        self.eta_label.setText(f"Remaining {_hms(d['remaining_s'])}")
        if d.get("n_cases") and not d.get("case_k"):
            self.cases_label.setText(f"{d['n_cases']} cases: zeroing")

    def _ev_zero(self, d):
        if self.job == "zero":          # the Zero button: keep it for later series
            self.zero = {"volts": d["volts"][0], "name": d["name"], "time": d["time"]}
            self._show_zero()
        else:                           # an auto zero belongs to its series only
            self._show_zero(f"Zero: auto, {d['time']} ({d['name']})")

    def _ev_ask(self, d):
        answer = QMessageBox.question(self, d["title"], d["text"],
                                      QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        self.handle.answer(d["id"], answer == QMessageBox.Yes)

    def _ev_finished(self, d):
        if not self.running:
            return
        job = d.get("job") or self.job
        elapsed = time.perf_counter() - self._t_start if self._t_start else 0.0
        self.table.set_running(None)
        self._set_running(False)
        if job == "series" and d["outcome"] == "completed":
            self.progress.set_fraction(1.0)
        if d["outcome"] in ("error", "estop"):
            QMessageBox.warning(self, _JOB_TITLES.get(job, "Ended"),
                                d["message"] or d["outcome"])
        if job == "neutral":
            self._reload_rig()
        self._update_estimate()
        if job == "series":
            self.eta_label.setText(f"Last series ran {_hms(elapsed)}")

    # ------------------------------------------------------------------
    def closeEvent(self, event):
        if self.running:
            if QMessageBox.question(
                    self, "Quit", "The rig is busy. Stop it (after a series the arm "
                    "returns to neutral) and quit?") != QMessageBox.Yes:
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
