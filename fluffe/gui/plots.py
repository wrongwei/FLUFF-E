"""
plots.py -- the four graphs and the mean-load table.

Graphs:  demanded waveforms of the current case (translation, rotation; one
         period) and the loads of the previous case (forces, moments), shown
         either as the full time history or phase-averaged over the measured
         periods.
Table:   mean force and moment of the previous case.

Each graph has one y-axis and three series in a fixed colour order, named in
a legend line under the title (outside the plot area, so it never covers
data). Colours are the first three slots of a palette checked for
colour-vision-deficiency separation on a white background.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QGridLayout, QHeaderView,
                               QLabel, QTableWidget, QTableWidgetItem, QVBoxLayout,
                               QWidget)

from ..cases import Case, ROT_DOFS, TRANS_DOFS, DOFS
from ..config import MotionConfig
from ..hardware.calibration import AXES
from ..motion import MotionPlan

_SERIES = ("#257de0", "#f47230", "#00b894")     # fixed order, never cycled
_TEXT, _MUTED, _GRID = "#191919", "#666666", "#d9d9d9"

pg.setConfigOptions(antialias=True, background="w", foreground=_TEXT)


class _Graph(pg.PlotWidget):
    """One graph with three named curves."""

    def __init__(self, names, x_label, y_label):
        super().__init__()
        self.setMenuEnabled(False)
        self.showGrid(x=True, y=True, alpha=0.25)
        self.setLabel("bottom", x_label, color=_MUTED)
        self.setLabel("left", y_label, color=_MUTED)
        for axis in ("left", "bottom"):         # plain numbers, no "(x0.001)"
            self.getAxis(axis).enableAutoSIPrefix(False)
        # Legend: a coloured swatch beside each name, names in the text colour.
        self._legend = "&nbsp;&nbsp;&nbsp;".join(
            f'<span style="color:{colour}">&#9644;</span> {name}'
            for name, colour in zip(names, _SERIES))
        self.curves = [self.plot([], [], pen=pg.mkPen(colour, width=2), name=name)
                       for name, colour in zip(names, _SERIES)]

    def set_data(self, x, columns, title):
        self.title_text = title
        self.setTitle(f"{title}<br>{self._legend}", color=_TEXT, size="10pt")
        for curve, y in zip(self.curves, columns):
            curve.setData(x, y)
        self.enableAutoRange()

    def clear_data(self, title):
        self.set_data([], [[], [], []], title)


class LoadSummary(QWidget):
    """View selector for the load graphs and the table of mean loads."""

    view_changed = Signal(bool)         # True = phase average

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 0, 0, 0)
        layout.addWidget(QLabel("Force and moment graphs"))
        self.view = QComboBox()
        self.view.addItems(["Time history", "Phase average"])
        self.view.setToolTip("Full time history of the measured periods, or the "
                             "average over them against the phase of the cycle")
        self.view.currentIndexChanged.connect(lambda i: self.view_changed.emit(i == 1))
        layout.addWidget(self.view)
        self.title = QLabel("Mean loads: no case yet")
        self.title.setWordWrap(True)
        layout.addSpacing(6)
        layout.addWidget(self.title)
        self.table = QTableWidget(6, 2)
        self.table.setHorizontalHeaderLabels(["Load", "Mean"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.NoSelection)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.set_means(None, ("N", "N-m"))
        layout.addWidget(self.table, 1)
        self.setFixedWidth(190)

    def set_means(self, means, units):
        for row, axis in enumerate(AXES):
            unit = units[0] if row < 3 else units[1]
            value = "" if means is None else f"{means[row]:.4g}"
            for col, text in enumerate((f"{axis} ({unit})", value)):
                item = QTableWidgetItem(text)
                item.setTextAlignment((Qt.AlignRight if col else Qt.AlignLeft)
                                      | Qt.AlignVCenter)
                self.table.setItem(row, col, item)

    def mean_text(self, row: int) -> str:
        return self.table.item(row, 1).text()


class PlotPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.translation = _Graph(TRANS_DOFS, "time (s)", "displacement (mm)")
        self.rotation = _Graph(ROT_DOFS, "time (s)", "angle (deg)")
        self.forces = _Graph(("Fx", "Fy", "Fz"), "time (s)", "force (N)")
        self.moments = _Graph(("Tx", "Ty", "Tz"), "time (s)", "moment (N-m)")
        self.summary = LoadSummary()
        self.summary.view_changed.connect(self.set_phase_average)
        layout = QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        for col, graph in enumerate((self.translation, self.rotation,
                                     self.forces, self.moments)):
            layout.addWidget(graph, 0, col)
            layout.setColumnStretch(col, 1)
        layout.addWidget(self.summary, 0, 4)
        self._loads = None              # last 'case_data' event
        self._phase_average = False
        self.clear_waveforms()
        self._draw_loads()

    # ------------------------------------------------------------------
    def clear_waveforms(self):
        self.translation.clear_data("Translation: no case selected")
        self.rotation.clear_data("Rotation: no case selected")

    def show_waveforms(self, case: Case, mcfg: MotionConfig, running: bool):
        """Demanded motion over one period of the case's lowest frequency."""
        if case is None or case.ref_freq <= 0:
            self.clear_waveforms()
            return
        t, demand = MotionPlan(case, None, mcfg).one_period()
        what = "current case" if running else "selected case"
        tag = f"{what} {case.number:04d}, one period"
        cols = {d: demand[:, j] for j, d in enumerate(DOFS)}
        self.translation.set_data(t, [cols[d] for d in TRANS_DOFS], f"Translation: {tag}")
        self.rotation.set_data(t, [cols[d] for d in ROT_DOFS], f"Rotation: {tag}")

    # ------------------------------------------------------------------
    def show_loads(self, data: dict):
        """
        Loads of the case that has just finished. `data` is the runner's
        'case_data' event: t, wrench (time history), phase, phase_wrench
        (phase average), mean, n_periods, number, inertial, zeroed, units.
        """
        self._loads = data
        self._draw_loads()

    def set_phase_average(self, on: bool):
        self._phase_average = bool(on)
        index = 1 if on else 0
        if self.summary.view.currentIndex() != index:
            self.summary.view.setCurrentIndex(index)
        self._draw_loads()

    @property
    def phase_average(self) -> bool:
        return self._phase_average

    def _draw_loads(self):
        d = self._loads
        if d is None:
            self.forces.clear_data("Forces: no case recorded yet")
            self.moments.clear_data("Moments: no case recorded yet")
            return
        units = d["units"]
        tag = f"previous case {d['number']:04d}" + (" (in air)" if d["inertial"] else "")
        if self._phase_average:
            x, wrench = np.asarray(d["phase"]), np.asarray(d["phase_wrench"])
            x_label = "phase of the cycle, t / T"
            tag += f", average of {d['n_periods']:g} periods"
        else:
            x, wrench = np.asarray(d["t"]), np.asarray(d["wrench"])
            x_label = "time (s)"
        for graph, cols, name, unit in ((self.forces, slice(0, 3), "force", units[0]),
                                        (self.moments, slice(3, 6), "moment", units[1])):
            graph.setLabel("bottom", x_label, color=_MUTED)
            graph.setLabel("left", f"{name} ({unit})", color=_MUTED)
            graph.set_data(x, wrench[:, cols].T, f"{name.capitalize()}s: {tag}")
        zero = "zeroed" if d.get("zeroed") else "not zeroed"
        self.summary.title.setText(f"Mean loads, case {d['number']:04d}"
                                   + (" in air" if d["inertial"] else "") + f" ({zero})")
        self.summary.set_means(np.asarray(d["mean"]), units)
