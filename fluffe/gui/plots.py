"""
plots.py -- the four graphs: demanded waveforms of the current case
(translation, rotation; one period) and the load-cell time series of the
previous case (forces, moments).

Each graph has one y-axis and three series in a fixed colour order, named in
a legend line under the title (outside the plot area, so it never covers
data). Colours are the first three slots of a palette checked for
colour-vision-deficiency separation on a white background.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import QGridLayout, QWidget

from ..cases import Case, ROT_DOFS, TRANS_DOFS, DOFS
from ..config import MotionConfig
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
        self.setTitle(f"{title}<br>{self._legend}", color=_TEXT, size="10pt")
        for curve, y in zip(self.curves, columns):
            curve.setData(x, y)
        self.enableAutoRange()

    def clear_data(self, title):
        self.set_data([], [[], [], []], title)


class PlotPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.translation = _Graph(TRANS_DOFS, "time (s)", "displacement (mm)")
        self.rotation = _Graph(ROT_DOFS, "time (s)", "angle (deg)")
        self.forces = _Graph(("Fx", "Fy", "Fz"), "time (s)", "force (N)")
        self.moments = _Graph(("Tx", "Ty", "Tz"), "time (s)", "moment (N-m)")
        layout = QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        for col, graph in enumerate((self.translation, self.rotation,
                                     self.forces, self.moments)):
            layout.addWidget(graph, 0, col)
        self.clear_waveforms()
        self.forces.clear_data("Forces: no case recorded yet")
        self.moments.clear_data("Moments: no case recorded yet")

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

    def show_loads(self, number: int, inertial: bool, t, wrench, units):
        """Measured forces and moments of the case that has just finished."""
        tag = f"previous case {number:04d}" + (" (inertial run, in air)" if inertial else "")
        wrench = np.asarray(wrench)
        self.forces.setLabel("left", f"force ({units[0]})", color=_MUTED)
        self.moments.setLabel("left", f"moment ({units[1]})", color=_MUTED)
        self.forces.set_data(t, wrench[:, 0:3].T, f"Forces: {tag}")
        self.moments.set_data(t, wrench[:, 3:6].T, f"Moments: {tag}")
