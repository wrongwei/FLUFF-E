"""
widgets.py -- small custom widgets: the penguin progress bar, the case
table and the log table.
"""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QAbstractItemView, QHeaderView, QTableWidget,
                               QTableWidgetItem, QWidget)

from ..cases import CaseSheet, coerce_cell, header_key

# Row tints. State is also written in the isDone / error cells, so colour is
# never the only cue.
_ROW_COLOURS = {
    "running": QColor("#cfe3fb"),
    "done": QColor("#dff3e4"),
    "infeasible": QColor("#fde8c8"),
    "failed": QColor("#f9d4d4"),
    "idle": QColor("#ffffff"),
}
_LEVEL_COLOURS = {"error": QColor("#b42318"), "warning": QColor("#9a5b00"),
                  "info": QColor("#444444")}


# ----------------------------------------------------------------------
class PenguinProgress(QWidget):
    """
    Progress bar for the whole series, with a penguin swimming along it.

    The bar is shorter than the widget so that the CENTRE of the penguin is
    the reading: it sits on the left end of the bar at 0 % and on the right
    end at 100 %. A vertical blue line behind the penguin marks the exact
    position.
    """

    _MARKER = QColor("#257de0")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(58)
        self._fraction = 0.0
        self._phase = 0.0
        self._timer = QTimer(self)
        self._timer.setInterval(50)
        self._timer.timeout.connect(self._tick)

    def set_fraction(self, fraction: float) -> None:
        self._fraction = min(1.0, max(0.0, float(fraction)))
        self.update()

    def set_swimming(self, on: bool) -> None:
        """Animate only while a series is running."""
        if on:
            self._timer.start()
        else:
            self._timer.stop()
        self.update()

    def _tick(self):
        self._phase += 0.35
        self.update()

    # ------------------------------------------------------------------
    def _layout(self):
        """(penguin size, bar rectangle, width reserved for the percentage)."""
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        size = r.height() * 0.56                 # penguin body length scale
        text_w = self.fontMetrics().horizontalAdvance("100%") + 14
        pad = size * 1.05                        # room for half a penguin
        bar = QRectF(r.left() + pad, r.top() + r.height() * 0.22,
                     max(10.0, r.width() - 2 * pad - text_w), r.height() * 0.56)
        return size, bar, text_w

    def marker_x(self) -> float:
        """Horizontal position of the reading (the centre of the penguin)."""
        _, bar, _ = self._layout()
        return bar.left() + self._fraction * bar.width()

    def bar_span(self):
        """(left, right) ends of the bar: the 0 % and 100 % positions."""
        _, bar, _ = self._layout()
        return bar.left(), bar.right()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        size, bar, text_w = self._layout()
        x_pen = self.marker_x()

        # Track, then the water the penguin has swum through.
        track = QPainterPath()
        track.addRoundedRect(bar, 6, 6)
        p.fillPath(track, QColor("#eef3f8"))
        p.save()
        p.setClipPath(track)
        p.fillRect(QRectF(bar.left(), bar.top(), x_pen - bar.left(), bar.height()),
                   QColor("#9cc8f2"))
        p.setPen(QPen(QColor(255, 255, 255, 150), 1.5))
        for k in range(2):                       # drifting ripples
            y = bar.top() + bar.height() * (0.33 + 0.34 * k)
            wave = QPainterPath()
            x = bar.left()
            wave.moveTo(x, y)
            while x < x_pen - size:
                x += 6
                wave.lineTo(x, y + 2.0 * math.sin(0.08 * x - self._phase * 0.5 + k))
            p.drawPath(wave)
        p.restore()
        p.setPen(QPen(QColor("#b5c2d0"), 1))
        p.drawPath(track)

        # Percentage, in the text colour, beyond the end of the bar.
        p.setPen(QColor("#333333"))
        font = QFont(self.font())
        font.setBold(True)
        p.setFont(font)
        p.drawText(QRectF(r.right() - text_w, r.top(), text_w, r.height()),
                   Qt.AlignRight | Qt.AlignVCenter, f"{100 * self._fraction:.0f}%")

        # The reading: a vertical line at the penguin's centre, drawn first
        # so that the penguin swims in front of it.
        p.setPen(QPen(self._MARKER, 2))
        p.drawLine(QPointF(x_pen, r.top() + 1), QPointF(x_pen, r.bottom() - 1))
        self._draw_penguin(p, x_pen, bar.center().y() + 1.5 * math.sin(self._phase * 0.5),
                           size)
        p.end()

    def _draw_penguin(self, p: QPainter, cx: float, cy: float, s: float):
        """A penguin swimming to the right, centred on (cx, cy)."""
        dark, white, orange = QColor("#22303c"), QColor("#fbfbf7"), QColor("#f28a1e")
        flap = math.sin(self._phase)
        p.setPen(Qt.NoPen)

        # Bubbles trailing behind.
        p.setBrush(QColor(255, 255, 255, 190))
        for k in range(3):
            bx = cx - s * (0.95 + 0.22 * k) - (self._phase * 3 + 7 * k) % 9
            p.drawEllipse(QPointF(bx, cy - s * 0.12 * k + 2 * math.sin(self._phase + k)),
                          2.2 - 0.4 * k, 2.2 - 0.4 * k)

        # Feet, paddling.
        p.setBrush(orange)
        for sign in (-1, 1):
            p.save()
            p.translate(cx - s * 0.62, cy + s * 0.04)
            p.rotate(18 * sign * flap + 8 * sign)
            p.drawEllipse(QRectF(-s * 0.26, -s * 0.06, s * 0.28, s * 0.12))
            p.restore()

        # Body, belly, head.
        p.setBrush(dark)
        p.drawEllipse(QPointF(cx, cy), s * 0.64, s * 0.33)
        p.drawEllipse(QPointF(cx + s * 0.55, cy - s * 0.08), s * 0.25, s * 0.24)
        p.setBrush(white)
        p.drawEllipse(QPointF(cx + s * 0.04, cy + s * 0.12), s * 0.50, s * 0.19)
        p.drawEllipse(QPointF(cx + s * 0.60, cy + s * 0.02), s * 0.15, s * 0.12)

        # Beak and eye.
        beak = QPainterPath()
        beak.moveTo(cx + s * 0.74, cy - s * 0.14)
        beak.lineTo(cx + s * 1.00, cy - s * 0.04)
        beak.lineTo(cx + s * 0.74, cy + s * 0.02)
        beak.closeSubpath()
        p.fillPath(beak, QBrush(orange))
        p.setBrush(white)
        p.drawEllipse(QPointF(cx + s * 0.62, cy - s * 0.15), s * 0.065, s * 0.065)
        p.setBrush(QColor("#111111"))
        p.drawEllipse(QPointF(cx + s * 0.635, cy - s * 0.15), s * 0.032, s * 0.032)

        # Flipper, flapping about the shoulder.
        p.save()
        p.translate(cx + s * 0.18, cy - s * 0.02)
        p.rotate(155 + 28 * flap)
        p.setBrush(dark.darker(125))
        p.drawEllipse(QRectF(0, -s * 0.09, s * 0.52, s * 0.18))
        p.restore()


# ----------------------------------------------------------------------
class CaseTable(QTableWidget):
    """The spreadsheet, editable, with one row per case."""

    edited = Signal()               # the user changed a cell
    row_selected = Signal(int)      # current row changed (-1 = none)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.sheet = None
        self._running = None
        self._loading = False
        self.setAlternatingRowColors(False)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.itemChanged.connect(self._on_item_changed)
        self.currentCellChanged.connect(lambda row, *_: self.row_selected.emit(row))

    def set_sheet(self, sheet: CaseSheet) -> None:
        """Show `sheet`; later edits are written straight into it."""
        self.sheet = sheet
        self._running = None
        self._loading = True
        self.clear()
        self.setColumnCount(len(sheet.headers))
        self.setRowCount(len(sheet.rows))
        self.setHorizontalHeaderLabels(sheet.headers)
        for r, row in enumerate(sheet.rows):
            for c, value in enumerate(row):
                self.setItem(r, c, QTableWidgetItem("" if value is None else f"{value}"))
        self.setVerticalHeaderLabels([f"{i + 1:04d}" for i in range(len(sheet.rows))])
        self._loading = False
        self.resizeColumnsToContents()
        self.refresh_colours()

    def _on_item_changed(self, item):
        if self._loading or self.sheet is None:
            return
        self.sheet.rows[item.row()][item.column()] = coerce_cell(item.text())
        if header_key(self.sheet.headers[item.column()]) in ("isdone", "error"):
            self.refresh_colours()
        self.edited.emit()

    def set_flags(self, index: int, is_done: int, error: int) -> None:
        """Flag update coming from the runner (does not count as a user edit)."""
        if self.sheet is None or index >= self.rowCount():
            return
        self._loading = True
        for name, value in (("isDone", is_done), ("error", error)):
            col = self.sheet.column(name)
            self.sheet.rows[index][col] = int(value)
            self.item(index, col).setText(str(int(value)))
        self._loading = False
        self.refresh_colours()

    def set_running(self, index) -> None:
        """Highlight the row being run (None = none) and scroll to it."""
        self._running = index
        self.refresh_colours()
        if index is not None and index < self.rowCount():
            self.scrollToItem(self.item(index, 0), QAbstractItemView.PositionAtCenter)

    def set_locked(self, locked: bool) -> None:
        self.setEditTriggers(QAbstractItemView.NoEditTriggers if locked else
                             QAbstractItemView.DoubleClicked
                             | QAbstractItemView.EditKeyPressed
                             | QAbstractItemView.AnyKeyPressed)

    def refresh_colours(self) -> None:
        if self.sheet is None:
            return
        self._loading = True
        for r in range(self.rowCount()):
            error = self.sheet.get_flag(r, "error")
            state = ("running" if r == self._running
                     else "failed" if error == 2
                     else "infeasible" if error == 1
                     else "done" if self.sheet.get_flag(r, "isDone") == 1
                     else "idle")
            bold = r == self._running
            for c in range(self.columnCount()):
                item = self.item(r, c)
                if item is None:
                    continue
                item.setBackground(_ROW_COLOURS[state])
                font = item.font()
                if font.bold() != bold:
                    font.setBold(bold)
                    item.setFont(font)
        self._loading = False


# ----------------------------------------------------------------------
class LogTable(QTableWidget):
    """Scrollable log: time, case number, level, message."""

    def __init__(self, parent=None):
        super().__init__(0, 4, parent)
        self.setHorizontalHeaderLabels(["Time", "Case", "Level", "Message"])
        self.verticalHeader().setVisible(False)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setWordWrap(True)
        header = self.horizontalHeader()
        for col in range(3):
            header.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.Stretch)
        self._errors_only = False

    def add(self, time_text: str, case, level: str, message: str) -> None:
        row = self.rowCount()
        self.insertRow(row)
        cells = [time_text, "" if case is None else f"{case:04d}", level, message]
        for col, text in enumerate(cells):
            item = QTableWidgetItem(text)
            item.setForeground(_LEVEL_COLOURS.get(level, _LEVEL_COLOURS["info"]))
            item.setToolTip(message)
            self.setItem(row, col, item)
        self.setRowHidden(row, self._errors_only and level == "info")
        self.resizeRowToContents(row)
        self.scrollToBottom()

    def set_errors_only(self, on: bool) -> None:
        self._errors_only = on
        for row in range(self.rowCount()):
            self.setRowHidden(row, on and self.item(row, 2).text() == "info")
