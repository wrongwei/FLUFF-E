"""
dialogs.py -- editors for the safe zone and the attachment geometry.

Both are plain forms generated from a field list; accepting writes the values
back into the dataclass, and the main window saves it to its text file in
config/.
"""

from __future__ import annotations

from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox,
                               QDoubleSpinBox, QFormLayout, QLabel, QVBoxLayout)

from ..config import Attachment, SafeZone


class _FormDialog(QDialog):
    """Form of labelled number fields bound to attributes of `obj`."""

    def __init__(self, title, intro, obj, fields, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.obj = obj
        self._spins = {}
        layout = QVBoxLayout(self)
        note = QLabel(intro)
        note.setWordWrap(True)
        layout.addWidget(note)
        self.form = QFormLayout()
        for name, label in fields:
            spin = QDoubleSpinBox()
            spin.setRange(-10000.0, 10000.0)
            spin.setDecimals(1)
            spin.setSuffix(" mm")
            spin.setValue(float(getattr(obj, name)))
            self._spins[name] = spin
            self.form.addRow(label, spin)
        layout.addLayout(self.form)
        self.extra = QVBoxLayout()
        layout.addLayout(self.extra)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

    def apply(self):
        """Copy the form into the dataclass (call after exec() is accepted)."""
        for name, spin in self._spins.items():
            setattr(self.obj, name, spin.value())


class SafeZoneDialog(_FormDialog):
    def __init__(self, zone: SafeZone, parent=None):
        intro = (
            "All values are positions in mm relative to the base of the robot "
            "arm: +X toward the far flume wall, flow along -Y, +Z up.\n\n"
            "Below the wall-top height, the arm and everything attached to it "
            "must stay between the walls and above the floor. Above it, only "
            "the ceiling applies (the arm reaches in over the wall). The margin "
            "is extra clearance kept from every surface.")
        fields = [
            ("x_min", "Near wall, inner face (x min)"),
            ("x_max", "Far wall, inner face (x max)"),
            ("y_min", "Downstream limit (y min)"),
            ("y_max", "Upstream limit (y max)"),
            ("z_floor", "Test-section floor (z)"),
            ("z_wall_top", "Top of the walls (z)"),
            ("z_ceiling", "Ceiling / lowest overhead obstruction (z)"),
            ("margin_mm", "Safety margin"),
            ("water_surface_z", "Water surface (z)"),
            ("station_x", "Test-section centre (x)"),
            ("station_y", "Measurement station (y)"),
        ]
        super().__init__("Safe zone", intro, zone, fields, parent)
        self.confirm = QCheckBox("I have checked these values against the facility")
        self.confirm.setChecked(bool(zone.confirmed))
        self.extra.addWidget(self.confirm)
        hint = QLabel("Real hardware will not move until this box is ticked.")
        hint.setStyleSheet("color: #666666;")
        self.extra.addWidget(hint)

    def apply(self):
        super().apply()
        self.obj.confirmed = self.confirm.isChecked()


class AttachmentDialog(_FormDialog):
    def __init__(self, att: Attachment, parent=None):
        intro = (
            "Size of everything below the load cell (adapter plate, propulsor, "
            "end plates), as a box centred on the load-cell axis. If the "
            "attachment is off-centre, enter twice its largest reach from the "
            "axis. The propulsor mid-span is taken as half the height.")
        fields = [
            ("length_mm", "Length (chordwise)"),
            ("width_mm", "Width (thickness)"),
            ("height_mm", "Height (spanwise, below the load cell)"),
            ("loadcell_to_flange_mm", "Arm flange to load-cell tool face"),
        ]
        super().__init__("Attachment", intro, att, fields, parent)
        for spin in self._spins.values():
            spin.setMinimum(0.0)
