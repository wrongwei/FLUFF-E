"""
dialogs.py -- editors for the safe zone and the attachment geometry, the
facility sketch, and the "Go to position" form.

The editors are plain forms generated from a field list; accepting writes
the values back into the dataclass, and the main window saves it to its text
file in config/.
"""

from __future__ import annotations

import copy

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFormLayout, QLabel, QMessageBox, QPushButton,
                               QScrollArea, QVBoxLayout)

from .. import config as cfg
from ..cases import DOFS, DOF_UNITS
from ..config import Attachment, SafeZone


class SketchDialog(QDialog):
    """The to-scale facility drawing for a set of settings."""

    def __init__(self, rig, zone, att, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Facility sketch (drawn from these settings)")
        from ..sketch import sketch_png
        pixmap = QPixmap()
        pixmap.loadFromData(sketch_png(rig, zone, att))
        label = QLabel()
        label.setPixmap(pixmap)
        area = QScrollArea()
        area.setWidget(label)
        layout = QVBoxLayout(self)
        layout.addWidget(area)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.resize(min(pixmap.width() + 60, 1500), min(pixmap.height() + 90, 900))


class _FormDialog(QDialog):
    """Form of labelled number fields bound to attributes of `obj`."""

    def __init__(self, title, intro, obj, fields, config_dir=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.obj = obj
        self.config_dir = config_dir
        self._spins = {}
        layout = QVBoxLayout(self)
        note = QLabel(intro)
        note.setWordWrap(True)
        layout.addWidget(note)
        self.form = QFormLayout()
        for name, label in fields:
            spin = QDoubleSpinBox()
            spin.setRange(-10000.0, 10000.0)
            spin.setDecimals(2)
            spin.setSuffix(" mm")
            spin.setValue(float(getattr(obj, name)))
            self._spins[name] = spin
            self.form.addRow(label, spin)
        layout.addLayout(self.form)
        self.extra = QVBoxLayout()
        layout.addLayout(self.extra)
        self.sketch_btn = QPushButton("Show sketch...")
        self.sketch_btn.setToolTip("Draw the facility, arm and propulsor to scale "
                                   "from the values in this form")
        self.sketch_btn.clicked.connect(self._show_sketch)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        self.buttons.addButton(self.sketch_btn, QDialogButtonBox.ActionRole)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

    def apply(self, obj=None):
        """Copy the form into the dataclass (call after exec() is accepted)."""
        obj = self.obj if obj is None else obj
        for name, spin in self._spins.items():
            setattr(obj, name, spin.value())
        return obj

    def _settings(self):
        """(rig, zone, attachment) with this form's values applied to a copy."""
        raise NotImplementedError

    def _show_sketch(self):
        try:
            SketchDialog(*self._settings(), parent=self).exec()
        except Exception as e:      # e.g. values that cannot be drawn
            QMessageBox.warning(self, "Sketch", f"Could not draw the sketch:\n{e}")


class SafeZoneDialog(_FormDialog):
    def __init__(self, zone: SafeZone, config_dir=None, parent=None):
        intro = (
            "Positions in mm in the lab frame. Origin: the centre of the robot "
            "arm's base, on its mounting plane. +x is downstream, +z is up and "
            "+y is to the left when facing downstream.\n\n"
            "Below the wall-top height, the arm and everything attached to it "
            "must stay between the walls, inside the streamwise limits and "
            "above the floor. Above it, only the ceiling applies (the arm "
            "reaches in over the wall). The margin is extra clearance kept "
            "from every surface.\n\n"
            "The zero position of the propulsor is on the station line, with "
            "its top at the water surface.")
        fields = [
            ("y_min", "Wall at smaller y, inner face (y min)"),
            ("y_max", "Wall at larger y, inner face (y max)"),
            ("x_min", "Upstream limit (x min)"),
            ("x_max", "Downstream limit (x max)"),
            ("z_floor", "Test-section floor (z)"),
            ("z_wall_top", "Top of the walls (z)"),
            ("z_ceiling", "Ceiling / lowest overhead obstruction (z)"),
            ("water_surface_z", "Water surface (z)"),
            ("margin_mm", "Safety margin"),
            ("station_x", "Station: streamwise position (x)"),
            ("station_y", "Station: mid-way between the walls (y)"),
        ]
        super().__init__("Safe zone", intro, zone, fields, config_dir, parent)
        self.confirm = QCheckBox("I have checked these values against the facility")
        self.confirm.setChecked(bool(zone.confirmed))
        self.extra.addWidget(self.confirm)
        hint = QLabel("Real hardware will not move until this box is ticked.")
        hint.setStyleSheet("color: #666666;")
        self.extra.addWidget(hint)

    def apply(self, obj=None):
        obj = super().apply(obj)
        obj.confirmed = self.confirm.isChecked()
        return obj

    def _settings(self):
        return (cfg.load(cfg.RigConfig, self.config_dir),
                self.apply(copy.deepcopy(self.obj)),
                cfg.load(cfg.Attachment, self.config_dir))


class AttachmentDialog(_FormDialog):
    def __init__(self, att: Attachment, config_dir=None, parent=None):
        intro = (
            "What hangs below the arm's end flange, measured along the flange "
            "axis. The propulsor is treated as a box (span x chord x thickness) "
            "centred on that axis; include end plates and anything else "
            "attached to it. These sizes are used by the safety check, and the "
            "top of the propulsor defines the zero of the plunge axis (top at "
            "the water surface).")
        fields = [
            ("top_to_flange_mm", "Arm flange to the top of the propulsor"),
            ("span_mm", "Propulsor span"),
            ("chord_mm", "Propulsor maximum chord"),
            ("thickness_mm", "Propulsor maximum thickness"),
            ("loadcell_to_flange_mm", "Arm flange to the load cell"),
        ]
        super().__init__("Attachment", intro, att, fields, config_dir, parent)
        for spin in self._spins.values():
            spin.setMinimum(0.0)
        hint = QLabel("If the propulsor is mounted off-centre along its chord, set "
                      "chord_overhang_fraction in config/attachment.json.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #666666;")
        self.extra.addWidget(hint)

    def _settings(self):
        return (cfg.load(cfg.RigConfig, self.config_dir),
                cfg.load(cfg.SafeZone, self.config_dir),
                self.apply(copy.deepcopy(self.obj)))


class GoToDialog(QDialog):
    """Six numbers: where to put the propulsor, measured from the zero position."""

    _LABELS = {"roll": "Roll (about x)", "pitch": "Pitch (about y)", "yaw": "Yaw (about z)",
               "surge": "Surge (along x, downstream)",
               "sway": "Sway (along y, to the left facing downstream)",
               "plunge": "Plunge (along z, up)"}

    def __init__(self, values=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Go to position")
        layout = QVBoxLayout(self)
        note = QLabel(
            "Position of the propulsor relative to the zero position: midway "
            "between the walls, abeam of the arm base, top at the water surface, "
            "unrotated. Plunge -50 mm puts the top 50 mm under water.\n\n"
            "The move is simulated first. The arm then goes slowly to the "
            "neutral pose, across to the position with the propulsor upright, "
            "and rotates in place. It stays there until you move it again.")
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        self._spins = []
        for i, dof in enumerate(DOFS):
            spin = QDoubleSpinBox()
            spin.setRange(-2000.0, 2000.0)
            spin.setDecimals(1)
            spin.setSuffix(f" {DOF_UNITS[dof]}")
            spin.setValue(float(values[i]) if values is not None else 0.0)
            self._spins.append(spin)
            form.addRow(self._LABELS[dof], spin)
        layout.addLayout(form)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        go = buttons.addButton("Go", QDialogButtonBox.AcceptRole)
        go.setDefault(False)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.setMinimumWidth(430)

    def values(self) -> list:
        return [spin.value() for spin in self._spins]
