"""
calibration.py -- ATI load-cell calibration file (.cal, XML).

Per ATI's note inside the file, the "UserAxis" rows form the calibration
matrix in engineering units; the "Axis" rows are for ATI's internal use.

    wrench [Fx, Fy, Fz, Tx, Ty, Tz] = matrix @ gauge_voltages

(Adapted from the original cal_parser.py.)
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np

AXES = ("Fx", "Fy", "Fz", "Tx", "Ty", "Tz")


@dataclass
class Calibration:
    matrix: np.ndarray        # 6x6, volts -> wrench
    ratings: np.ndarray       # rated range of each axis
    force_units: str
    torque_units: str
    serial: str
    path: str = ""

    def wrench(self, volts) -> np.ndarray:
        """Gauge voltages (..., 6) -> forces and torques (..., 6), sensor frame."""
        return np.asarray(volts) @ self.matrix.T

    def volts(self, wrench) -> np.ndarray:
        """Inverse of wrench(); used by the simulated DAQ."""
        return np.asarray(wrench) @ np.linalg.inv(self.matrix).T


def load_calibration(path) -> Calibration:
    root = ET.parse(path).getroot()
    cal = root.find("Calibration")
    if cal is None:
        raise ValueError(f"{path}: no <Calibration> element")
    rows, ratings = [], []
    for axis in AXES:
        node = cal.find(f"UserAxis[@Name='{axis}']")
        if node is None:
            raise ValueError(f"{path}: no UserAxis '{axis}'")
        values = [float(v) for v in node.get("values").split()]
        if len(values) != 6:
            raise ValueError(f"{path}: {axis} has {len(values)} values, expected 6")
        rows.append(values)
        ratings.append(float(node.get("max")))
    return Calibration(np.array(rows), np.array(ratings),
                       cal.get("ForceUnits", "N"), cal.get("TorqueUnits", "N-m"),
                       root.get("Serial", "?"), str(path))
