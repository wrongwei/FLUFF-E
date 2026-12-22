"""
datafile.py -- one run's data, written as .txt and .mat.

File name:  <series>_<case 0001>[in]_<YYMMDD-HHmm>.txt / .mat
            "in" marks the inertial (in-air) repeat of a case.

.txt  header lines start with '#', then one line of column names, then
      tab-separated numbers. In MATLAB:
          T = readtable(file, 'FileType', 'text', 'CommentStyle', '#');
.mat  the same columns as separate variables plus the full header as a
      struct, and the arm data at its native sample times.

Columns
    t_s                      time on the DAQ sample clock, 0 at the first
                             measured period
    V0..V5                   raw gauge voltages
    Fx Fy Fz Tx Ty Tz        calibration matrix applied to the voltages:
                             sensor frame, not tared, not filtered
    dem_<dof>                demanded motion (the exact waveform)
    act_<dof>                motion measured by the arm, interpolated onto
                             the DAQ sample times
"""

from __future__ import annotations

import datetime as dt
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .cases import Case, DOFS, DOF_UNITS
from .hardware.calibration import AXES, Calibration

VOLT_COLUMNS = [f"V{i}" for i in range(6)]
DEMAND_COLUMNS = [f"dem_{d}_{DOF_UNITS[d]}" for d in DOFS]
ACTUAL_COLUMNS = [f"act_{d}_{DOF_UNITS[d]}" for d in DOFS]
COLUMNS = ["t_s"] + VOLT_COLUMNS + list(AXES) + DEMAND_COLUMNS + ACTUAL_COLUMNS


def file_stem(series: str, case_number: int, started: dt.datetime,
              inertial: bool = False) -> str:
    tag = "in" if inertial else ""
    return f"{series}_{case_number:04d}{tag}_{started:%y%m%d-%H%M}"


@dataclass
class RunRecord:
    """Everything recorded in one run (one case, in water or in air)."""
    case: Case
    inertial: bool
    started: dt.datetime
    rate_hz: float
    t: np.ndarray               # (n,)
    volts: np.ndarray           # (n, 6)
    wrench: np.ndarray          # (n, 6)
    demand: np.ndarray          # (n, 6)
    actual: np.ndarray          # (n, 6)
    arm_t: np.ndarray           # (m,)  pose read-back times, same clock as t
    arm_actual: np.ndarray      # (m, 6)
    cmd_t: np.ndarray           # (k,)  set-point send times
    cmd_values: np.ndarray      # (k, 6)
    info: dict = field(default_factory=dict)   # header key -> value

    def table(self) -> np.ndarray:
        return np.column_stack([self.t, self.volts, self.wrench,
                                self.demand, self.actual])


def header_lines(rec: RunRecord, cal: Calibration) -> list[str]:
    """Human-readable header, without the leading '# '."""
    c = rec.case
    lines = ["FLUFF-E data file"]
    lines += [f"{k}: {v}" for k, v in rec.info.items()]
    lines += [
        f"case: {c.number} ({'inertial run in air' if rec.inertial else 'in water'})",
        f"started: {rec.started:%Y-%m-%d %H:%M:%S}",
        f"sample_rate_hz: {rec.rate_hz:g}",
        f"n_periods: {c.n_periods:g}",
        f"n_startup: {c.n_startup:g}",
        f"reference_frequency_hz: {c.ref_freq:g}",
        f"depth_mm: {c.depth_mm:g}",
        "kinematics (demand = amp * shape(2*pi*freq*t + phase); asym = "
        "amplitude fraction, negative peak = -asym*amp):",
        f"  {'dof':<6}{'amp':>10} {'unit':<4}{'freq_hz':>10}{'phase_deg':>11}  "
        f"{'wave':<9}{'asym':>6}",
    ]
    for d in DOFS:
        m = c.dofs[d]
        lines.append(f"  {d:<6}{m.amp:>10g} {DOF_UNITS[d]:<4}{m.freq:>10g}"
                     f"{m.phase:>11g}  {m.wave:<9}{m.asym:>6g}")
    lines += [
        f"load_cell: {cal.serial}, units {cal.force_units} and {cal.torque_units}, "
        f"calibration {cal.path}",
        "calibration_matrix ([Fx Fy Fz Tx Ty Tz]' = M * [V0..V5]'):",
    ]
    lines += ["  " + " ".join(f"{v:12.5f}" for v in row) for row in cal.matrix]
    return lines


def write_txt(rec: RunRecord, cal: Calibration, path) -> Path:
    path = Path(path)
    tmp = path.with_suffix(".txt.part")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for line in header_lines(rec, cal):
            f.write(f"# {line}\n")
        f.write("\t".join(COLUMNS) + "\n")
        fmt = ["%.6f"] + ["%.6f"] * 6 + ["%.5f"] * 6 + ["%.5f"] * 12
        np.savetxt(f, rec.table(), fmt=fmt, delimiter="\t")
    os.replace(tmp, path)
    return path


def _mat_value(v):
    """Make a header value storable by scipy.io.savemat."""
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    if isinstance(v, (dt.datetime, Path)):
        return str(v)
    if isinstance(v, dict):
        return {str(k): _mat_value(x) for k, x in v.items()}
    return v


def write_mat(rec: RunRecord, cal: Calibration, path) -> Path:
    from scipy.io import savemat
    path = Path(path)
    c = rec.case
    header = {k: _mat_value(v) for k, v in rec.info.items()}
    header.update({
        "case": c.number,
        "inertial": int(rec.inertial),
        "started": f"{rec.started:%Y-%m-%d %H:%M:%S}",
        "sample_rate_hz": rec.rate_hz,
        "reference_frequency_hz": c.ref_freq,
        "calibration_matrix": cal.matrix,
        "load_cell_serial": cal.serial,
        "force_units": cal.force_units,
        "torque_units": cal.torque_units,
        "calibration_file": cal.path,
        **{k: _mat_value(v) for k, v in c.describe().items()},
    })
    data = {
        "t": rec.t.reshape(-1, 1),
        "volts": rec.volts,
        "wrench": rec.wrench,
        "demand": rec.demand,
        "actual": rec.actual,
        "dof_names": np.array(DOFS, dtype=object),
        "dof_units": np.array([DOF_UNITS[d] for d in DOFS], dtype=object),
        "wrench_names": np.array(AXES, dtype=object),
        "columns": np.array(COLUMNS, dtype=object),
        "header": header,
        # Arm data at its native times (same clock as t), before interpolation.
        "arm": {"t": rec.arm_t.reshape(-1, 1), "actual": rec.arm_actual,
                "t_command": rec.cmd_t.reshape(-1, 1), "command": rec.cmd_values},
    }
    tmp = path.with_suffix(".mat.part")
    with open(tmp, "wb") as f:
        savemat(f, data, do_compression=True, oned_as="column")
    os.replace(tmp, path)
    return path


def read_txt(path):
    """Load a data file back: (header lines, column names, array). For tests/tools."""
    header, names = [], None
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#"):
                header.append(line[1:].strip())
            else:
                names = line.strip().split("\t")
                break
        data = np.loadtxt(f, delimiter="\t", ndmin=2)
    return header, names, data
