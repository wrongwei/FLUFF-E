"""
zeroing.py -- load-cell zero offsets.

A zero is the mean of the six gauge voltages over a few seconds with nothing
moving. Subtracting it before the calibration matrix is applied removes the
sensor's bias and whatever static load was on it at the time (weight and
buoyancy of the propulsor), so later force readings are changes from that
state:

    [Fx Fy Fz Tx Ty Tz]' = M * (V - V_zero)

Buoyancy depends on immersion, so an automatic zero takes one measurement at
every immersion (plunge mean offset) used in the series.

Each zeroing writes  <data folder>/Zeros/zeros_YYMMDD_HHmm.txt : a '#'
header, a line of column names, then one row per measurement.
"""

from __future__ import annotations

import datetime as dt
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .clocksync import DaqRecorder
from .hardware.base import Daq, DaqError
from .hardware.calibration import AXES, Calibration

FOLDER = "Zeros"
COLUMNS = (["plunge_mean_mm"] + [f"V{i}" for i in range(6)]
           + [f"V{i}_std" for i in range(6)] + list(AXES))


@dataclass
class Zero:
    volts: np.ndarray               # (6,) mean gauge voltages
    std: np.ndarray                 # (6,) their standard deviation (noise check)
    plunge_mm: float = None         # propulsor top above the water; None = arm not positioned
    n_samples: int = 0
    rate_hz: float = 0.0


def acquire_zero(daq: Daq, cal: Calibration, duration_s: float, check=None,
                 plunge_mm: float = None, saturation_volts: float = 9.8) -> Zero:
    """
    Record `duration_s` of data and return its mean. `check()` is called
    several times a second and may raise to abandon the measurement (Stop).
    The DAQ must be connected; nothing else is touched.
    """
    rec = DaqRecorder(daq, cal, overload_fraction=0.0,
                      saturation_volts=saturation_volts)
    rec.start()
    try:
        rec.wait_ready()
        first = rec.n_total
        count = max(1, int(round(duration_s * daq.rate_hz)))
        deadline = time.perf_counter() + duration_s + 5.0
        while rec.n_total < first + count:
            if check is not None:
                check()
            if rec.problem:
                raise DaqError(rec.problem)
            if time.perf_counter() > deadline or not rec.is_alive():
                raise DaqError("the DAQ stopped delivering data")
            time.sleep(0.05)
    finally:
        rec.stop()
    volts = rec.block(first, count)
    return Zero(volts.mean(axis=0), volts.std(axis=0), plunge_mm, len(volts),
                float(daq.rate_hz))


def zeros_path(output_dir, when: dt.datetime) -> Path:
    """Zeros/zeros_YYMMDD_HHmm.txt, with -2, -3... if that minute is taken."""
    folder = Path(output_dir) / FOLDER
    stem = f"zeros_{when:%y%m%d_%H%M}"
    path, k = folder / f"{stem}.txt", 1
    while path.exists():
        k += 1
        path = folder / f"{stem}-{k}.txt"
    return path


def write_zeros(path, zeros, cal: Calibration, when: dt.datetime, info: dict = None) -> Path:
    """Write one row per Zero. `info` adds header lines (key: value)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["FLUFF-E load-cell zero", f"taken: {when:%Y-%m-%d %H:%M:%S}"]
    lines += [f"{k}: {v}" for k, v in (info or {}).items()]
    lines += [
        f"averaging_time_s: {zeros[0].n_samples / zeros[0].rate_hz:g}",
        f"sample_rate_hz: {zeros[0].rate_hz:g}",
        f"load_cell: {cal.serial}, units {cal.force_units} and {cal.torque_units}, "
        f"calibration {cal.path}",
        "V0..V5 are the zero offsets (mean gauge voltages); V*_std their standard",
        "deviation; Fx..Tz the load they correspond to, M * V. Later loads are",
        "M * (V - V_zero). plunge_mean_mm is the height of the top of the propulsor",
        "above the water surface (negative = immersed; nan: the arm was not",
        "positioned by the program).",
    ]
    table = np.array([[np.nan if z.plunge_mm is None else z.plunge_mm, *z.volts,
                       *z.std, *cal.wrench(z.volts)] for z in zeros])
    tmp = path.with_suffix(".txt.part")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for line in lines:
            f.write(f"# {line}\n")
        f.write("\t".join(COLUMNS) + "\n")
        np.savetxt(f, table, fmt=["%.3f"] + ["%.6f"] * 12 + ["%.5f"] * 6, delimiter="\t")
    os.replace(tmp, path)
    return path


def read_zeros(path) -> list:
    """Load a zeros file back as a list of Zero (n_samples / rate not restored)."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith(("#", COLUMNS[0])) or not line.strip():
                continue
            r = np.array([float(v) for v in line.split("\t")])
            out.append(Zero(r[1:7], r[7:13], None if np.isnan(r[0]) else float(r[0])))
    return out
