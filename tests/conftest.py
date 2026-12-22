"""
Shared test helpers. Every test runs without hardware: the runner tests use
the simulated rig, the driver tests use stand-in SDK modules.
"""

import os
import sys
import threading
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fluffe import config as cfg                     # noqa: E402
from fluffe.cases import CaseSheet                   # noqa: E402
from fluffe.geometry import RigGeometry              # noqa: E402
from fluffe.hardware.rig import build_rig            # noqa: E402
from fluffe.runner import Control, SeriesRequest, SeriesRunner   # noqa: E402


def make_sheet(path, rows) -> Path:
    """Write a spreadsheet from a list of {column: value} dicts."""
    sheet = CaseSheet()
    for values in rows:
        r = [None] * len(sheet.headers)
        for key, value in values.items():
            r[sheet.column(key)] = value
        sheet.rows.append(r)
    return sheet.save(path)


def quick_case(**overrides) -> dict:
    """A short, gentle case: 3 deg yaw at 2 Hz, 2 periods, 1 start-up period."""
    case = dict(yaw_amp=3, yaw_freq=2, n_periods=2, n_startup=1,
                plunge_mean=-50, flume_speed_cm_s=20)
    case.update(overrides)
    return case


class Env:
    """A temporary config folder, data folder and simulated rig."""

    def __init__(self, tmp_path):
        self.tmp = Path(tmp_path)
        self.config_dir = self.tmp / "config"
        self.out_dir = self.tmp / "data"
        self.rig_cfg = cfg.RigConfig()
        self.rig_cfg.flume.settle_s = 0.1
        self.rig_cfg.flume.zero_settle_s = 0.2
        self.rig_cfg.daq.zero_duration_s = 0.3
        self.rig_cfg.daq.zero_wait_s = 0.05
        self.rig_cfg.arm.stop_ramp_s = 0.5
        self.rig_cfg.arm.hold_after_motion_s = 0.05
        self.rig_cfg.arm.transit_speed_deg_s = 60.0     # quick manual rotations
        cfg.save(self.rig_cfg, self.config_dir)
        # A high ceiling, so runs in air are possible; the real (low) ceiling
        # has its own tests.
        self.zone = cfg.SafeZone(z_ceiling=900.0)
        cfg.save(self.zone, self.config_dir)
        self.events = []
        self.control = None
        self.rig = None

    def sheet(self, rows, name="series.xlsx") -> Path:
        return make_sheet(self.tmp / name, rows)

    def geometry(self) -> RigGeometry:
        return RigGeometry(cfg.load(cfg.RigConfig, self.config_dir),
                           cfg.load(cfg.SafeZone, self.config_dir),
                           cfg.load(cfg.Attachment, self.config_dir))

    def new_rig(self):
        """A fresh simulated rig built from the saved settings."""
        self.rig = build_rig(cfg.load(cfg.RigConfig, self.config_dir),
                             self.geometry(), simulate=True, sim_time_scale=200.0)
        return self.rig

    def job(self, job_class, request, answers=True, on_event=None, rig="keep"):
        """
        Build any runner job (not yet started) wired to this Env's event list
        and controls. rig="keep" reuses the current simulated rig (so the arm
        is where the last job left it), "new" builds a fresh one.
        """
        self.events = []
        if rig == "new" or self.rig is None:
            self.new_rig()
        self.questions = []

        def ask(title, text):
            self.questions.append(title)
            return answers

        def emit(kind, data):
            self.events.append((kind, data))
            if on_event:
                on_event(kind, data)

        self.control = Control(threading.Event(), threading.Event(), ask)
        return job_class(request, emit, self.control, rig=self.rig)

    def runner(self, spreadsheet, answers=True, on_event=None, **options):
        """Build a SeriesRunner on a fresh simulated rig (not yet started)."""
        options.setdefault("wait_s", 0.05)
        request = SeriesRequest(str(spreadsheet), str(self.out_dir), simulate=True,
                                config_dir=str(self.config_dir), **options)
        return self.job(SeriesRunner, request, answers, on_event, rig="new")

    def run(self, spreadsheet, **kwargs) -> str:
        return self.runner(spreadsheet, **kwargs).run()

    # -- inspection ------------------------------------------------------
    def kinds(self, kind):
        return [d for k, d in self.events if k == kind]

    def files(self, pattern="*.txt"):
        folder = self.out_dir / "series"
        return sorted(p.name for p in folder.glob(pattern)) if folder.exists() else []

    def zero_files(self):
        folder = self.out_dir / "Zeros"
        return sorted(folder.glob("zeros_*.txt")) if folder.exists() else []

    def flags(self, spreadsheet):
        s = CaseSheet.load(spreadsheet)
        return [(s.get_flag(i, "isDone"), s.get_flag(i, "error"))
                for i in range(len(s.rows))]


@pytest.fixture
def env(tmp_path):
    return Env(tmp_path)
