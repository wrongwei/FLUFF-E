"""
rig.py -- bundle of the three devices, real or simulated.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..config import RigConfig, resolve_path
from ..geometry import RigGeometry
from .base import Arm, Daq, Pumps
from .calibration import Calibration, load_calibration


@dataclass
class Rig:
    arm: Arm
    daq: Daq
    pumps: Pumps
    calibration: Calibration
    simulated: bool

    def close(self):
        """Release every device; never raises (used in cleanup paths)."""
        for release in (self.daq.close, self.arm.disconnect):
            try:
                release()
            except Exception:
                pass


def build_rig(cfg: RigConfig, geo: RigGeometry, simulate: bool,
              sim_time_scale: float = 1.0) -> Rig:
    """Create (but do not connect) the devices."""
    cal = load_calibration(resolve_path(cfg.daq.cal_file))
    if simulate:
        from . import sim
        seed = (cfg.arm.neutral_joints_deg if cfg.arm.neutral_joints_deg is not None
                else cfg.arm.seed_joints_deg)
        arm = sim.SimArm(geo.neutral_pose(), geo.tool, seed, time_scale=sim_time_scale)
        daq = sim.SimDaq(cfg.daq.rate_hz, cal, sim.fake_wrench(arm, geo.neutral_pose()))
        return Rig(arm, daq, sim.SimPumps(), cal, True)

    from .xarm_arm import XArm
    from .ni_daq import NiDaq
    from .vfd import ModbusPumps, DisabledPumps
    f = cfg.flume
    pumps = (ModbusPumps(f.ports, f.baudrate, f.device_id, f.speed_register,
                         f.max_setting) if f.enabled else DisabledPumps())
    return Rig(XArm(cfg.arm.ip),
               NiDaq(cfg.daq.channels, cfg.daq.rate_hz, cfg.daq.terminal_config),
               pumps, cal, False)
