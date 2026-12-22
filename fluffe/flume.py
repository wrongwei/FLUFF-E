"""
flume.py -- flow speed <-> pump setting.

For now a hard-coded linear calibration (rig.json: 40 Hz, i.e. setting 4000,
gives about 80 cm/s). `water_depth_mm` is accepted and ignored so that a
depth-dependent calibration from the planned water-level sensor can be
dropped in here without touching any caller.
"""

from __future__ import annotations

from .config import FlumeConfig


def speed_to_setting(speed_cm_s: float, cfg: FlumeConfig,
                     water_depth_mm: float = None) -> int:
    """Flow speed (cm/s) -> VFD frequency command (Hz x 100)."""
    if speed_cm_s < 0:
        raise ValueError("flume speed must be >= 0")
    setting = int(round(speed_cm_s * cfg.setting_per_cm_s))
    if setting > cfg.max_setting:
        raise ValueError(f"flume speed {speed_cm_s:g} cm/s needs pump setting "
                         f"{setting}, above the limit {cfg.max_setting}")
    return setting


def setting_to_speed(setting: int, cfg: FlumeConfig,
                     water_depth_mm: float = None) -> float:
    """VFD frequency command (Hz x 100) -> expected flow speed (cm/s)."""
    return setting / cfg.setting_per_cm_s
