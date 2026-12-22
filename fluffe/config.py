"""
config.py -- all rig settings, as plain dataclasses saved to JSON text files.

Three files live in <repo>/config/:

    rig.json         hardware + motion-limit settings (edit by hand)
    safe_zone.json   facility geometry: walls, floor, ceiling, waterline
                     (edited from the GUI)
    attachment.json  size of whatever hangs below the load cell (GUI)
    gui_state.json   last-used paths and options (GUI, not version-controlled)

All lengths are mm and all angles degrees unless the name says otherwise.
Positions are in the ARM BASE frame, verified on this rig by jogging:
+Z up, flow along -Y, +X toward the far flume wall.

Unknown keys in a file are ignored (with a warning) and missing keys take the
defaults below, so files written by older versions keep loading.
"""

from __future__ import annotations

import json
import os
import warnings
from dataclasses import dataclass, field, fields, is_dataclass, asdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "config"


# ----------------------------------------------------------------------
# Generic JSON <-> dataclass helpers
# ----------------------------------------------------------------------
def _from_dict(cls, data: dict):
    """Build dataclass `cls` from a dict, recursing into nested dataclasses."""
    kwargs = {}
    known = {f.name: f for f in fields(cls)}
    for key, value in data.items():
        if key not in known:
            warnings.warn(f"{cls.__name__}: ignoring unknown setting '{key}'")
            continue
        default = getattr(cls(), key)
        if is_dataclass(default) and isinstance(value, dict):
            value = _from_dict(type(default), value)
        kwargs[key] = value
    return cls(**kwargs)


def load_config(cls, path: Path):
    """Load `cls` from JSON at `path`; return defaults if the file is missing."""
    path = Path(path)
    if not path.exists():
        return cls()
    with open(path, "r", encoding="utf-8") as f:
        return _from_dict(cls, json.load(f))


def save_config(obj, path: Path) -> None:
    """Write a dataclass to JSON atomically (temp file, then replace)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(asdict(obj), f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


# ----------------------------------------------------------------------
# Facility geometry ("safe zone")
# ----------------------------------------------------------------------
@dataclass
class SafeZone:
    """
    Keep-in volume for the arm and everything attached to it, relative to
    the arm base.

    Below `z_wall_top` every moving part must stay between the test-section
    walls (x_min..x_max, y_min..y_max) and above the floor. Above the wall
    tops only the ceiling applies, because the arm reaches over the wall.
    Set z_wall_top = z_ceiling to make the walls extend all the way up.

    The defaults are PLACEHOLDERS. `confirmed` stays False until the user
    has reviewed and saved the values from the GUI; the runner refuses to
    drive real hardware while it is False.
    """
    x_min: float = 225.0        # near (arm-side) wall, inner face
    x_max: float = 825.0        # far wall, inner face
    y_min: float = -600.0       # downstream limit
    y_max: float = 800.0        # upstream limit
    z_floor: float = -800.0     # test-section floor
    z_wall_top: float = -100.0  # top edge of the test-section walls
    z_ceiling: float = 900.0    # lowest overhead obstruction
    margin_mm: float = 20.0     # extra clearance required everywhere
    water_surface_z: float = -170.0   # free surface (water-level sensor later)
    station_x: float = 525.0    # test-section centreline
    station_y: float = 110.0    # streamwise measurement station
    confirmed: bool = False


@dataclass
class Attachment:
    """
    Envelope of everything below the load cell, as a box centred on the
    load-cell axis and hanging down from its tool-side face.
    """
    length_mm: float = 90.0     # chordwise extent
    width_mm: float = 20.0      # thickness
    height_mm: float = 320.0    # spanwise extent below the load cell
    loadcell_to_flange_mm: float = 200.0  # arm flange -> load-cell tool face


# ----------------------------------------------------------------------
# rig.json
# ----------------------------------------------------------------------
@dataclass
class AxesConfig:
    """
    Unit vectors, in the arm base frame, for each degree of freedom.

    Translations: direction of positive motion.
    Rotations:    rotation axis (right-hand rule gives positive angle).
    The three rotation axes must be mutually perpendicular.

    Defaults for this rig (base +Z up, flow along -Y, +X to the far wall):
      surge + = upstream, heave + = toward the far wall, dive + = deeper,
      pitch about the span (+ = leading edge toward +X, i.e. positive angle
      of attack giving lift along +heave), flap about the streamwise axis,
      row about the cross-stream axis.
    """
    pitch: list = field(default_factory=lambda: [0.0, 0.0, -1.0])
    flap: list = field(default_factory=lambda: [0.0, 1.0, 0.0])
    row: list = field(default_factory=lambda: [1.0, 0.0, 0.0])
    surge: list = field(default_factory=lambda: [0.0, 1.0, 0.0])
    heave: list = field(default_factory=lambda: [1.0, 0.0, 0.0])
    dive: list = field(default_factory=lambda: [0.0, 0.0, -1.0])


@dataclass
class ArmConfig:
    ip: str = "192.168.1.235"
    # Tool frame: TCP sits on the flange axis at the load-cell tool face
    # (plus pivot_below_loadcell_mm); tool_yaw_deg is the TCP-offset yaw
    # already used by the existing rig scripts.
    tool_yaw_deg: float = 142.2
    # Direction of the propulsor chord (attachment "length"), as a rotation
    # about tool z from tool x. 54.9 deg = load-cell +x on this rig.
    chord_angle_in_tool_deg: float = 54.9
    # Rotations pivot about the TCP. 0 puts the pivot at the load cell.
    pivot_below_loadcell_mm: float = 0.0
    # Orientation at rest [roll, pitch, yaw]: tool pointing straight down,
    # yaw = calibrated zero pitch angle.
    equilibrium_rpy_deg: list = field(default_factory=lambda: [180.0, 0.0, 147.67])
    # Joint angles used to seed the simulation when the real arm's angles
    # are not available (elbow-up, tool-down posture near the station).
    seed_joints_deg: list = field(
        default_factory=lambda: [12.0, 12.0, -83.0, 0.0, 71.0, 82.0])

    servo_rate_hz: float = 200.0       # set-point streaming rate
    pose_poll_divider: int = 2         # read actual pose every Nth servo tick
    command_lead_s: float = 0.0        # optional latency pre-compensation

    # Gentle point-to-point moves (positioning, return to neutral).
    transit_speed_mm_s: float = 30.0
    transit_acc_mm_s2: float = 200.0
    stop_ramp_s: float = 2.0           # amplitude fade-out when Stop is pressed
    hold_after_motion_s: float = 0.5   # settle time before leaving servo mode
    auto_recover_after_error: bool = True  # return to neutral after an arm fault

    air_clearance_mm: float = 50.0        # attachment/load cell above water when raised
    arm_water_clearance_mm: float = 40.0  # arm flange must stay this far above water

    # Collision model: capsules around the arm links and the sting.
    link_radius_mm: float = 65.0
    sting_radius_mm: float = 30.0

    # Limits enforced by the pre-check (deliberately below the xArm 6 hard
    # limits of 180 deg/s and 1 m/s so that nothing is ever driven near them).
    joint_limits_deg: list = field(default_factory=lambda: [
        [-360.0, 360.0], [-118.0, 120.0], [-225.0, 11.0],
        [-360.0, 360.0], [-97.0, 180.0], [-360.0, 360.0]])
    joint_limit_margin_deg: float = 3.0
    max_joint_speed_deg_s: float = 150.0
    max_joint_acc_deg_s2: float = 900.0
    max_tcp_speed_mm_s: float = 700.0
    max_tcp_acc_mm_s2: float = 6000.0
    max_tilt_deg: float = 60.0         # largest allowed flap/row excursion

    # Before streaming starts the arm must already be at the first set-point.
    start_tol_mm: float = 2.0
    start_tol_deg: float = 1.0
    # Allowed mismatch between this code's arm model and the controller.
    model_tol_mm: float = 3.0
    model_tol_deg: float = 0.5
    branch_tol_deg: float = 5.0        # simulated vs actual joint angles


@dataclass
class MotionConfig:
    # Fraction of a period spent in the parabolic blend at each triangle
    # corner (an ideal triangle needs infinite acceleration).
    triangle_corner_fraction: float = 0.1
    # Fraction of the ramp spent in the smooth blend at each end of the
    # linear start-up / cool-down amplitude ramp.
    ramp_corner_fraction: float = 0.1
    min_startup_periods: float = 1.0
    check_rate_hz: float = 100.0       # time resolution of the pre-check


@dataclass
class DaqConfig:
    channels: str = "Dev1/ai0:5"       # six gauge voltages, in calibration order
    rate_hz: float = 1000.0            # hardware sample clock
    terminal_config: str = "DEFAULT"
    cal_file: str = "FT75200/FT75200.cal"   # relative to the repo root
    # Abort a case if any axis moves this fraction of its rating away from
    # the at-rest reading, or any gauge nears the +/-10 V rail. 0 disables.
    overload_fraction: float = 0.9
    saturation_volts: float = 9.8


@dataclass
class FlumeConfig:
    enabled: bool = True
    ports: list = field(default_factory=lambda: ["COM3", "COM4"])  # one per pump VFD
    baudrate: int = 9600
    device_id: int = 1
    speed_register: int = 895          # holding register: frequency in Hz x 100
    # Linear calibration: 40 Hz (setting 4000) gives about 80 cm/s.
    setting_per_cm_s: float = 50.0
    max_setting: int = 5000            # 50 Hz
    settle_s: float = 60.0             # wait after a speed change


@dataclass
class RigConfig:
    arm: ArmConfig = field(default_factory=ArmConfig)
    axes: AxesConfig = field(default_factory=AxesConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)
    daq: DaqConfig = field(default_factory=DaqConfig)
    flume: FlumeConfig = field(default_factory=FlumeConfig)


@dataclass
class GuiState:
    spreadsheet: str = ""
    output_dir: str = ""
    wait_s: float = 10.0
    include_inertial: bool = False
    dry_between_runs: bool = False
    stop_pumps_at_end: bool = True
    simulate: bool = False


# ----------------------------------------------------------------------
# Convenience loaders (one file per dataclass)
# ----------------------------------------------------------------------
_FILES = {
    RigConfig: "rig.json",
    SafeZone: "safe_zone.json",
    Attachment: "attachment.json",
    GuiState: "gui_state.json",
}


def config_path(cls, config_dir: Path = None) -> Path:
    return Path(config_dir or CONFIG_DIR) / _FILES[cls]


def load(cls, config_dir: Path = None):
    """Load one of the config dataclasses from its standard file."""
    return load_config(cls, config_path(cls, config_dir))


def save(obj, config_dir: Path = None) -> None:
    """Save a config dataclass to its standard file."""
    save_config(obj, config_path(type(obj), config_dir))


def resolve_path(p: str) -> Path:
    """Paths in rig.json may be relative to the repository root."""
    path = Path(p)
    return path if path.is_absolute() else REPO_ROOT / path
