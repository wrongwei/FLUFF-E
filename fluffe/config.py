"""
config.py -- all rig settings, as plain dataclasses saved to JSON text files.

Three files live in <repo>/config/:

    rig.json         hardware + motion-limit settings (edit by hand)
    safe_zone.json   facility geometry: walls, floor, ceiling, waterline
                     (edited from the GUI)
    attachment.json  propulsor size and where it hangs below the arm (GUI)
    gui_state.json   last-used paths and options (GUI, not version-controlled)

All lengths are mm and all angles degrees unless the name says otherwise.

Two coordinate frames are used, both with their origin at the centre of the
arm base (on its mounting plane) and both with z up:

    LAB frame   +x downstream, +z up, +y = z cross x (to the left when
                facing downstream). Everything the user sees is in this
                frame: the safe zone, the six degrees of freedom, the data.
    ARM BASE    the robot's own axes. On this rig, verified by jogging,
                flow runs along base -Y and base +X points to the far wall.
                rig.json -> frame says how the lab frame sits in it.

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
def _inch(inches: float) -> float:
    return round(inches * 25.4, 3)


@dataclass
class SafeZone:
    """
    Keep-in volume for the arm and everything attached to it, in the LAB
    frame (x downstream, y to the left facing downstream, z up; origin at
    the centre of the arm base).

    Below `z_wall_top` every moving part must stay between the test-section
    walls (y_min..y_max), inside the streamwise limits (x_min..x_max) and
    above the floor, each with `margin_mm` to spare. Above the wall tops only
    the ceiling applies (with its own, smaller `ceiling_margin_mm`), because
    the arm reaches in over the wall. Set z_wall_top = z_ceiling to make the
    walls extend all the way up.

    Defaults are the facility as described by the lab (arm on the right-hand
    side of the test section facing downstream, so the test section is at
    +y); the two streamwise limits are still PLACEHOLDERS.
    `confirmed` stays False until the user has reviewed and saved the values
    from the GUI; the runner refuses to drive real hardware while it is False.
    """
    x_min: float = -800.0       # upstream limit            (PLACEHOLDER)
    x_max: float = 600.0        # downstream limit          (PLACEHOLDER)
    # Arm-base centre to the nearer wall: 6.5 in + half the 126 mm base.
    y_min: float = _inch(6.5) + 126.0 / 2.0                  # 228.1
    # The test section is 24 in wide.
    y_max: float = _inch(6.5) + 126.0 / 2.0 + _inch(24.0)    # 837.7
    # The arm base sits 1/4 in above the wall tops; the test section is
    # 31 7/8 in deep; the ceiling is 23.75 in above the arm base.
    z_floor: float = -_inch(0.25) - _inch(31.875)            # -815.975
    z_wall_top: float = -_inch(0.25)                         # -6.35
    z_ceiling: float = _inch(23.75)                          # 603.25
    margin_mm: float = 20.0     # extra clearance required from walls and floor
    # The ceiling is drop tile: brushing it breaks nothing, so the arm may
    # come much closer to it than to the glass.
    ceiling_margin_mm: float = 5.0
    # Typical water depth 24 in (a water-level sensor will set this later).
    water_surface_z: float = -_inch(0.25) - _inch(31.875) + _inch(24.0)  # -206.375
    # The zero position of the propulsor: abeam of the arm base (the arm
    # reaches straight across the flow) and midway between the walls.
    station_x: float = 0.0
    station_y: float = _inch(6.5) + 126.0 / 2.0 + _inch(12.0)  # centreline, 532.9
    confirmed: bool = False


@dataclass
class Attachment:
    """
    What hangs below the arm's end flange, along the flange axis: a sting
    carrying the load cell, then the propulsor.

    For collision checks the propulsor is a box: span (downward) x chord
    (streamwise at rest, leading edge upstream) x thickness, centred on the
    flange axis across its thickness. `flange_axis_from_le_mm` says where
    along the chord the flange axis crosses it.

    Rotation axes. Roll, pitch and yaw are rotations about axes parallel to
    lab x, y and z. Where each axis sits is given relative to the top corner
    of the propulsor on its leading edge, in propulsor coordinates at rest:
        x  along the chord, toward the trailing edge (downstream)
        y  across the thickness, to the left facing downstream
        z  up (negative = down the span)
    An axis needs only the two coordinates perpendicular to it. The defaults
    put all three through the point where the flange axis meets the top of
    the propulsor.
    """
    top_to_flange_mm: float = 160.0       # arm flange -> top of the propulsor
    span_mm: float = 140.0                # propulsor span (below its top)
    chord_mm: float = 90.0                # maximum chord
    thickness_mm: float = 20.0            # maximum thickness
    flange_axis_from_le_mm: float = 45.0  # leading edge -> flange axis, along the chord
    loadcell_to_flange_mm: float = _inch(5.25)   # arm flange -> load cell, 133.35
    roll_axis_y_mm: float = 0.0           # roll axis (parallel to x): y, z
    roll_axis_z_mm: float = 0.0
    pitch_axis_x_mm: float = 45.0         # pitch axis (parallel to y): x, z
    pitch_axis_z_mm: float = 0.0
    yaw_axis_x_mm: float = 45.0           # yaw axis (parallel to z): x, y
    yaw_axis_y_mm: float = 0.0


# ----------------------------------------------------------------------
# rig.json
# ----------------------------------------------------------------------
@dataclass
class FrameConfig:
    """
    How the lab frame sits in the arm base frame, and how the three
    rotations combine.

    The six degrees of freedom are fixed by the lab frame:
        surge, sway, plunge   translation along +x, +y, +z   (mm)
        roll, pitch, yaw      rotation about   +x, +y, +z   (deg, right-hand rule)

    `downstream_in_base` is the lab +x direction in arm-base coordinates.
    The arm is assumed to stand upright, so lab z = base z and the vector
    must be horizontal.

    `yaw_axis` picks the order in which simultaneous rotations combine:
        "body"  R = Rx(roll) Ry(pitch) Rz(yaw): roll is about the fixed
                streamwise axis and yaw about the propulsor's own span axis,
                however it is tilted (a flapping fin that also twists).
        "lab"   R = Rz(yaw) Ry(pitch) Rx(roll): yaw is about the fixed
                vertical and roll about the propulsor's own chord axis (the
                ship / aircraft convention).
    The two are identical whenever only one rotation is used.
    """
    downstream_in_base: list = field(default_factory=lambda: [0.0, -1.0, 0.0])
    yaw_axis: str = "body"


@dataclass
class ArmConfig:
    ip: str = "192.168.1.235"
    # Tool frame: TCP sits on the flange axis at the load cell; tool_yaw_deg
    # is the TCP-offset yaw already used by the existing rig scripts.
    tool_yaw_deg: float = 142.2
    # TCP orientation at rest, as the controller's [roll, pitch, yaw] in the
    # ARM BASE frame: tool pointing straight down, yaw = calibrated zero
    # angle of attack. At rest the propulsor's chord is, by that definition,
    # along the flow with its leading edge upstream.
    equilibrium_rpy_deg: list = field(default_factory=lambda: [180.0, 0.0, 147.67])
    # The neutral (parked) position as joint angles, set from the GUI
    # ("Neutral position..." -> use the arm's current position). None: the
    # default, straight above the zero position with the propulsor clear of
    # the water, or as high as the ceiling allows.
    neutral_joints_deg: list = None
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
    transit_speed_deg_s: float = 5.0   # slow re-orientation (go to position, straighten)
    stop_ramp_s: float = 2.0           # amplitude fade-out when Stop is pressed
    hold_after_motion_s: float = 0.5   # settle time before leaving servo mode
    auto_recover_after_error: bool = True  # return to neutral after an arm fault

    air_clearance_mm: float = 40.0        # propulsor/load cell above water when raised
    # No part of the arm (padded links, rim of the end flange) may come
    # closer to the water than this, so it is never immersed or splashed.
    arm_water_clearance_mm: float = 50.0
    flange_radius_mm: float = 40.0        # radius of the arm's last link / end flange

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
    max_tilt_deg: float = 60.0         # largest allowed roll/pitch excursion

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
    rate_hz: float = 1000.0            # hardware sample clock (the GUI overrides it)
    terminal_config: str = "DEFAULT"
    cal_file: str = "FT75200/FT75200.cal"   # relative to the repo root
    # Abort a case if any axis moves this fraction of its rating away from
    # the at-rest reading, or any gauge nears the +/-10 V rail. 0 disables.
    overload_fraction: float = 0.9
    saturation_volts: float = 9.8
    # Zeroing: settle for zero_wait_s, then average for zero_duration_s.
    zero_duration_s: float = 10.0
    zero_wait_s: float = 10.0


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
    settle_s: float = 30.0             # extra wait in a case that changes the speed
    zero_settle_s: float = 120.0       # wait for still water before an auto zero


@dataclass
class RigConfig:
    arm: ArmConfig = field(default_factory=ArmConfig)
    frame: FrameConfig = field(default_factory=FrameConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)
    daq: DaqConfig = field(default_factory=DaqConfig)
    flume: FlumeConfig = field(default_factory=FlumeConfig)


@dataclass
class GuiState:
    spreadsheet: str = ""
    output_dir: str = ""
    wait_s: float = 10.0
    sample_rate_hz: float = 1000.0
    addendum: str = ""
    include_inertial: bool = False
    dry_between_runs: bool = False
    auto_zero: bool = False
    simulate: bool = False
    phase_average: bool = False        # force/moment graphs: phase-averaged view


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
