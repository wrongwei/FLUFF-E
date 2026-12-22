# FLUFF-E — notes for Claude

Automated unsteady-aerodynamics experiments: a UFactory xArm 6 oscillates a
propulsor in a recirculating water channel while an ATI Mini40 load cell is
recorded through an NI DAQ. See [README.md](README.md) for the user guide.

## Priorities, in this order

### 1. Safety

This code moves a real robot arm next to glass walls, water and a load cell
whose torque rating (2 N·m) is easy to exceed. When in doubt, do less.

- **No sudden or aggressive motion.** Every motion starts and ends at rest:
  amplitudes and mean angles ramp in and out, transits are slow straight
  lines (`transit_speed_mm_s`), re-orientation is slow
  (`transit_speed_deg_s`), Stop fades out over `stop_ramp_s`. Never command a
  step change in position or angle, and never raise a speed, acceleration or
  load limit to make a case "fit" — the case is infeasible (error = 1) instead.
- **The user is always in control.** Stop and E-STOP must work in every state
  (transit, glide, wait, zeroing, ramp, measurement, saving, recovery). Any
  new loop or wait must poll `Control.stop` / `Control.estop`. Nothing may
  move the arm without the user having pressed a button; nothing may resume
  on its own after a stop, E-stop or error. After an E-stop the software sends
  no further motion, and it stops the flume (every job; `_Job._estop_flume`).
- **Pre-check every motion in simulation before it runs.** Every pose the arm
  will pass through must go through `MotionChecker` first, and the arm must
  then follow *the same path* the check simulated:
  - `_move` — a straight translation with the propulsor upright (unambiguous
    for the controller's planner), checked by `march_line`;
  - `_glide` — a re-orientation streamed as set-points, checked by
    `march_dofs` on exactly that path;
  - `_oscillate` — the run, checked by `march_motion`.
  Never hand the controller a move that combines translation with a large
  rotation: how it interpolates orientation is not what the check simulates.
  Travel between resting poses only along checked paths (`_travel`: the
  station's vertical line, or to/from neutral). A new kind of motion needs a
  matching check before it is allowed on hardware. Never bypass or weaken a
  check to get a case to run; never commit a `safe_zone.json` with
  `"confirmed": true` unless the user measured it.
- **Never drive hardware from tests or on your own initiative.** Tests use
  `hardware/sim.py` only. Do not connect to the arm (192.168.1.235), start a
  DAQ task, or write to the VFDs (COM3/COM4) unless the user explicitly asks
  for it in that session. Read-only device enumeration is fine.
- A latched arm fault means *send nothing* until `clear_fault()`; drivers raise
  before commanding, not after.
- Units are mm, degrees, seconds, N, N·m, cm/s (flume) everywhere. Say the unit
  in the name (`span_mm`) when a value crosses a module boundary.

### 2. Comments: concise but thorough

Each module starts with a docstring saying what it is for and what it must
not do. Comment the *why* (sign conventions, timing assumptions, safety
reasoning), not the *what*. No commented-out code, no change logs in comments.

### 3. Unit tests for every critical feature

Anything that decides whether or how the arm moves, what gets recorded, or
when a job stops needs a test: waveforms, case parsing, kinematics, safety
checks, clock sync, zeroing, file formats, driver wrappers (against fakes),
and the runner's stop / E-stop / fault / overload paths. A bug fix comes with
the test that would have caught it.

```
.venv/Scripts/python.exe -m pytest tests -q -p no:cacheprovider
```

(about 5 minutes; `python` on PATH is not the right interpreter — use the
venv, which sees the Miniforge site-packages with nidaqmx and the xArm SDK.
A GUI test that opens a real dialog hangs forever: patch the dialog.)

### 4. Modular: new features without large refactors

Layering — lower layers never import higher ones:

| Layer | Modules | Rule |
|---|---|---|
| Data and maths | `config`, `waveforms`, `cases`, `flume`, `analysis` | no hardware, no Qt |
| Arm model | `kinematics`, `geometry`, `motion`, `estimate`, `sketch` | pure functions of config |
| Safety | `safety` | offline only; the single place that decides "possible" |
| Hardware | `hardware/` | one interface per device in `base.py`, real + simulated implementations |
| Run | `clocksync`, `zeroing`, `datafile`, `series`, `runner`, `runner_process` | no Qt; talks to the GUI through events |
| GUI | `gui/` | never touches hardware; only sends requests and shows events |

Extension points:
- **New waveform:** add a function to `waveforms.WAVEFORMS`.
- **New spreadsheet column:** `cases.canonical_headers()` + `Case`.
- **New device or a replacement (e.g. water-level sensor):** implement the
  interface in `hardware/base.py`, add a simulated twin in `sim.py`, wire it
  in `hardware/rig.py`. `flume.speed_to_setting` already accepts a water depth;
  the water level itself is `SafeZone.water_surface_z`.
- **New safety rule:** a `*_problem` method in `safety.MotionChecker`.
- **New setting:** a dataclass field in `config.py` (JSON files pick it up;
  missing keys fall back to the default).
- **New job for the GUI:** a request dataclass + a `_Job` / `_ArmJob` subclass
  in `runner.py`, dispatched in `runner_process._serve`.
- **New GUI display:** handle a runner event in `MainWindow._ev_<kind>`.

## Rig facts

- **Lab frame** (everything user-facing): origin at the centre of the arm
  base, +x downstream, +z up, +y to the left facing downstream. DoFs: surge,
  sway, plunge along x, y, z; roll, pitch, yaw about x, y, z (right-handed).
  Default rotation order `R = Rx(roll)·Ry(pitch)·Rz(yaw)`.
- **Arm base frame** (what the controller takes): flow along base −Y, base +X
  toward the far wall, so lab x = −Y_base, lab y = +X_base
  (`rig.json → frame.downstream_in_base`). Poses in code are arm-base TCP
  poses; `RigGeometry.to_lab / to_base` convert. Rest orientation
  `[180, 0, 147.67]` (yaw 147.67 = zero angle of attack).
- **Zero position:** propulsor at the station (x = 0, midway between the
  walls), top at the water surface, unrotated. DoF values and static offsets
  are measured from it. Resting poses are always upright; mean rotations are
  ramped with the envelope.
- **Rotation axes** are user settings in `attachment.json`, measured from the
  top leading-edge corner (`RigGeometry.rotation_axes()` → `DofFrame(axes=)`).
  At rest the chord is along the flow, leading edge upstream, by definition
  of the calibrated rest yaw; the TCP stays at the load cell and merely
  swings when an axis does not pass through it.
- **The arm stays dry:** `body()["_arm_bottom"]` (padded links, rim of the
  end flange) must stay `arm_water_clearance_mm` (50) above the water. Only
  the sting, load cell and propulsor may be wetted.
- **Facility** (arm on the right-hand side facing downstream): near wall at
  y = 228.1 mm, test section 24 in wide, wall tops 6.35 mm below the base
  plane, 31 7/8 in deep, 24 in of water, ceiling 603.25 mm above the base.
  `x_min` / `x_max` are still placeholders. `python -m fluffe.sketch` redraws
  `docs/facility_sketch.png` from the config — rerun it after changing defaults.
- **The ceiling is low.** With the arm links padded to 65 mm it limits the
  neutral height: `RigGeometry.neutral_pose()` is clamped to the highest
  reachable park height and `MotionChecker.warnings()` reports the shortfall.
  Tall in-air runs do not fit. The ceiling is drop tile, so by the user's
  decision its margin is 5 mm (`SafeZone.ceiling_margin_mm`); walls and floor
  keep 20 mm. Do not shrink padding or margins further without a measurement
  or a decision from the user.
- **Neutral position:** default as above, or taught from the arm
  (`rig.json → arm.neutral_joints_deg`, written only by `NeutralRunner`, which
  reads the arm and runs the usual checks; it never moves it). A taught
  neutral may be off the station line; `_travel` already goes via neutral
  for anything not on that line. Getting to neutral from elsewhere tries the
  orders in `MotionChecker.APPROACH_ORDERS`, each simulated first.
- **Diagnosing a failed run:** the GUI appends every log line to
  `logs/fluffe_YYYY-MM-DD.log`; read that before asking the user what happened.
- DAQ is a USB-6423, `Dev1/ai0:5`; its sample clock is the time base for
  everything. Arm set-points are evaluated at DAQ time (`clocksync.ClockSync`).
- VFDs: Modbus RTU, register 895, value = Hz × 100, max 5000; 4000 ≈ 80 cm/s.
- Controller feasibility is asked through inverse-kinematics queries only.
  Do not use `set_simulation_robot` or `set_only_check_type`: a mistake there
  moves the real arm.
- `legacy/` holds the original student scripts for reference; nothing imports it.
- Spreadsheets from the first version (DoFs pitch/flap/row/surge/heave/dive,
  a `depth_mm` column) are refused, not converted: "pitch" changed meaning.

## Workflow

- Do not commit or push unless asked. Data folders and `config/gui_state.json`
  are git-ignored; `config/rig.json`, `safe_zone.json`, `attachment.json`
  are tracked.
- After any change to motion, safety or the runner: run the full tests, then
  a simulated series from the GUI (`python run_gui.py --sim`) before the user
  tries it on the rig, and tell the user to start with a small-amplitude case.
