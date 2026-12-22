# FLUFF-E — notes for Claude

Automated unsteady-aerodynamics experiments: a UFactory xArm 6 oscillates a
propulsor in a recirculating water channel while an ATI Mini40 load cell is
recorded through an NI DAQ. See [README.md](README.md) for the user guide.

## Priorities, in this order

### 1. Safety

This code moves a real robot arm next to glass walls, water and a load cell
whose torque rating (2 N·m) is easy to exceed. When in doubt, do less.

- **No sudden or aggressive motion.** Every motion starts and ends at rest:
  amplitudes ramp in and out, transits are slow straight lines
  (`transit_speed_mm_s`), Stop fades out over `stop_ramp_s`. Never command a
  step change in position, and never raise a speed, acceleration or load limit
  to make a case "fit" — the case is infeasible (error = 1) instead.
- **The user is always in control.** Stop and E-STOP must work in every state
  (transit, wait, ramp, measurement, saving, recovery). Any new loop or wait
  must poll `Control.stop` / `Control.estop`. Nothing may move the arm without
  the user having pressed Start; nothing may resume on its own after a stop,
  E-stop or error. After an E-stop the software sends no further motion.
- **Pre-check every motion in simulation before it runs.** Every pose the arm
  will pass through (transits, ramps, the motion itself, the in-air repeat) must
  go through `MotionChecker` first. A new kind of motion needs a matching check
  before it is allowed on hardware. Never bypass or weaken a check to get a
  case to run; never commit a `safe_zone.json` with `"confirmed": true`
  unless the user measured it.
- **Never drive hardware from tests or on your own initiative.** Tests use
  `hardware/sim.py` only. Do not connect to the arm (192.168.1.235), start a
  DAQ task, or write to the VFDs (COM3/COM4) unless the user explicitly asks
  for it in that session. Read-only device enumeration is fine.
- A latched arm fault means *send nothing* until `clear_fault()`; drivers raise
  before commanding, not after.
- Units are mm, degrees, seconds, N, N·m, cm/s (flume) everywhere. Say the unit
  in the name (`depth_mm`) when a value crosses a module boundary.

### 2. Comments: concise but thorough

Each module starts with a docstring saying what it is for and what it must
not do. Comment the *why* (sign conventions, timing assumptions, safety
reasoning), not the *what*. No commented-out code, no change logs in comments.

### 3. Unit tests for every critical feature

Anything that decides whether or how the arm moves, what gets recorded, or
when a series stops needs a test: waveforms, case parsing, kinematics, safety
checks, clock sync, file formats, driver wrappers (against fakes), and the
runner's stop / E-stop / fault / overload paths. A bug fix comes with the test
that would have caught it.

```
.venv/Scripts/python.exe -m pytest tests -q -p no:cacheprovider
```

(about 2 minutes; `python` on PATH is not the right interpreter — use the
venv, which sees the Miniforge site-packages with nidaqmx and the xArm SDK.)

### 4. Modular: new features without large refactors

Layering — lower layers never import higher ones:

| Layer | Modules | Rule |
|---|---|---|
| Data and maths | `config`, `waveforms`, `cases`, `flume` | no hardware, no Qt |
| Arm model | `kinematics`, `geometry`, `motion` | pure functions of config |
| Safety | `safety` | offline only; the single place that decides "possible" |
| Hardware | `hardware/` | one interface per device in `base.py`, real + simulated implementations |
| Run | `clocksync`, `datafile`, `series`, `runner`, `runner_process` | no Qt; talks to the GUI through events |
| GUI | `gui/` | never touches hardware; only sends requests and shows events |

Extension points:
- **New waveform:** add a function to `waveforms.WAVEFORMS`.
- **New spreadsheet column:** `cases.canonical_headers()` + `Case`.
- **New device or a replacement (e.g. water-level sensor):** implement the
  interface in `hardware/base.py`, add a simulated twin in `sim.py`, wire it
  in `hardware/rig.py`. `flume.speed_to_setting` already accepts a water depth.
- **New safety rule:** a `*_problem` method in `safety.MotionChecker`.
- **New setting:** a dataclass field in `config.py` (JSON files pick it up;
  missing keys fall back to the default).
- **New GUI display:** subscribe to a runner event in `MainWindow._on_event`.

## Rig facts

- Arm base frame: +Z up, flow along −Y, +X toward the far wall. Equilibrium
  orientation `[180, 0, 147.67]` (yaw 147.67 = zero angle of attack).
- DoF mapping lives in `config/rig.json` → `axes` and `motion.DofFrame`:
  pitch about the span (+ = angle of attack up), flap about the stream axis,
  row about the cross-stream axis, surge +Y (upstream), heave +X, dive −Z.
- DAQ is a USB-6423, `Dev1/ai0:5`; its sample clock is the time base for
  everything. Arm set-points are evaluated at DAQ time (`clocksync.ClockSync`).
- VFDs: Modbus RTU, register 895, value = Hz × 100, max 5000; 4000 ≈ 80 cm/s.
- Controller feasibility is asked through inverse-kinematics queries only.
  Do not use `set_simulation_robot` or `set_only_check_type`: a mistake there
  moves the real arm.
- `legacy/` holds the original student scripts for reference; nothing imports it.

## Workflow

- Do not commit or push unless asked. Data folders and `config/gui_state.json`
  are git-ignored; `config/rig.json`, `safe_zone.json`, `attachment.json`
  are tracked.
- After any change to motion, safety or the runner: run the full tests, then
  a simulated series from the GUI (`python run_gui.py --sim`) before the user
  tries it on the rig, and tell the user to start with a small-amplitude case.
