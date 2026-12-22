# FLUFF-E

Automated unsteady-aerodynamics experiments in a recirculating water channel.
A UFactory xArm 6 drives a propulsor through periodic 6-DoF motions while a
6-axis ATI Mini40 load cell is recorded through an NI DAQ. A spreadsheet lists
the test cases; the GUI checks them, runs them unattended, and shows progress
and loads live. Units throughout: mm, degrees, seconds, N, N·m, and cm/s for
the flume.

## Features

- **Spreadsheet-driven series** (`.xlsx` or `.csv`), editable in the GUI, with
  `isDone` / `error` flags written back so an interrupted series can resume.
- **Six degrees of freedom** — pitch, flap, row (deg) and surge, heave, dive
  (mm) — each with its own amplitude, frequency, phase and waveform (sine,
  triangle, and asymmetric versions of both).
- **Every motion is pre-checked offline** against arm reach, joint limits,
  speed and acceleration limits, and a safe zone (walls, floor, ceiling, water
  line) before anything moves. Impossible cases are flagged and skipped.
- **Synchronised data**: the DAQ sample clock is the time base. Arm set-points
  are computed from DAQ time, so load-cell samples and kinematics share one
  clock.
- **Gentle by design**: amplitudes ramp in and out, transits are slow, Stop
  fades the motion out and parks the arm, E-STOP halts immediately.
- **Optional extras**: repeat each case in air (inertial tare), lift the load
  cell out of the water between runs, set the flume speed through the pump VFDs.
- **Simulated hardware** for trying a spreadsheet without the rig.

## Setup

Requires Windows, Python 3.10+, the [NI-DAQmx driver](https://www.ni.com/en/support/downloads/drivers/download.ni-daq-mx.html),
and the arm on the lab network.

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python run_gui.py          # add --sim to start in simulation
```

Check the three files in [config/](config/) before the first real run:

| File | Contents | Edited from |
|---|---|---|
| `rig.json` | arm IP and limits, DoF axes, DAQ channels and calibration file, pump ports and speed calibration | text editor |
| `safe_zone.json` | walls, floor, wall top, ceiling, water surface and test-section centre, in the arm base frame (mm) | GUI → **Safe zone…** |
| `attachment.json` | propulsor length, width, height (measured from the load cell) and load cell–flange distance | GUI → **Attachment…** |

The safe-zone values shipped here are **placeholders**. Measure them, enter
them, and tick *"I have checked these values against the facility"* — real
hardware will not start until you do.

## Running a series

1. **Spreadsheet** — *Browse…* to a case list, or *New from template…* for an
   example ([examples/example_series.xlsx](examples/example_series.xlsx)).
   One row is one case; the row number is the case number.

   | Columns | Meaning |
   |---|---|
   | `<dof>_amp_deg` / `_amp_mm` | amplitude of the positive excursion |
   | `<dof>_freq_hz`, `<dof>_phase_deg` | frequency; phase at the start of the measurement |
   | `<dof>_wave` | `sine` or `triangle` (blank = sine) |
   | `<dof>_asym` | amplitude fraction, 0–1. 1 = symmetric; 0.5 = negative excursion is half the positive one |
   | `n_periods` | measured periods, counted at the lowest frequency in the case |
   | `n_startup` | ramp-up periods; the same number is used to ramp down |
   | `depth_mm` | immersion of the propulsor mid-span below the water surface |
   | `flume_speed_cm_s` | flow speed |
   | `isDone`, `error` | written by the program: done = 1; error 1 = motion not possible, 2 = failed while running |

   `<dof>` is `pitch`, `flap`, `row`, `surge`, `heave` or `dive`. Blank cells are zero.

2. **Data folder** — a subfolder named after the spreadsheet is created in it.
   If it already exists you choose: overwrite, add the missing cases, or cancel.
3. **Options** — wait between cases, inertial runs, drying, simulation.
4. **Check cases** (optional) runs the pre-check alone and colours the table.
5. **Start series.** The pre-check runs first; if some cases are not possible
   you are told how many and can continue without them or cancel. Then, per case:

   set flume speed → lower to depth → wait → ramp up → **measure** → ramp
   down → save → *(optional: lift out, repeat in air, save)*

6. **Stop** fades the motion out, lifts the propulsor out of the water and
   ends the series. **E-STOP** halts the arm where it is and sends nothing
   more; recover from UFactory Studio. A collision or arm fault during a
   run flags the case `error = 2`, parks the arm and ends the series.

The window shows the running case (highlighted row), run time and time
remaining, a progress bar, one period of the demanded translations and
rotations, forces and moments of the previous case, and a time-stamped log.

## Output

`<data folder>/<series>/` contains a copy of the spreadsheet (flags updated as
the series runs) and, per case, a text file and a MATLAB file:

```
series_0001_YYMMDD-HHmm.txt / .mat       in water
series_0001in_YYMMDD-HHmm.txt / .mat     in air (inertial)
```

The header (`#` lines in the text file, `header` struct in the `.mat`) holds
the kinematics, the spreadsheet path, the demanded flume speed and pump
setting, the equilibrium pose and the calibration matrix. Columns, one row per
DAQ sample, `t = 0` at the first measured sample:

```
t_s | V0..V5 (raw volts) | Fx Fy Fz (N) Tx Ty Tz (N·m) | dem_<dof> ×6 | act_<dof> ×6
```

Forces are in the load-cell frame, untared. `act_*` is the arm's reported
pose interpolated onto the sample times; the `.mat` also has it at its native
rate (`arm.t`, `arm.actual`).

## Conventions

Arm base frame: +Z up, flow along −Y, +X toward the far wall. Positive
**pitch** raises the angle of attack (rotation about the span), **flap** is
about the streamwise axis, **row** about the cross-stream axis; **surge** is
upstream, **heave** toward the far wall, **dive** deeper. Rotations pivot
about the load-cell face. Axes and signs are set in `rig.json` → `axes`.

## Architecture

```
run_gui.py
fluffe/
  config.py  waveforms.py  cases.py  flume.py     settings, wave shapes, spreadsheet, pump calibration
  kinematics.py  geometry.py  motion.py           arm model, rig geometry, DoF → arm pose
  safety.py                                       offline pre-check of every motion
  hardware/   xarm_arm  ni_daq  vfd  sim  rig     one interface per device, real and simulated
  clocksync.py  datafile.py  series.py            DAQ-time clock, output files, series folder
  runner.py  runner_process.py                    series state machine, in its own process
  gui/                                            Qt window; talks to the runner through events only
tests/                                            unit tests, all on simulated hardware
legacy/                                           the original scripts, kept for reference
```

The runner lives in a separate process so GUI work cannot disturb the 200 Hz
set-point loop. The DAQ acquires continuously on its hardware clock; the
runner maps PC time to DAQ time from the arrival of sample blocks and
evaluates the waveform at DAQ time for every set-point. Lower layers never
import higher ones, so a new waveform, device, safety rule or display is a
local change — see [CLAUDE.md](CLAUDE.md).

## Tests

```
.venv\Scripts\python -m pytest tests -q
```

Tests never touch hardware. After changing anything that affects motion, run
them, then a simulated series, then a small-amplitude case on the rig.
