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
- **Six degrees of freedom**, each with a static offset plus an oscillation
  with its own amplitude, frequency, phase and waveform (sine, triangle, and
  asymmetric versions of both).
- **Every motion is pre-checked offline** against arm reach, joint limits,
  speed and acceleration limits, and a safe zone (walls, floor, ceiling, water
  line) before anything moves. Impossible cases are flagged and skipped.
- **Synchronised data**: the DAQ sample clock is the time base. Arm set-points
  are computed from DAQ time, so load-cell samples and kinematics share one
  clock.
- **Gentle by design**: amplitudes and mean angles ramp in and out, transits
  are slow, Stop fades the motion out and parks the arm, E-STOP halts
  immediately.
- **Load-cell zero**: by button, or automatically at the start of a series at
  every immersion used.
- **Optional extras**: repeat each case in air (inertial tare), lift the load
  cell out of the water between runs, set the flume speed through the pump
  VFDs, move the propulsor to a position by hand.
- **Simulated hardware** for trying a spreadsheet without the rig.

## Coordinates and the six degrees of freedom

Everything you enter or read is in the **lab frame**: origin at the centre of
the arm base, **+x downstream, +z up, +y to the left when facing downstream**.

| DoF | Motion | Positive direction |
|---|---|---|
| `surge`, `sway`, `plunge` | translation along x, y, z (mm) | downstream, left, up |
| `roll`, `pitch`, `yaw` | rotation about x, y, z (deg) | right-hand rule |

**Zero position** (every value 0): propulsor midway between the test-section
walls, abeam of the arm base, its top at the water surface, unrotated. So
`plunge_mean_mm = -50` puts the top of the propulsor 50 mm under water.

**Rotation axes.** Each rotation is about its own axis, parallel to x, y or
z, and you choose where each one passes (*Attachment…*). Positions are
measured from the top corner of the propulsor on its leading edge: x along
the chord toward the trailing edge, y across the thickness (left facing
downstream), z up. By default all three pass through the point where the
arm's flange axis meets the top of the propulsor. Surge, sway and plunge
move the three axes together. The positions are written in the header of
every data file.

When several rotations are combined, the default is
`R = Rx(roll)·Ry(pitch)·Rz(yaw)`: the roll axis is fixed, the pitch axis
tilts with the roll, and the yaw axis (the propulsor's own span direction)
with both. `rig.json → frame.yaw_axis = "lab"` selects the ship convention
instead.

![Facility sketch](docs/facility_sketch.png)

The sketch is drawn to scale from the settings files by
`python -m fluffe.sketch` (also *Show sketch…* in the settings dialogs). If it
does not match the facility, neither does the safety check.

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
| `rig.json` | arm IP and limits, lab-frame orientation, DAQ channels and calibration file, pump ports and speed calibration, timings | text editor |
| `safe_zone.json` | walls, streamwise limits, floor, wall top, ceiling, water surface and station, in the lab frame | GUI → **Safe zone…** |
| `attachment.json` | arm flange to top of propulsor, propulsor span / chord / thickness, where the flange axis crosses the chord, arm flange to load cell, positions of the roll / pitch / yaw axes | GUI → **Attachment…** |

The streamwise limits (`x_min`, `x_max`) are **placeholders**, and real
hardware will not start until you have checked every value and ticked *"I have
checked these values against the facility"*.

**The arm stays dry.** Only the sting, load cell and propulsor may go near
or into the water. The pre-check refuses any motion that would bring the arm
itself (its padded links, or the rim of its end flange when tilted) within
50 mm of the water surface (`rig.json → arm.arm_water_clearance_mm`). With
the propulsor upright, its top can therefore go at most (flange-to-top
distance − 50 mm) under water: 110 mm with the default 160 mm.

**Low ceiling.** The ceiling is 603 mm above the arm base, which limits how
high the arm can lift. It is drop tile, so the arm may come within 5 mm of it
(`ceiling_margin_mm` under *Safe zone…*; walls and floor keep 20 mm). A
propulsor whose tip is more than about 330 mm below the arm flange cannot be
lifted fully clear of the water at the station: the neutral pose is then as
high as the arm can go (a warning says how much stays immersed) and runs in
air that need more height are flagged as not possible. The limit includes
65 mm of padding around the arm links (`rig.json → arm.link_radius_mm`);
measure the elbow and reduce it if that is too cautious.

**Neutral position.** This is where the arm starts from, returns to after a
series and goes when stopped. By default it is straight above the zero
position, high enough for the propulsor to clear the water. *Neutral
position…* shows where that is and can instead make the arm's **current**
position the neutral position: the arm is read, not moved, and the position
is accepted only if it is upright and passes the same safety checks as any
other pose. If the arm is somewhere else when a job starts, it first goes to
neutral along a simulated path — lifting then moving across, or across then
lifting if the ceiling rules out the first — after asking you.

## Running a series

1. **Spreadsheet** — *Browse…* to a case list, or *New from template…* for an
   example ([examples/example_series.xlsx](examples/example_series.xlsx)).
   One row is one case; the row number is the case number.

   | Columns | Meaning |
   |---|---|
   | `<dof>_mean_deg` / `_mean_mm` | static offset from the zero position (blank = 0) |
   | `<dof>_amp_deg` / `_amp_mm` | amplitude of the positive excursion about the mean |
   | `<dof>_freq_hz`, `<dof>_phase_deg` | frequency; phase at the start of the measurement |
   | `<dof>_wave` | `sine` or `triangle` (blank = sine) |
   | `<dof>_asym` | amplitude fraction, 0–1. 1 = symmetric; 0.5 = negative excursion is half the positive one |
   | `n_periods` | measured periods, counted at the lowest frequency in the case |
   | `n_startup` | ramp-up periods; the same number is used to ramp down |
   | `flume_speed_cm_s` | flow speed |
   | `isDone`, `error` | written by the program: done = 1; error 1 = motion not possible, 2 = failed while running |

   `<dof>` is `roll`, `pitch`, `yaw`, `surge`, `sway` or `plunge`. The
   equilibrium immersion is `plunge_mean_mm`. For a static case give a mean
   offset and a frequency (which sets the length of a "period") but no
   amplitude.

2. **Data folder** — a subfolder named after the spreadsheet is created in it.
   If it already exists you choose: overwrite, add the missing cases, or cancel.
3. **Options** — wait between cases (default 10 s), sampling rate (default
   1000 Hz), file-name addendum, inertial runs, drying, auto zero, simulation.
   The estimated run time and number of cases update as you edit.

   The sampling rate is the load cell's, on the DAQ clock. The arm is slower:
   set-points go out at 200 Hz and its position is read back at about 100 Hz
   (`rig.json → arm.servo_rate_hz`, `pose_poll_divider`), then interpolated
   onto the load-cell sample times for the `_act` columns.
4. **Check cases** (optional) runs the pre-check alone and colours the table.
5. **Start series.** The pre-check runs first; if some cases are not possible
   you are told how many and can continue without them or cancel. Then, per case:

   set flume speed → move to the case's mean position → wait (+30 s if the
   flume speed changed) → ramp up → **measure** → ramp down → save →
   *(optional: lift out, repeat in air, save)*

   Mean translations are reached before the run with the propulsor upright;
   mean angles are ramped in and out together with the oscillation.

6. **Stop** fades the motion out, lifts the propulsor out of the water and
   ends the series. **E-STOP** halts the arm where it is, stops the flume and
   sends nothing more; recover from UFactory Studio. (With nothing running,
   E-STOP stops the flume.)

   The flume is always stopped when a series ends, whether it finished, was
   stopped, or hit a fatal error. A collision or arm fault during a
   run flags the case `error = 2`, parks the arm and ends the series.

Every log line is also written to `logs/fluffe_YYYY-MM-DD.log` next to the
config folder, so an error message can be read (or sent on) afterwards.

The window shows the running case (highlighted row), run time, time remaining
and case count, a progress bar, one period of the demanded translations and
rotations, forces and moments of the previous case (full time history or
phase-averaged), its mean loads, and a time-stamped log.

### Zeroing the load cell

- **Zero load cell** averages the load cell for 10 s where it is and
  subtracts the result from every later series, until *Clear*.
- **Auto zero** does it at the start of a series: the flume is stopped (and
  given 2 min to settle if it was running), the propulsor is lowered to each
  immersion used in the series, and after a 10 s wait a zero is taken there.
  Each case uses the zero of its own immersion.

Zeros are saved in `<data folder>/Zeros/zeros_YYMMDD_HHmm.txt`. The raw
voltages are always saved too, so a zero can be undone or redone afterwards.

### Moving the arm and setting the flume by hand

- **Go to position…** takes six values measured from the zero position. The
  move is simulated first; the arm then goes to neutral, across to the
  position with the propulsor upright, rotates in place, and stays there.
- **Return to neutral** straightens the propulsor, lifts it straight up and
  parks it out of the water, centred.
- **Set flume speed…** sets the pump motor speed in Hz (0 stops the flume).
  A series started afterwards takes over: it sets each case's speed itself.

## Output

`<data folder>/<series>/` contains a copy of the spreadsheet (flags updated as
the series runs) and, per case, a text file and a MATLAB file:

```
series_0001_YYMMDD-HHmm.txt / .mat             in water
series_0001in_YYMMDD-HHmm.txt / .mat           in air (inertial)
series_<addendum>_0001_YYMMDD-HHmm.txt / .mat  with a file-name addendum
```

The header (`#` lines in the text file, `header` struct in the `.mat`) holds
the kinematics, the spreadsheet path, the demanded flume speed and pump
setting, the zero offsets and the calibration matrix. Columns, one row per
DAQ sample, `t = 0` at the first measured sample:

```
t_s | V0..V5 (raw volts) | Fx Fy Fz (N) Tx Ty Tz (N·m) | <dof>_dem ×6 | <dof>_act ×6
```

Forces are in the load-cell frame, with the zero offsets subtracted (none if
the load cell was not zeroed). `<dof>_dem` is the demanded motion including
its static offset; `<dof>_act` is the arm's reported pose interpolated onto
the sample times. The `.mat` also has the arm data at its native rate
(`arm.t`, `arm.actual`).

## Architecture

```
run_gui.py
fluffe/
  config.py  waveforms.py  cases.py  flume.py     settings, wave shapes, spreadsheet, pump calibration
  kinematics.py  geometry.py  motion.py           arm model, frames and rig geometry, DoF → arm pose
  safety.py                                       offline pre-check of every motion
  estimate.py  analysis.py  sketch.py             run-time estimate, phase average, facility drawing
  hardware/   xarm_arm  ni_daq  vfd  sim  rig     one interface per device, real and simulated
  clocksync.py  zeroing.py  datafile.py  series.py   DAQ-time clock, zeros, output files, series folder
  runner.py  runner_process.py                    the jobs (series, manual move, zero), in their own process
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
