"""
FLUFF-E: automated unsteady-aerodynamics experiments with a 6-DoF robot arm
(UFactory xArm 6), a 6-axis load cell (ATI Mini40 via NI-DAQmx) and a
recirculating water channel.

Layering (lower layers never import higher ones):

    config, waveforms, cases      pure data + maths, no hardware
    kinematics, geometry, motion  arm model, frames, DoF <-> pose mapping
    safety                        offline pre-check of every motion
    estimate, analysis, sketch    run-time estimate, summaries, facility drawing
    hardware/                     arm, DAQ, pump drivers (real + simulated)
    clocksync, zeroing, datafile, series
                                  timing, load-cell zero, output files, folders
    runner, runner_process        the jobs: series, manual moves, zeroing
    gui/                          Qt front end (talks to the runner only)

Everything the user sees is in the lab frame: x downstream, y to the left
facing downstream, z up, origin at the centre of the arm base.
"""

__version__ = "1.1.0"
