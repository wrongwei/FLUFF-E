"""
FLUFF-E: automated unsteady-aerodynamics experiments with a 6-DoF robot arm
(UFactory xArm 6), a 6-axis load cell (ATI Mini40 via NI-DAQmx) and a
recirculating water channel.

Layering (lower layers never import higher ones):

    config, waveforms, cases      pure data + maths, no hardware
    kinematics, geometry, motion  arm model and DoF <-> pose mapping
    safety                        offline pre-check of every motion
    hardware/                     arm, DAQ, pump drivers (real + simulated)
    clocksync, datafile, series   timing, output files, series folder
    runner, runner_process        the experiment state machine
    gui/                          Qt front end (talks to the runner only)
"""

__version__ = "1.0.0"
