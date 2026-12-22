"""
estimate.py -- how long a series will take.

A rough figure (transit moves are approximated), used for the run-time
estimate in the GUI before a series starts and for the progress bar and
time remaining while it runs. Pure arithmetic: no hardware, no simulation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import RigConfig
from .geometry import RigGeometry

RUN_OVERHEAD_S = 3.0    # lead-in, hold and saving, per run
AIR_SETTLE_S = 2.0      # pause after lifting out, before a run in air


@dataclass
class SeriesOptions:
    wait_s: float = 10.0
    include_inertial: bool = False
    dry_between_runs: bool = False
    auto_zero: bool = False


def _distance(pose_a, pose_b) -> float:
    return float(np.linalg.norm(np.asarray(pose_a[:3]) - np.asarray(pose_b[:3])))


def case_seconds(case, speed_before, geo: RigGeometry, rig: RigConfig,
                 opts: SeriesOptions, air_lift: float = None) -> float:
    """
    Duration of one case. `speed_before` is the flume speed (cm/s) when the
    case starts; a change adds the flume settling time. `air_lift` is how
    far the in-air run is raised, when known.
    """
    transit = rig.arm.transit_speed_mm_s
    neutral, rest = geo.neutral_pose(), geo.rest_pose(case.means)
    t = opts.wait_s + case.t_total + RUN_OVERHEAD_S + _distance(neutral, rest) / transit
    if rig.flume.enabled and case.flume_speed_cm_s != speed_before:
        t += rig.flume.settle_s
    if opts.dry_between_runs:
        t += 2.0 * _distance(geo.dry_pose(), rest) / transit
    if opts.include_inertial:
        lift = _distance(neutral, rest) if air_lift is None else air_lift
        t += case.t_total + RUN_OVERHEAD_S + AIR_SETTLE_S + lift / transit
    return t


def zero_seconds(cases, geo: RigGeometry, rig: RigConfig,
                 flume_running: bool = False) -> float:
    """Duration of an automatic zero: one measurement per distinct immersion."""
    first = {}
    for c in cases:
        first.setdefault(float(c.dofs["plunge"].mean), c)
    if not first:
        return 0.0
    transit = rig.arm.transit_speed_mm_s
    here, t = geo.neutral_pose(), 0.0
    for case in first.values():
        rest = geo.rest_pose(case.means)
        t += (_distance(here, rest) / transit + rig.daq.zero_wait_s
              + rig.daq.zero_duration_s + 1.0)
        here = rest
    if flume_running and rig.flume.enabled:
        t += rig.flume.zero_settle_s
    return t


def series_seconds(cases, geo: RigGeometry, rig: RigConfig, opts: SeriesOptions,
                   air_lift: dict = None, speed_before: float = 0.0,
                   flume_running: bool = False):
    """
    (seconds per case, seconds for the automatic zero) for `cases` run in
    order. `air_lift` maps case number -> lift of its in-air run where known.
    """
    per_case = []
    speed = 0.0 if opts.auto_zero else speed_before
    for case in cases:
        per_case.append(case_seconds(case, speed, geo, rig, opts,
                                     (air_lift or {}).get(case.number)))
        speed = case.flume_speed_cm_s
    zero = zero_seconds(cases, geo, rig, flume_running) if opts.auto_zero else 0.0
    return per_case, zero
