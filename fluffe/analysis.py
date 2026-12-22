"""
analysis.py -- small, pure summaries of a recorded run, for the live display.

Nothing here changes what is saved: the data files always hold the full time
series.
"""

from __future__ import annotations

import numpy as np

_MAX_BINS = 250


def phase_average(t, data, period: float, n_bins: int = None):
    """
    Average `data` (n, k), sampled at times `t` (n,), over the phase of a
    cycle of length `period`.

    Returns (phase, mean): bin centres as a fraction of the period in (0, 1),
    and the mean of every sample falling in each bin, shape (n_bins, k).
    By default there is one bin per sample of a single period, capped at 250,
    so nothing is smoothed away at ordinary sample rates.
    """
    t = np.asarray(t, dtype=float)
    data = np.asarray(data, dtype=float)
    if data.ndim == 1:
        data = data[:, None]
    if period <= 0 or len(t) < 2:
        raise ValueError("phase_average needs a positive period and some data")
    if n_bins is None:
        per_period = period / np.median(np.diff(t))
        n_bins = int(min(_MAX_BINS, max(4, np.floor(per_period + 1e-6))))
    cycle = t / period
    index = np.minimum((np.mod(cycle, 1.0) * n_bins).astype(int), n_bins - 1)
    counts = np.bincount(index, minlength=n_bins)
    mean = np.full((n_bins, data.shape[1]), np.nan)
    filled = counts > 0
    for j in range(data.shape[1]):
        sums = np.bincount(index, weights=data[:, j], minlength=n_bins)
        mean[filled, j] = sums[filled] / counts[filled]
    phase = (np.arange(n_bins) + 0.5) / n_bins
    return phase, mean
