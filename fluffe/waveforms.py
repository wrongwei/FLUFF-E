"""
waveforms.py -- periodic waveform shapes and amplitude envelopes.

Pure maths, vectorised with numpy, no hardware. Every shape is a function of
phase angle theta (radians) with unit amplitude and period 2*pi, starting at
zero and rising, like sin(theta).

To add a waveform type: write a `shape(theta, cfg) -> array` function and
register it in WAVEFORMS. Nothing else in the code base needs to change.
"""

from __future__ import annotations

import numpy as np


# ----------------------------------------------------------------------
# Unit shapes
# ----------------------------------------------------------------------
def sine(theta, corner_fraction=0.0):
    return np.sin(theta)


def triangle(theta, corner_fraction=0.1):
    """
    Triangle wave with parabolic (constant-acceleration) corners.

    corner_fraction is the fraction of the period spent in the blend at each
    peak (0 = ideal triangle, 0.5 = fully parabolic). The result is rescaled
    so the peaks are exactly +/-1.
    """
    theta = np.asarray(theta, dtype=float)
    c = float(np.clip(corner_fraction, 0.0, 0.5))
    # x runs linearly -pi/2 .. +pi/2 .. -pi/2: the ideal triangle is x*(2/pi).
    x = np.arcsin(np.clip(np.sin(theta), -1.0, 1.0))
    slope = 2.0 / np.pi
    if c <= 0.0:
        return slope * x
    delta = np.pi * c                     # half-width of the blend, in phase
    ax = np.abs(x)
    knee = np.pi / 2.0 - delta            # where the straight part ends
    d = np.clip(ax - knee, 0.0, None)     # distance into the blend
    y = slope * np.minimum(ax, knee) + slope * d - slope / (2.0 * delta) * d**2
    peak = 1.0 - delta / np.pi
    return np.sign(x) * y / peak


WAVEFORMS = {
    "sine": sine,
    "triangle": triangle,
}


def normalise_wave_name(name) -> str:
    """Spreadsheet cell -> waveform key. Blank means sine."""
    if name is None:
        return "sine"
    key = str(name).strip().lower()
    if key in ("", "sin", "sine", "sinusoid", "sinusoidal"):
        return "sine"
    if key in ("tri", "triangle", "triangular"):
        return "triangle"
    return key      # unknown names are reported by Case.validate()


def waveform(kind: str, theta, asym: float = 1.0, corner_fraction: float = 0.1):
    """
    Unit-amplitude waveform, optionally asymmetric.

    asym is the amplitude fraction: the positive peak is +1 and the negative
    peak is -asym (1 = symmetric, 0.5 = the negative excursion is half the
    positive one). The asymmetry is applied as a scale-and-shift of the
    symmetric shape, so the motion stays smooth -- no kink at the zero
    crossing.
    """
    shape = WAVEFORMS[kind](theta, corner_fraction)
    if asym == 1.0:
        return shape
    return 0.5 * (1.0 + asym) * shape + 0.5 * (1.0 - asym)


# ----------------------------------------------------------------------
# Amplitude envelopes
# ----------------------------------------------------------------------
def linear_ramp(x, corner_fraction: float = 0.1):
    """
    0 -> 1 ramp over x in [0, 1]: linear, with a short parabolic blend at
    each end so the amplitude's rate of change never jumps (no velocity step
    at the start or end of the start-up periods).
    """
    x = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
    c = float(np.clip(corner_fraction, 0.0, 0.5))
    if c <= 0.0:
        return x
    v = 1.0 / (1.0 - c)                   # slope of the straight part
    lo = v * x**2 / (2.0 * c)
    mid = v * (x - c / 2.0)
    hi = 1.0 - v * (1.0 - x) ** 2 / (2.0 * c)
    return np.where(x < c, lo, np.where(x > 1.0 - c, hi, mid))


def cosine_fade(x):
    """1 -> 0 fade over x in [0, 1] with zero slope at both ends."""
    x = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
    return 0.5 * (1.0 + np.cos(np.pi * x))
