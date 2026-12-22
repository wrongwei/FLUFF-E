"""Waveform shapes and amplitude envelopes."""

import numpy as np
import pytest

from fluffe.waveforms import (cosine_fade, linear_ramp, normalise_wave_name,
                              sine, triangle, waveform)

THETA = np.linspace(0, 2 * np.pi, 20001)


@pytest.mark.parametrize("kind", ["sine", "triangle"])
def test_unit_amplitude_and_period(kind):
    y = waveform(kind, THETA)
    assert y.max() == pytest.approx(1.0, abs=1e-6)
    assert y.min() == pytest.approx(-1.0, abs=1e-6)
    assert y[0] == pytest.approx(0.0, abs=1e-9)             # starts at zero...
    assert y[10] > 0                                        # ...and rises
    assert np.allclose(waveform(kind, THETA + 2 * np.pi), y, atol=1e-9)


def test_ideal_triangle_is_piecewise_linear():
    y = triangle(np.array([0, np.pi / 4, np.pi / 2, np.pi, 3 * np.pi / 2]), 0.0)
    assert np.allclose(y, [0, 0.5, 1, 0, -1], atol=1e-12)


def test_triangle_corners_are_smooth():
    """Rounded corners: bounded acceleration and no velocity jump."""
    y = triangle(THETA, 0.1)
    d = np.gradient(y, THETA)
    dd = np.gradient(d, THETA)
    assert np.abs(np.diff(d)).max() < 1e-3                  # velocity continuous
    sharp = np.abs(np.gradient(np.gradient(triangle(THETA, 0.0), THETA), THETA)).max()
    assert np.abs(dd).max() < sharp / 100                   # far gentler than ideal
    # Straight flanks keep the triangle's constant slope (rescaled for peak 1).
    assert d[np.abs(THETA - 0.1).argmin()] == pytest.approx(2 / np.pi / 0.9, rel=1e-3)


@pytest.mark.parametrize("kind", ["sine", "triangle"])
@pytest.mark.parametrize("asym", [1.0, 0.5, 0.2])
def test_asymmetry_sets_the_negative_excursion(kind, asym):
    y = waveform(kind, THETA, asym=asym)
    assert y.max() == pytest.approx(1.0, abs=1e-6)          # + peak unchanged
    assert y.min() == pytest.approx(-asym, abs=1e-6)        # - peak = asym x + peak
    assert np.abs(np.diff(np.gradient(y, THETA))).max() < 1e-3   # still smooth


def test_wave_names():
    assert normalise_wave_name(None) == "sine"
    assert normalise_wave_name("") == "sine"
    assert normalise_wave_name(" Sine ") == "sine"
    assert normalise_wave_name("TRIANGLE") == "triangle"
    assert normalise_wave_name("square") == "square"        # reported later


def test_linear_ramp():
    x = np.linspace(-0.2, 1.2, 2801)
    r = linear_ramp(x, 0.1)
    assert r[0] == 0 and r[-1] == 1
    assert np.all(np.diff(r) >= -1e-12)                     # monotonic
    assert np.abs(np.diff(np.gradient(r, x))).max() < 0.01  # no slope jump
    mid = (x > 0.2) & (x < 0.8)
    assert np.allclose(np.gradient(r, x)[mid], 1 / 0.9, rtol=1e-6)   # linear part
    assert linear_ramp(0.5, 0.1) == pytest.approx(0.5)
    assert np.allclose(linear_ramp(x, 0.0), np.clip(x, 0, 1))


def test_cosine_fade():
    assert cosine_fade(-1.0) == 1 and cosine_fade(0.0) == 1
    assert cosine_fade(0.5) == pytest.approx(0.5)
    assert cosine_fade(1.0) == pytest.approx(0.0) and cosine_fade(3.0) == pytest.approx(0.0)


def test_sine_matches_numpy():
    assert np.allclose(sine(THETA), np.sin(THETA))
