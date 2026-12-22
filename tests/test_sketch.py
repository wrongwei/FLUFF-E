"""The facility sketch is drawn from the same settings the safety check uses."""

import pytest

pytest.importorskip("matplotlib")

from fluffe import config as cfg          # noqa: E402
from fluffe.sketch import draw_facility, main, sketch_png   # noqa: E402


def texts(fig):
    out = [t.get_text() for t in fig.texts]
    for ax in fig.axes:
        out += [t.get_text() for t in ax.texts] + [ax.get_title(loc="left")]
    return "\n".join(out)


def test_sketch_shows_the_dimensions_in_use():
    fig = draw_facility(cfg.RigConfig(), cfg.SafeZone(), cfg.Attachment())
    text = texts(fig)
    for expected in ("228.1 mm (8.98 in)",            # arm base to the near wall
                     "609.6 mm (24.00 in)",           # test-section width
                     "603.25 mm", "(23.75 in)",       # ceiling above the base
                     "wall tops 6.35 mm (0.25 in)",
                     "809.63 mm", "(31.88 in)",       # depth of the test section
                     "load cell: 133.35 mm (5.25 in)",
                     "top of the propulsor: 160 mm",
                     "span\n140 mm", "PLACEHOLDER",
                     "looking downstream", "Plan view", "leading edge",
                     "flange axis is\n    45 mm behind the leading edge"):
        assert expected in text
    legend = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert legend[-3:] == ["roll axis (seen end-on)", "pitch axis", "yaw axis"]
    assert "above the water" in text                  # the neutral pose clears the water


def test_sketch_follows_the_settings():
    zone, att = cfg.SafeZone(), cfg.Attachment(span_mm=300.0)
    zone.y_min += 50.0
    text = texts(draw_facility(cfg.RigConfig(), zone, att))
    assert "278.1 mm" in text and "span\n300 mm" in text
    assert "UNDER water" in text                      # too long to lift under this ceiling


def test_sketch_png_and_command_line(tmp_path):
    png = sketch_png(cfg.RigConfig(), cfg.SafeZone(), cfg.Attachment())
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 20000
    out = tmp_path / "docs" / "sketch.png"
    assert main([str(out)]) == 0 and out.stat().st_size > 20000
