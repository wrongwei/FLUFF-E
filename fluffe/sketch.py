"""
sketch.py -- a to-scale drawing of the facility as the program understands it.

Everything is drawn from the same config objects and arm model the safety
check uses, so the picture is a direct way to verify the safe zone and the
attachment settings against the real facility: if the drawing is wrong, the
pre-check is wrong.

    python -m fluffe.sketch [output.png]      (default: docs/facility_sketch.png)

Two views in the lab frame (x downstream, y to the left facing downstream,
z up, origin at the centre of the arm base):
    left   cross-section, looking downstream
    right  plan view, from above
The arm is drawn at the neutral pose (light) and at the zero position (dark):
propulsor midway between the walls, abeam of the arm base, top at the water
surface.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np

from . import config as cfg
from . import kinematics as kin
from .geometry import RigGeometry

_INK, _MUTED, _DIM = "#191919", "#666666", "#257de0"
_WATER, _WALL, _ARM, _ARM_LIGHT, _PROP = "#d6e9f8", "#4a4a4a", "#2f3b52", "#a9b4c6", "#f47230"
_PARTS = ("base", "upper_arm", "forearm", "wrist")
_AXIS = "#00917a"       # rotation axes


def _inches(mm: float) -> str:
    return f"{mm / 25.4:.2f} in"


def _mm(value: float) -> str:
    """Millimetres with up to two decimals and no trailing zeros."""
    return f"{value + 1e-9:.2f}".rstrip("0").rstrip(".")


def _dim(ax, p0, p1, text, text_offset=(0, 0), ha="center", va="center", rotation=0):
    """Dimension line with arrow heads at both ends and a label at its middle."""
    ax.annotate("", xy=p0, xytext=p1,
                arrowprops=dict(arrowstyle="<->", color=_DIM, lw=1.1,
                                shrinkA=0, shrinkB=0))
    mid = ((p0[0] + p1[0]) / 2 + text_offset[0], (p0[1] + p1[1]) / 2 + text_offset[1])
    ax.text(*mid, text, color=_INK, fontsize=8, ha=ha, va=va, rotation=rotation,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))


def _arm_at(geo: RigGeometry, pose):
    """Collision bodies in lab coordinates at a TCP pose, or None if unreachable."""
    try:
        q = kin.inverse(kin.pose_to_matrix(pose),
                        np.radians(geo.rig.arm.seed_joints_deg), geo.tool)
    except kin.IKError:
        return None
    return {name: (geo.to_lab(pts), r) for name, (pts, r) in geo.body(q).items()}


def _draw_arm(ax, body, axes, colour, envelope, label=None):
    """Arm centre-line, collision envelope, sting and propulsor, projected on `axes`."""
    from matplotlib.patches import Circle, Polygon
    i, j = axes
    if body is None:
        return
    for name in _PARTS:
        pts, r = body[name]
        if envelope:
            for p in pts[::2]:
                ax.add_patch(Circle((p[i], p[j]), r, fc=colour, ec="none", alpha=0.06))
        ax.plot(pts[:, i], pts[:, j], color=colour, lw=3.5, solid_capstyle="round",
                label=label if name == "upper_arm" else None)
    sting, r = body["sting"]
    ax.plot(sting[:, i], sting[:, j], color=colour, lw=2.0)
    prop = body["propulsor"][0]
    hull = _hull(prop[:, [i, j]])
    ax.add_patch(Polygon(hull, closed=True, fc=_PROP, ec=colour, lw=0.8,
                         alpha=0.9 if envelope else 0.35))


def _hull(points: np.ndarray) -> np.ndarray:
    """2-D convex hull (monotone chain); points (n, 2)."""
    pts = sorted(map(tuple, np.round(points, 6)))
    if len(pts) < 3:
        return np.array(pts)

    def half(seq):
        out = []
        for p in seq:
            while len(out) >= 2 and ((out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                                     - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(p)
        return out[:-1]
    return np.array(half(pts) + half(reversed(pts)))


def draw_facility(rig: cfg.RigConfig, zone: cfg.SafeZone, att: cfg.Attachment):
    """Return a matplotlib Figure of the facility, arm and propulsor."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle, Rectangle

    geo = RigGeometry(rig, zone, att)
    z = zone
    neutral, water = geo.neutral_pose(), geo.zero_pose()
    body_n, body_w = _arm_at(geo, neutral), _arm_at(geo, water)
    near, far = sorted((z.y_min, z.y_max), key=abs)
    width, wall = abs(far - near), 19.0         # wall thickness is drawn, not used

    fig = Figure(figsize=(15, 8.6), dpi=110)
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.045, 0.16, 0.50, 0.76])      # cross-section
    top = fig.add_axes([0.60, 0.42, 0.385, 0.50])     # plan view

    # ---------------------------------------------------------- cross-section
    lo, hi = min(near, far), max(near, far)
    ax.add_patch(Rectangle((lo, z.z_floor), hi - lo, z.water_surface_z - z.z_floor,
                           fc=_WATER, ec="none"))
    for y, side in ((lo, -1), (hi, 1)):               # walls and floor
        ax.add_patch(Rectangle((y if side > 0 else y - wall, z.z_floor - wall), wall,
                               z.z_wall_top - z.z_floor + wall, fc=_WALL, ec="none"))
    ax.add_patch(Rectangle((lo - wall, z.z_floor - wall), hi - lo + 2 * wall, wall,
                           fc=_WALL, ec="none"))
    x_left, x_right = hi + 230, min(lo, 0) - 430
    ax.add_patch(Rectangle((x_right, z.z_ceiling), x_left - x_right, 22,
                           fc="#bdbdbd", ec=_WALL, hatch="////", lw=0.6))
    ax.text(x_left - 20, z.z_ceiling + 34, "ceiling", color=_INK, fontsize=9,
            va="bottom", ha="left")
    ax.plot([63, x_right], [0, 0], color=_WALL, lw=1.0, ls=(0, (6, 3)))
    ax.text(x_right + 8, 8, "arm base plane, z = 0", color=_MUTED, fontsize=8, ha="right")
    m = z.margin_mm                                   # keep-in boundary
    ax.plot([lo + m, lo + m, hi - m, hi - m],
            [z.z_wall_top, z.z_floor + m, z.z_floor + m, z.z_wall_top],
            color=_DIM, lw=0.8, ls=":")
    ax.plot([x_left, x_right], [z.z_ceiling - z.ceiling_margin_mm] * 2, color=_DIM,
            lw=0.8, ls=":")
    ax.text(hi - m - 6, z.z_floor + m + 8, f"keep-in limit ({m:g} mm margin)",
            color=_DIM, fontsize=7.5, ha="left", va="bottom")
    ax.text(hi - 40, z.water_surface_z - 30, "water", color="#3f78a8", fontsize=9,
            ha="left")

    _draw_arm(ax, body_n, (1, 2), _ARM_LIGHT, False, "arm at the neutral pose")
    _draw_arm(ax, body_w, (1, 2), _ARM, True,
              "arm at the zero position\n(shaded: collision padding)")
    # Rotation axes at the zero position. Roll (along x) is seen end-on.
    tcp = geo.to_lab(water[:3])
    a_roll, a_pitch, a_yaw = (tcp + a for a in geo.rotation_axes())
    ax.plot(a_roll[1], a_roll[2], marker="o", mfc="none", mec=_AXIS, mew=1.6, ms=9,
            ls="none", label="roll axis (seen end-on)")
    ax.plot([a_pitch[1] - 95, a_pitch[1] + 95], [a_pitch[2]] * 2, color=_AXIS, lw=1.4,
            ls="--", label="pitch axis")
    ax.plot([a_yaw[1]] * 2, [a_yaw[2] + 60, a_yaw[2] - att.span_mm - 45], color=_AXIS,
            lw=1.4, ls="-.", label="yaw axis")
    ax.plot(0, 0, marker="+", color=_INK, ms=12, mew=1.5)
    ax.annotate("origin: centre of the arm base", xy=(0, 0), xytext=(-110, -60),
                fontsize=8, color=_INK, ha="left",
                arrowprops=dict(arrowstyle="->", color=_DIM, lw=1.0))

    # Dimensions (the value the program uses, and the same in inches).
    y_dim = 70.0
    ax.plot([near, near], [z.z_wall_top, y_dim + 15], color=_DIM, lw=0.6)
    _dim(ax, (0, y_dim), (near, y_dim), f"{_mm(abs(near))} mm ({_inches(abs(near))})",
         (0, 30))
    _dim(ax, (near, z.z_floor + 95), (far, z.z_floor + 95),
         f"test section width {_mm(width)} mm ({_inches(width)})", (0, 26))
    xd = hi + 120
    depth = z.z_wall_top - z.z_floor
    _dim(ax, (xd, z.z_floor), (xd, z.z_wall_top),
         f"depth\n{_mm(depth)} mm\n({_inches(depth)})")
    xw = hi - 75
    _dim(ax, (xw, z.z_floor), (xw, z.water_surface_z),
         f"water\n{_mm(z.water_surface_z - z.z_floor)} mm\n"
         f"({_inches(z.water_surface_z - z.z_floor)})", (0, -40))
    xc = x_right + 110
    _dim(ax, (xc, 0), (xc, z.z_ceiling),
         f"ceiling\n{_mm(z.z_ceiling)} mm\n({_inches(z.z_ceiling)})\nabove the base")
    note_y = lo - 75                                  # notes beside the tank, arm side
    ax.annotate(f"wall tops {_mm(-z.z_wall_top)} mm ({_inches(-z.z_wall_top)})\n"
                f"below the base plane",
                xy=(lo - wall / 2, z.z_wall_top), xytext=(note_y, -120),
                fontsize=8, color=_INK, ha="left", va="center",
                arrowprops=dict(arrowstyle="->", color=_DIM, lw=1.0))
    if body_w is not None:                            # flange / load cell / propulsor
        flange = body_w["_flange"][0][0]
        fy, fz = flange[1], flange[2]
        for row, (offset, name) in enumerate((
                (att.loadcell_to_flange_mm, "load cell"),
                (att.top_to_flange_mm, "top of the propulsor"))):
            ax.annotate(f"{name}: {_mm(offset)} mm ({_inches(offset)})\nbelow the arm flange",
                        xy=(fy - 4, fz - offset), xytext=(note_y, -230 - 110 * row),
                        fontsize=8, color=_INK, ha="left", va="center",
                        arrowprops=dict(arrowstyle="->", color=_DIM, lw=1.0))
        ax.plot(fy, fz, marker="_", color=_DIM, ms=14, mew=1.5)
        ax.annotate("arm flange", xy=(fy + 8, fz), xytext=(fy + 150, fz + 60),
                    fontsize=8, color=_INK, ha="center",
                    arrowprops=dict(arrowstyle="->", color=_DIM, lw=1.0))
        tip = fz - att.top_to_flange_mm - att.span_mm
        ys = fy + 85
        _dim(ax, (ys, fz - att.top_to_flange_mm), (ys, tip),
             f"span\n{_mm(att.span_mm)} mm")
        mid = fz - att.top_to_flange_mm - att.span_mm / 2
        ax.annotate("zero position: top of the propulsor\nat the water surface "
                    "(plunge = 0)",
                    xy=(fy - att.thickness_mm / 2, mid), xytext=(note_y, -450),
                    fontsize=8, color=_INK, ha="left", va="center",
                    arrowprops=dict(arrowstyle="->", color=_DIM, lw=1.0))

    ax.set_xlim(x_left, x_right)                      # +y to the LEFT: looking downstream
    ax.set_ylim(z.z_floor - 60, z.z_ceiling + 90)
    ax.set_aspect("equal")
    ax.set_xlabel("y (mm)      far wall  <--  +y        arm side  -->", color=_MUTED)
    ax.set_ylabel("z (mm), up", color=_MUTED)
    ax.set_title("Cross-section, looking downstream (flow goes into the page, +x)",
                 color=_INK, fontsize=11, loc="left")
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.grid(True, color="#e6e6e6", lw=0.5)
    ax.set_axisbelow(True)

    # ---------------------------------------------------------- plan view
    top.add_patch(Rectangle((z.x_min, lo), z.x_max - z.x_min, hi - lo, fc=_WATER, ec="none"))
    for y in (lo, hi):
        top.plot([z.x_min - 150, z.x_max + 150], [y, y], color=_WALL, lw=3)
    for x, name in ((z.x_min, "x min"), (z.x_max, "x max")):
        top.plot([x, x], [lo, hi], color=_DIM, lw=1.0, ls="--")
        top.text(x, hi + 22, f"{name} = {x:g}\n(PLACEHOLDER)", color=_DIM, fontsize=7.5,
                 ha="center", va="bottom")
    _draw_arm(top, body_w, (0, 1), _ARM, True)
    top.add_patch(Circle((0, 0), 63, fc="none", ec=_INK, lw=1.2))
    top.plot(0, 0, marker="+", color=_INK, ms=10, mew=1.3)
    top.text(-80, -4, "arm base", color=_INK, fontsize=8, ha="right", va="center")
    top.plot(z.station_x, z.station_y, marker="x", color=_INK, ms=7, mew=1.5)
    top.annotate(f"zero position\nx = {z.station_x:g} (abeam of the arm base)\n"
                 f"y = {z.station_y:.1f} (midway between the walls)",
                 xy=(z.station_x, z.station_y), xytext=(z.station_x + 190, z.station_y + 150),
                 fontsize=8, color=_INK, arrowprops=dict(arrowstyle="->", color=_DIM, lw=1.0))
    # Rotation axes seen from above: yaw end-on; and the leading edge.
    top.plot([a_roll[0] - 120, a_roll[0] + 165], [a_roll[1]] * 2, color=_AXIS, lw=1.2,
             ls=":")
    top.plot([a_pitch[0]] * 2, [a_pitch[1] - 95, a_pitch[1] + 95], color=_AXIS, lw=1.2,
             ls="--")
    top.plot(a_yaw[0], a_yaw[1], marker="o", mfc="none", mec=_AXIS, mew=1.6, ms=9)
    corner = tcp + geo.le_corner
    top.annotate("leading edge\n(axes: roll ···  pitch - -  yaw o)", xy=(corner[0], corner[1]),
                 xytext=(corner[0] - 420, corner[1] - 150), fontsize=8, color=_INK,
                 arrowprops=dict(arrowstyle="->", color=_DIM, lw=1.0))
    top.annotate("", xy=(z.x_min + 330, lo + 70), xytext=(z.x_min + 60, lo + 70),
                 arrowprops=dict(arrowstyle="-|>", color="#3f78a8", lw=2.0))
    top.text(z.x_min + 60, lo + 95, "flow, +x", color="#3f78a8", fontsize=9)
    top.text(z.x_max + 140, lo, "near wall", color=_INK, fontsize=8, va="center",
             ha="right", bbox=dict(fc="white", ec="none", pad=1.0))
    top.text(z.x_max + 140, hi, "far wall", color=_INK, fontsize=8, va="center",
             ha="right", bbox=dict(fc="white", ec="none", pad=1.0))
    top.set_xlim(z.x_min - 160, z.x_max + 160)
    top.set_ylim(min(lo, 0) - 190, hi + 150)
    top.set_aspect("equal")
    top.set_xlabel("x (mm), downstream", color=_MUTED)
    top.set_ylabel("y (mm), to the left facing downstream", color=_MUTED)
    top.set_title("Plan view, from above", color=_INK, fontsize=11, loc="left")
    top.grid(True, color="#e6e6e6", lw=0.5)
    top.set_axisbelow(True)

    # ---------------------------------------------------------- notes
    tip = geo.tip_immersion_at_neutral_mm()
    park = (f"7. Neutral pose: propulsor tip {-tip:.0f} mm above the water"
            if tip <= 0 else
            f"7. Neutral pose: the ceiling limits the lift, so the propulsor tip stays "
            f"{tip:.0f} mm UNDER water")
    if body_n is not None:
        reach = max(body_n[k][0][:, 2].max() for k in _PARTS[1:]) + rig.arm.link_radius_mm
        park += (f"; padded arm reaches z = {reach:.0f} mm\n    (keep-in limit under "
                 f"the ceiling: {z.z_ceiling - z.ceiling_margin_mm:.0f} mm).")
    notes = [
        "Assumptions to check",
        f"1. Arm on the right-hand side facing downstream, so the test section is at +y.",
        f"2. {_mm(abs(near))} mm is from the arm-base centre to the INNER face of the near wall.",
        f"3. The ceiling is a flat surface {_mm(z.z_ceiling)} mm above the base plane, over the whole arm.",
        f"4. At rest the chord is along the flow, leading edge upstream; the arm's flange"
        f" axis is\n    {_mm(att.flange_axis_from_le_mm)} mm behind the leading edge.",
        f"5. Streamwise limits (x min, x max) are placeholders: not given yet.",
        f"6. Arm links are padded to {rig.arm.link_radius_mm:g} mm radius, the sting to "
        f"{rig.arm.sting_radius_mm:g} mm; margin {m:g} mm ({z.ceiling_margin_mm:g} mm below "
        f"the ceiling).",
        park,
    ]
    fig.text(0.60, 0.33, "\n".join(notes), color=_INK, fontsize=8.6, va="top",
             linespacing=1.55)
    fig.text(0.045, 0.045,
             "Lab frame: origin at the centre of the arm base, x downstream, y to the left "
             "facing downstream, z up.  Drawn to scale from config/safe_zone.json, "
             "attachment.json and rig.json.\nRoll, pitch, yaw are rotations about x, y, z; "
             "surge, sway, plunge are translations along x, y, z.",
             color=_MUTED, fontsize=8.6, va="bottom")
    return fig


def sketch_png(rig, zone, att, dpi: int = 110) -> bytes:
    """The sketch as PNG bytes (for showing in the GUI)."""
    buffer = io.BytesIO()
    draw_facility(rig, zone, att).savefig(buffer, format="png", dpi=dpi)
    return buffer.getvalue()


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    out = Path(argv[0]) if argv else cfg.REPO_ROOT / "docs" / "facility_sketch.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(sketch_png(cfg.load(cfg.RigConfig), cfg.load(cfg.SafeZone),
                               cfg.load(cfg.Attachment), dpi=130))
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
