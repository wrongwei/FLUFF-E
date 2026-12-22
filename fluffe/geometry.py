"""
geometry.py -- where things are: resting poses and the collision model.

Combines the three config objects (rig, safe zone, attachment) into the
quantities the rest of the code needs:

  * the TCP offset (TCP = rotation pivot, on the flange axis at the load-cell
    tool face unless a pivot offset is configured)
  * the named resting poses, all on the vertical line through the station:
        neutral   everything out of the water
        water     mid-span at the requested immersion depth
        dry       raised just far enough to lift the load cell out
        air       raised so the whole motion clears the water (inertial runs)
  * a sphere-chain collision model of the arm, sting and attachment

All poses are TCP poses [x, y, z, roll, pitch, yaw] in the arm base frame.
"""

from __future__ import annotations

import numpy as np

from . import kinematics as kin
from .config import RigConfig, SafeZone, Attachment

_SPACING_MM = 25.0      # spacing of collision spheres along each link


def _densify(polyline: np.ndarray, spacing: float = _SPACING_MM) -> np.ndarray:
    """Insert points along a polyline so neighbours are <= spacing apart."""
    pts = [polyline[0]]
    for a, b in zip(polyline[:-1], polyline[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / spacing)))
        for k in range(1, n + 1):
            pts.append(a + (b - a) * k / n)
    return np.array(pts)


class RigGeometry:
    def __init__(self, rig: RigConfig, zone: SafeZone, att: Attachment):
        self.rig, self.zone, self.att = rig, zone, att
        arm = rig.arm
        self.pivot = arm.pivot_below_loadcell_mm
        self.tcp_offset = [0.0, 0.0, att.loadcell_to_flange_mm + self.pivot,
                           0.0, 0.0, arm.tool_yaw_deg]
        self.tool = kin.tool_matrix(self.tcp_offset)
        self.rpy = list(arm.equilibrium_rpy_deg)

        # Attachment box corners in the TCP frame. Tool z points away from
        # the flange (down, at rest); the box starts at the load-cell face.
        L, W, H = att.length_mm, att.width_mm, att.height_mm
        a = np.radians(arm.chord_angle_in_tool_deg)
        chord = np.array([np.cos(a), np.sin(a), 0.0])
        thick = np.array([-np.sin(a), np.cos(a), 0.0])
        self.box_corners = np.array([
            sx * L / 2 * chord + sy * W / 2 * thick + np.array([0, 0, z])
            for sx in (-1, 1) for sy in (-1, 1)
            for z in (-self.pivot, H - self.pivot)])
        # Points along the box's vertical edges, for self-collision checks.
        self.box_points = np.vstack([
            _densify(np.array([self.box_corners[i], self.box_corners[i + 1]]))
            for i in range(0, 8, 2)])

    # ------------------------------------------------------------------
    # Resting poses
    # ------------------------------------------------------------------
    def _pose_at(self, z: float) -> np.ndarray:
        return np.array([self.zone.station_x, self.zone.station_y, z, *self.rpy])

    def neutral_pose(self) -> np.ndarray:
        """Attachment hanging fully out of the water, centred in the test section."""
        z = (self.zone.water_surface_z + self.rig.arm.air_clearance_mm
             + self.att.height_mm - self.pivot)
        return self._pose_at(z)

    def water_pose(self, depth_mm: float) -> np.ndarray:
        """Mid-span of the attachment `depth_mm` below the free surface."""
        midspan_below_tcp = self.att.height_mm / 2.0 - self.pivot
        return self._pose_at(self.zone.water_surface_z - depth_mm + midspan_below_tcp)

    def dry_pose(self) -> np.ndarray:
        """Load-cell tool face one air clearance above the free surface."""
        return self._pose_at(self.zone.water_surface_z
                             + self.rig.arm.air_clearance_mm - self.pivot)

    def air_pose(self, lowest_point_mm: float) -> np.ndarray:
        """
        Equilibrium pose for a run in air. `lowest_point_mm` is the lowest z
        any attachment corner reaches during the motion, relative to the
        equilibrium TCP (negative = below it).
        """
        return self._pose_at(self.zone.water_surface_z
                             + self.rig.arm.air_clearance_mm - lowest_point_mm)

    def lowest_point(self, R_tcp: np.ndarray, dz: np.ndarray) -> float:
        """
        Lowest attachment-corner height over a motion, relative to the
        equilibrium TCP. R_tcp: (n, 3, 3) TCP rotations, dz: (n,) TCP
        vertical displacement from equilibrium.
        """
        z = np.einsum("nj,cj->nc", R_tcp[:, 2, :], self.box_corners) + dz[:, None]
        return float(z.min())

    # ------------------------------------------------------------------
    # Collision model
    # ------------------------------------------------------------------
    def body(self, q) -> dict:
        """
        Sphere chains for every part at joint angles q (rad):
        {name: (points (n, 3), radius)}. Names: base, upper_arm, forearm,
        wrist, sting, attachment (the attachment's points are its box
        corners and edges, radius 0).
        """
        frames = kin.joint_frames(q)
        base, upper, fore, wrist = kin.link_points(frames)
        T_flange = frames[-1]
        T_tcp = T_flange @ self.tool
        r = self.rig.arm.link_radius_mm
        sting_end = T_flange[:3, 3] + T_flange[:3, 2] * self.att.loadcell_to_flange_mm
        to_base = lambda pts: pts @ T_tcp[:3, :3].T + T_tcp[:3, 3]
        return {
            "base": (_densify(base), r),
            "upper_arm": (_densify(upper), r),
            "forearm": (_densify(fore), r),
            "wrist": (_densify(wrist), r),
            "sting": (_densify(np.array([T_flange[:3, 3], sting_end])),
                      self.rig.arm.sting_radius_mm),
            "attachment": (to_base(self.box_points), 0.0),
            "_flange": (T_flange[:3, 3][None, :], 0.0),
        }
