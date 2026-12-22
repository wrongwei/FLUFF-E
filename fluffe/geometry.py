"""
geometry.py -- where things are: resting poses and the collision model.

Combines the three config objects (rig, safe zone, attachment) into the
quantities the rest of the code needs:

  * the lab <-> arm-base rotation (lab: x downstream, y left, z up)
  * the TCP offset (the TCP is on the flange axis at the load cell)
  * where the roll, pitch and yaw axes pass, from the settings that give
    them relative to the top of the propulsor's leading edge
  * the named poses on the vertical line through the station (midway
    between the walls, abeam of the arm base), all upright:
        zero      top of the propulsor at the water surface: the origin of
                  the six degrees of freedom
        neutral   propulsor hanging just clear of the water -- or, where a
                  low ceiling stops the arm from lifting that far, as high
                  as the arm can go (`neutral_shortfall_mm` says by how much
                  the propulsor then stays immersed)
        dry       raised just far enough to lift the load cell out
    The neutral pose can instead be a position the user has set from the arm
    (rig.json -> arm.neutral_joints_deg); it is upright but may be anywhere.
  * a sphere-chain collision model of the arm and sting, and a box for the
    propulsor

Along the flange axis, going down from the arm's end flange:

    flange --(loadcell_to_flange)--> load cell = TCP
    flange --(top_to_flange)-------> top of the propulsor --(span)--> its tip

All poses are TCP poses [x, y, z, roll, pitch, yaw] in the ARM BASE frame
(what the controller takes); `to_lab()` converts points for the safe-zone
checks. Heights (z) are the same in both frames.
"""

from __future__ import annotations

import numpy as np

from . import kinematics as kin
from .config import RigConfig, SafeZone, Attachment

_SPACING_MM = 25.0      # spacing of collision spheres along each link
_PARK_STEP_MM = 5.0     # resolution of the search for the highest park height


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
        self.L = kin.lab_to_base(rig.frame.downstream_in_base)   # p_base = L @ p_lab
        self.tcp_offset = [0.0, 0.0, att.loadcell_to_flange_mm,
                           0.0, 0.0, arm.tool_yaw_deg]
        self.tool = kin.tool_matrix(self.tcp_offset)
        self.rpy = list(arm.equilibrium_rpy_deg)

        # Propulsor box in the TCP frame. Tool z points away from the flange
        # (down, at rest). `top` is the TCP -> propulsor-top distance.
        self.top = att.top_to_flange_mm - att.loadcell_to_flange_mm
        half_thick = att.thickness_mm / 2.0
        # At rest the chord lies along the flow, leading edge upstream (that
        # is what the calibrated rest yaw means): lab -x and +y, seen from
        # the tool frame.
        R_rest = kin.rpy_to_matrix(self.rpy)
        to_le = R_rest.T @ (self.L @ np.array([-1.0, 0.0, 0.0]))   # toward the leading edge
        thick = R_rest.T @ (self.L @ np.array([0.0, 1.0, 0.0]))
        le, te = att.flange_axis_from_le_mm, att.flange_axis_from_le_mm - att.chord_mm
        self.box_corners = np.array([
            along * to_le + sy * half_thick * thick + np.array([0, 0, z])
            for along in (te, le) for sy in (-1, 1)
            for z in (self.top, self.top + att.span_mm)])
        # Top corner of the propulsor on its leading edge, in lab axes
        # relative to the TCP at rest (the TCP is `top` above the propulsor).
        self.le_corner = np.array([-le, 0.0, -self.top])
        # Points along the box's four spanwise edges.
        self.box_points = np.vstack([
            _densify(np.array([self.box_corners[i], self.box_corners[i + 1]]))
            for i in range(0, 8, 2)])
        self._neutral = None            # found on first use (needs the arm model)

    def problems(self) -> list:
        """Settings that make no physical sense (checked before anything else)."""
        z, a, out = self.zone, self.att, []
        if a.span_mm <= 0 or a.chord_mm <= 0 or a.thickness_mm < 0:
            out.append("the propulsor span and chord must be greater than zero")
        if not np.all(np.isfinite([getattr(a, f) for f in (
                "roll_axis_y_mm", "roll_axis_z_mm", "pitch_axis_x_mm",
                "pitch_axis_z_mm", "yaw_axis_x_mm", "yaw_axis_y_mm",
                "flange_axis_from_le_mm")])):
            out.append("the rotation-axis positions must be numbers")
        if a.top_to_flange_mm < a.loadcell_to_flange_mm:
            out.append("the top of the propulsor cannot be closer to the arm "
                       "than the load cell")
        if not (z.x_min < z.x_max and z.y_min < z.y_max
                and z.z_floor < z.water_surface_z < z.z_ceiling
                and z.z_floor < z.z_wall_top <= z.z_ceiling):
            out.append("the safe-zone limits are not in order (min < max, "
                       "floor < water surface and wall top < ceiling)")
        elif not (z.x_min < z.station_x < z.x_max and z.y_min < z.station_y < z.y_max):
            out.append("the measurement station is outside the test section")
        return out

    # ------------------------------------------------------------------
    # Frames
    # ------------------------------------------------------------------
    def to_lab(self, points_base: np.ndarray) -> np.ndarray:
        """Points (n, 3) in the arm base frame -> lab frame."""
        return np.asarray(points_base) @ self.L

    def to_base(self, points_lab) -> np.ndarray:
        """Point (3,) or points (n, 3) in the lab frame -> arm base frame."""
        return np.asarray(points_lab, dtype=float) @ self.L.T

    # ------------------------------------------------------------------
    # Resting poses
    # ------------------------------------------------------------------
    def rotation_axes(self) -> tuple:
        """
        A point on each of the roll, pitch and yaw axes, in lab axes relative
        to the TCP at rest (what motion.DofFrame takes). The settings give
        them from the top leading-edge corner: x along the chord toward the
        trailing edge (downstream), y across the thickness (left facing
        downstream), z up -- the lab directions, the propulsor being at rest.
        """
        a = self.att
        at = lambda x, y, z: self.le_corner + np.array([x, y, z])
        return (at(0.0, a.roll_axis_y_mm, a.roll_axis_z_mm),
                at(a.pitch_axis_x_mm, 0.0, a.pitch_axis_z_mm),
                at(a.yaw_axis_x_mm, a.yaw_axis_y_mm, 0.0))

    def _pose_at(self, z: float) -> np.ndarray:
        xyz = self.to_base([self.zone.station_x, self.zone.station_y, z])
        return np.array([*xyz, *self.rpy])

    def _clear_z(self) -> float:
        """TCP height at which the propulsor tip is one air clearance above the water."""
        return (self.zone.water_surface_z + self.rig.arm.air_clearance_mm
                + self.top + self.att.span_mm)

    def _ceiling_ok(self, q) -> bool:
        frames = kin.joint_frames(q)
        top = max(pts[:, 2].max() for pts in kin.link_points(frames)[1:])
        return (top + self.rig.arm.link_radius_mm
                <= self.zone.z_ceiling - self.zone.ceiling_margin_mm)

    def _find_neutral_z(self) -> float:
        """
        Highest TCP height on the station line, up to the fully-clear height,
        at which the arm (elbow up, tool down) still fits under the ceiling.
        Walks up from the dry height so the arm posture stays continuous.
        """
        target = self._clear_z()
        z = min(target, self.zone.water_surface_z + self.rig.arm.air_clearance_mm)
        best, q = z, np.radians(self.rig.arm.seed_joints_deg)
        while True:
            try:
                q = kin.inverse(kin.pose_to_matrix(self._pose_at(z)), q, self.tool)
            except kin.IKError:
                break
            if not self._ceiling_ok(q):
                break
            best = z
            if z >= target:
                break
            z = min(target, z + _PARK_STEP_MM)
        return best

    @property
    def neutral_is_taught(self) -> bool:
        """True if the user set the neutral position from the arm."""
        return self.rig.arm.neutral_joints_deg is not None

    def neutral_pose(self) -> np.ndarray:
        """
        Parked. Default: propulsor hanging fully out of the water, centred in
        the test section; if the ceiling does not allow that, as high as the
        arm goes. Or the position the user set from the arm (always upright).
        """
        if self._neutral is None:
            if self.neutral_is_taught:
                q = np.radians(self.rig.arm.neutral_joints_deg)
                self._neutral = np.array([*kin.forward(q, self.tool)[:3, 3], *self.rpy])
            else:
                self._neutral = self._pose_at(self._find_neutral_z())
        return self._neutral.copy()

    @property
    def neutral_shortfall_mm(self) -> float:
        """How far short of the fully-clear height the neutral pose is (0 = none)."""
        return max(0.0, self._clear_z() - self.neutral_pose()[2])

    def tip_immersion_at_neutral_mm(self) -> float:
        """Depth of the propulsor tip below the water at the neutral pose (<= 0: clear)."""
        tip_z = self.neutral_pose()[2] - self.top - self.att.span_mm
        return self.zone.water_surface_z - tip_z

    def zero_pose(self, lift_mm: float = 0.0) -> np.ndarray:
        """
        The zero position: propulsor at the station with its top at the
        water surface, unrotated. `lift_mm` raises it (runs in air).
        """
        return self._pose_at(self.zone.water_surface_z + self.top + lift_mm)

    def rest_pose(self, means, lift_mm: float = 0.0) -> np.ndarray:
        """Upright pose displaced from zero by the mean translations of `means` (6,)."""
        pose = self.zero_pose(lift_mm)
        pose[:3] += self.to_base(np.asarray(means, dtype=float)[3:6])
        return pose

    def on_station_line(self, pose, tol_mm: float = 1.0, tol_deg: float = 0.5) -> bool:
        """True if `pose` is upright and on the vertical line through the station."""
        pose = np.asarray(pose, dtype=float)
        ref = self._pose_at(pose[2])
        d_ang = np.abs(kin.nearest_angles(pose[3:], ref[3:]) - ref[3:]).max()
        return bool(np.linalg.norm(pose[:2] - ref[:2]) <= tol_mm and d_ang <= tol_deg)

    def dry_pose(self) -> np.ndarray:
        """
        Load cell one air clearance above the free surface, on the station
        line (never above the default neutral pose, which is on that line).
        """
        z = self.zone.water_surface_z + self.rig.arm.air_clearance_mm
        if not self.neutral_is_taught:
            z = min(z, self.neutral_pose()[2])
        return self._pose_at(z)

    def air_lift(self, lowest_point_mm: float) -> float:
        """
        How far a motion must be raised to run clear of the water.
        `lowest_point_mm` is the lowest height any propulsor corner reaches
        during the motion, relative to the TCP of the zero pose.
        """
        lowest_z = self.zero_pose()[2] + lowest_point_mm
        return max(0.0, self.zone.water_surface_z + self.rig.arm.air_clearance_mm
                   - lowest_z)

    def lowest_point(self, R_tcp: np.ndarray, dz: np.ndarray) -> float:
        """
        Lowest propulsor-corner height over a motion, relative to a reference
        TCP height. R_tcp: (n, 3, 3) TCP rotations, dz: (n,) TCP height above
        that reference.
        """
        z = np.einsum("nj,cj->nc", R_tcp[:, 2, :], self.box_corners) + dz[:, None]
        return float(z.min())

    # ------------------------------------------------------------------
    # Collision model
    # ------------------------------------------------------------------
    def body(self, q) -> dict:
        """
        Sphere chains for every part at joint angles q (rad), in the arm
        base frame: {name: (points (n, 3), radius)}. Names: base, upper_arm,
        forearm, wrist, sting (flange to propulsor top, load cell included),
        propulsor (its box corners and edges, radius 0). "_arm_bottom" is the
        lowest point of the arm itself (see arm_bottom()).
        """
        frames = kin.joint_frames(q)
        base, upper, fore, wrist = kin.link_points(frames)
        T_flange = frames[-1]
        T_tcp = T_flange @ self.tool
        r = self.rig.arm.link_radius_mm
        # Lowest point of the arm proper: the padded links, and the rim of
        # the flat end flange (which dips below its centre when tilted).
        axis_z = T_flange[2, 2]
        rim = T_flange[2, 3] - self.rig.arm.flange_radius_mm * np.sqrt(
            max(0.0, 1.0 - axis_z * axis_z))
        padded = np.vstack([_densify(upper), _densify(fore), wrist[:-1]])
        bottom = min(rim, padded[:, 2].min() - r)
        sting_end = T_flange[:3, 3] + T_flange[:3, 2] * self.att.top_to_flange_mm
        to_base = lambda pts: pts @ T_tcp[:3, :3].T + T_tcp[:3, 3]
        return {
            "base": (_densify(base), r),
            "upper_arm": (_densify(upper), r),
            "forearm": (_densify(fore), r),
            "wrist": (_densify(wrist), r),
            "sting": (_densify(np.array([T_flange[:3, 3], sting_end])),
                      self.rig.arm.sting_radius_mm),
            "propulsor": (to_base(self.box_points), 0.0),
            "_flange": (T_flange[:3, 3][None, :], 0.0),
            "_arm_bottom": (np.array([[T_flange[0, 3], T_flange[1, 3], bottom]]), 0.0),
        }
