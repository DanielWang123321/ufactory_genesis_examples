"""Box geometry, G2 fingertip height, symmetric yaw alignment, IK, and MuJoCo preflight."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
import yaml
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation
from ufactory.config import discover_asset_store
from ufactory.grippers.g2 import (
    G2_LINKAGE_GEOMETRY,
    GRIPPER_G2_SIM_OPEN_DRIVE,
)
from ufactory.grippers.g2 import (
    G2_STATUS_CAUGHT as G2_STATUS_CAUGHT,
)
from ufactory.grippers.g2 import (
    G2_STATUS_MOVING as G2_STATUS_MOVING,
)
from ufactory.grippers.g2 import (
    G2_STATUS_STOPPED as G2_STATUS_STOPPED,
)
from ufactory.kinematics.calibration import build_calibrated_urdf, load_kinematics_calibration
from ufactory.kinematics.tcp_offset import pose_flange_to_tcp
from ufactory.robots.assembly import compose_robot_urdf
from ufactory.safety.adapters.mujoco import EnvironmentObstacle, MujocoCollisionBackend

FloatArray = NDArray[np.float64]

_ASSET_STORE = discover_asset_store()
DEFAULT_IP: str | None = None
DEFAULT_EXPECTED_SN: str | None = None
DEFAULT_CAMERA_SN: str | None = None
DEFAULT_KINEMATICS_YAML: Path | None = None
DEFAULT_PACKAGING_YAML = _ASSET_STORE.require("assets/configs/runtime/tasks/packaging_showcase.yaml")
DEFAULT_G2_PAD_STL = _ASSET_STORE.require(
    "assets/urdf/end_effectors/gripper_g2/meshes/collision/g2_left_finger_col_00.stl"
)

JOINT_NAMES_6: tuple[str, ...] = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")

# Authoritative combined tool load (URDF: G2 751.4 g + camera_stand 48.0 g + D435 75.0 g)
COMBINED_TOOL_LOAD_KG = 0.874
COMBINED_TOOL_COM_MM: tuple[float, float, float] = (7.0, -1.2, 62.2)
RECOMMENDED_COLLISION_SENSITIVITY = 2

# Default high-overview scan pose covering spawn zone and box front rim
SCAN_FLANGE_POS_M: tuple[float, float, float] = (0.320, 0.000, 0.420)
DEFAULT_TRANSIT_Z_M = 0.415
DEFAULT_PREGRASP_ABOVE_CUBE_M = 0.040
DEFAULT_BLEND_RADIUS_M = 0.035
DEFAULT_BLEND_RADIUS_MIN_M = 0.035
DEFAULT_BLEND_RADIUS_MAX_M = 0.100
DEFAULT_RELEASE_MIN_Z_M = 0.385
DEFAULT_DESK_Z_M = -0.00625
CAMERA_STAND_THICKNESS_M = 0.003

# Conservative cable-safe joint limits
MAX_ABS_J6_DEG = 45.0
MAX_ABS_J6_SEARCH_DEG = 55.0
MAX_ABS_J4_DEG = 65.0
MIN_COLLISION_CLEARANCE_M = 0.010
IK_MAX_POS_ERR_M = 0.0005
IK_MAX_ROT_ERR_DEG = 0.15
INTERP_SAMPLES_PER_SEG = 25

# Safe cube spawn keep-in zone (G2 right_outer_knuckle protrudes ~65 mm toward inflated wall at Y = 0.175 m)
SPAWN_X_RANGE_M: tuple[float, float] = (0.22, 0.52)
SPAWN_Y_RANGE_M: tuple[float, float] = (-0.24, 0.095)
DEFAULT_BOX_XY_MARGIN_M = 0.025

# Speed & G2 status constants (xArm SDK G2 speed unit is mm/s in [15, 225]; acc = 10 * vel)
DEFAULT_MOVEL_SPEED_MM_S = 250.0
DEFAULT_MOVEL_ACC_MM_S2 = 2500.0
DEFAULT_EMPTY_SPEED_MM_S = 400.0
DEFAULT_EMPTY_ACC_MM_S2 = 4000.0
DEFAULT_MOVEJ_SPEED_RAD_S = 0.7
G2_FULL_SPEED_MM_S = 225
G2_DEFAULT_SPEED_MM_S = 112
# Re-exported from ufactory.grippers.g2 (G2_STATUS_STOPPED, G2_STATUS_MOVING, G2_STATUS_CAUGHT).


@dataclass(frozen=True)
class BoxTaskSpec:
    """Packaging box and cube specification loaded from ``packaging_showcase.yaml``."""

    cube_size_m: float
    cube_mass_kg: float
    box_outer_size_m: tuple[float, float, float]
    box_center_xy_m: tuple[float, float]
    box_wall_thickness_m: float
    box_floor_top_z_m: float
    release_bottom_clearance_m: float
    grasp_gap_m: float
    pregrasp_clearance_m: float

    @classmethod
    def from_packaging_yaml(cls, path: str | Path = DEFAULT_PACKAGING_YAML) -> BoxTaskSpec:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        p = raw["task"]["parameters"]
        obj_size = tuple(float(v) for v in p["object_size_m"])
        if len(obj_size) != 3:
            raise ValueError("object_size_m must have length 3")
        box_outer = tuple(float(v) for v in p["box_outer_size_m"])
        box_xy = tuple(float(v) for v in p["box_center_xy_m"])
        return cls(
            cube_size_m=float(obj_size[0]),
            cube_mass_kg=float(p["object_mass_kg"]),
            box_outer_size_m=(box_outer[0], box_outer[1], box_outer[2]),
            box_center_xy_m=(box_xy[0], box_xy[1]),
            box_wall_thickness_m=float(p["box_wall_thickness_m"]),
            box_floor_top_z_m=float(p["box_floor_top_z_m"]),
            release_bottom_clearance_m=float(p["release_object_bottom_clearance_m"]),
            grasp_gap_m=float(p["grasp_gap_m"]),
            pregrasp_clearance_m=float(p["pregrasp_clearance_m"]),
        )

    def rim_z_m(self, z_desk_m: float) -> float:
        return float(z_desk_m) + self.box_floor_top_z_m + self.box_outer_size_m[2]

    def build_obstacles(
        self,
        z_desk_m: float,
        *,
        include_box: bool = True,
        box_xy_margin_m: float = DEFAULT_BOX_XY_MARGIN_M,
        desk_size_xy_m: tuple[float, float] = (1.4, 1.4),
        desk_thickness_m: float = 0.040,
        desk_center_xy_m: tuple[float, float] = (0.35, 0.0),
    ) -> list[EnvironmentObstacle]:
        """Build base-frame desk and 5-panel cardboard box obstacles."""
        obstacles = [
            EnvironmentObstacle(
                name="desk",
                size_m=(desk_size_xy_m[0], desk_size_xy_m[1], desk_thickness_m),
                center_m=(desk_center_xy_m[0], desk_center_xy_m[1], float(z_desk_m) - desk_thickness_m / 2.0),
            )
        ]
        if not include_box:
            return obstacles
        margin = max(0.0, float(box_xy_margin_m))
        ox = self.box_outer_size_m[0] + 2.0 * margin
        oy = self.box_outer_size_m[1] + 2.0 * margin
        oz = self.box_outer_size_m[2]
        t = self.box_wall_thickness_m
        cx, cy = self.box_center_xy_m
        inner_z0 = float(z_desk_m) + self.box_floor_top_z_m
        floor_h = self.box_floor_top_z_m
        obstacles.extend(
            [
                EnvironmentObstacle(
                    name="box_floor",
                    size_m=(ox, oy, floor_h),
                    center_m=(cx, cy, float(z_desk_m) + floor_h / 2.0),
                ),
                EnvironmentObstacle(
                    name="box_wall_ny",
                    size_m=(ox, t, oz),
                    center_m=(cx, cy - oy / 2.0 + t / 2.0, inner_z0 + oz / 2.0),
                ),
                EnvironmentObstacle(
                    name="box_wall_py",
                    size_m=(ox, t, oz),
                    center_m=(cx, cy + oy / 2.0 - t / 2.0, inner_z0 + oz / 2.0),
                ),
                EnvironmentObstacle(
                    name="box_wall_nx",
                    size_m=(t, oy - 2.0 * t, oz),
                    center_m=(cx - ox / 2.0 + t / 2.0, cy, inner_z0 + oz / 2.0),
                ),
                EnvironmentObstacle(
                    name="box_wall_px",
                    size_m=(t, oy - 2.0 * t, oz),
                    center_m=(cx + ox / 2.0 - t / 2.0, cy, inner_z0 + oz / 2.0),
                ),
            ]
        )
        return obstacles


def _pad_stl_max_z_m(stl_path: Path = DEFAULT_G2_PAD_STL) -> float:
    mesh = trimesh.load_mesh(stl_path)
    return float(np.asarray(mesh.vertices, dtype=np.float64)[:, 2].max())


def _urdf_drive_joint_z_from_link6(urdf_path: Path) -> float:
    root = ET.parse(urdf_path).getroot()
    joints_by_child = {}
    for j in root.findall("joint"):
        c = j.find("child")
        if c is not None:
            joints_by_child[c.attrib["link"]] = j
    z = 0.0
    cur = "left_outer_knuckle"
    while cur != "link6":
        j = joints_by_child[cur]
        orig = j.find("origin")
        if orig is not None:
            xyz = orig.attrib.get("xyz", "0 0 0").split()
            z += float(xyz[2])
        p = j.find("parent")
        if p is None:
            raise ValueError(f"Broken chain at {cur!r} in {urdf_path}")
        cur = p.attrib["link"]
    return z


def g2_pad_heights_below_link6_m(
    gap_m: float,
    *,
    drive_z_from_link6_m: float = 0.0606 + CAMERA_STAND_THICKNESS_M,
    pad_stl_path: Path = DEFAULT_G2_PAD_STL,
) -> tuple[float, float]:
    """Return ``(pad_center_below_link6_m, pad_tip_below_link6_m)`` for a parallel G2 gap."""
    q = G2_LINKAGE_GEOMETRY.drive_for_gap_m(gap_m)
    fj_z = G2_LINKAGE_GEOMETRY.finger_joint_z_m * math.cos(q) + G2_LINKAGE_GEOMETRY.finger_joint_y_m * math.sin(q)
    pad_ctr = drive_z_from_link6_m + fj_z + G2_LINKAGE_GEOMETRY.pad_center_z_m
    pad_tip = drive_z_from_link6_m + fj_z + _pad_stl_max_z_m(pad_stl_path)
    return pad_ctr, pad_tip


def wrap_deg_mod90(angle_deg: float) -> float:
    """Wrap an angle in degrees into ``[-45, +45)`` exploiting square 90-degree symmetry."""
    return (float(angle_deg) + 45.0) % 90.0 - 45.0


def choose_symmetric_yaw_deg(cube_yaw_deg: float, xy_m: tuple[float, float]) -> float:
    """Pick the cube-face-aligned world yaw (deg) closest to ``J1`` so ``|J6| <= 45 deg``.

    With gripper-down flange orientation ``RPY = (pi, 0, yaw_world)``, xArm6 satisfies
    ``yaw_world ~= J1 - J6`` (up to small calibrated joint offsets). Choosing the
    90-degree equivalent of ``cube_yaw_deg`` closest to ``atan2(y, x)`` guarantees
    minimal wrist twist and USB-C cable slack.
    """
    j1_deg = math.degrees(math.atan2(float(xy_m[1]), float(xy_m[0])))
    delta = wrap_deg_mod90(float(cube_yaw_deg) - j1_deg)
    return j1_deg + delta


def compose_calibrated_urdf(
    expected_sn: str | None = DEFAULT_EXPECTED_SN,
    *,
    kinematics_yaml: Path | None = DEFAULT_KINEMATICS_YAML,
) -> Path:
    base_urdf = compose_robot_urdf("xarm6", "gripper_g2", accessory="d435", mounting_plate=True)
    if kinematics_yaml is not None and kinematics_yaml.is_file() and expected_sn:
        kin_cal = load_kinematics_calibration(
            str(kinematics_yaml),
            robot_key="xarm6_1305",
            serial_number=expected_sn,
        )
        return Path(build_calibrated_urdf(base_urdf, kin_cal, suffix=expected_sn[-6:], joint_count=6))
    return Path(base_urdf)


def build_collision_backend(
    urdf_path: Path,
    *,
    z_desk_m: float = DEFAULT_DESK_Z_M,
    box_spec: BoxTaskSpec | None = None,
    include_box: bool = True,
    box_xy_margin_m: float = DEFAULT_BOX_XY_MARGIN_M,
    gripper_drive_rad: float = GRIPPER_G2_SIM_OPEN_DRIVE,
) -> MujocoCollisionBackend:
    """Build MuJoCo collision backend with desk + optional 5-panel box and flange-subtree filter."""
    spec = box_spec or BoxTaskSpec.from_packaging_yaml()
    obstacles = spec.build_obstacles(z_desk_m, include_box=include_box, box_xy_margin_m=box_xy_margin_m)
    backend = MujocoCollisionBackend(
        urdf_path,
        joint_names=JOINT_NAMES_6,
        ee_link="link6",
        obstacles=obstacles,
        passive_joint_positions={"drive_joint": float(gripper_drive_rad)},
        tool_root_link="link6",
    )
    fixed_desk_links = {"link_base", "xarm_mounting_plate"}
    backend.filter_pairs(lambda p: not (p.environment and p.link_b == "desk" and p.link_a in fixed_desk_links))
    return backend


def flange_pose_matrix(backend: MujocoCollisionBackend, q: FloatArray) -> FloatArray:
    pos, rot = backend.body_pose_in_base("link6", q)
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = rot
    t[:3, 3] = pos
    return t


def flange_target_matrix(pos_m: tuple[float, float, float] | FloatArray, yaw_deg: float) -> FloatArray:
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = Rotation.from_euler("xyz", [math.pi, 0.0, math.radians(float(yaw_deg))]).as_matrix()
    t[:3, 3] = np.asarray(pos_m, dtype=np.float64)
    return t


def flange_pose_mm_rpy(pos_m: tuple[float, float, float] | FloatArray, yaw_deg: float) -> list[float]:
    """Return gripper-down flange pose ``[x_mm, y_mm, z_mm, roll_rad, pitch_rad, yaw_rad]``."""
    p = np.asarray(pos_m, dtype=np.float64)
    return [
        float(p[0]) * 1000.0,
        float(p[1]) * 1000.0,
        float(p[2]) * 1000.0,
        math.pi,
        0.0,
        math.radians(float(yaw_deg)),
    ]


def flange_to_controller_tcp_mm_rad(
    pos_m: tuple[float, float, float] | FloatArray,
    yaw_deg: float,
    tcp_offset_mm_rad: FloatArray | tuple[float, ...] | list[float],
) -> FloatArray:
    """Convert a flange pose ``(pos_m, yaw_deg)`` to controller TCP frame ``[mm, rad]``."""
    return np.asarray(pose_flange_to_tcp(flange_pose_mm_rpy(pos_m, yaw_deg), tcp_offset_mm_rad), dtype=np.float64)


def _pose_error_vec(t_cur: FloatArray, t_tgt: FloatArray) -> FloatArray:
    pos_err = t_tgt[:3, 3] - t_cur[:3, 3]
    r_err = t_tgt[:3, :3] @ t_cur[:3, :3].T
    rot_err = Rotation.from_matrix(r_err).as_rotvec()
    return np.concatenate([pos_err, rot_err])


def solve_ik_dls(
    backend: MujocoCollisionBackend,
    t_target: FloatArray,
    q_init: FloatArray,
    *,
    max_abs_j4_deg: float = MAX_ABS_J4_DEG,
    max_abs_j6_deg: float = MAX_ABS_J6_SEARCH_DEG,
    max_iters: int = 120,
    eps: float = 1e-5,
) -> tuple[FloatArray, float, float]:
    """Damped least-squares IK matching the calibrated MuJoCo URDF chain."""
    q = np.asarray(q_init, dtype=np.float64).copy()
    lows = np.array([backend.model.jnt_range[backend.model.joint(n).id][0] for n in JOINT_NAMES_6], dtype=np.float64)
    highs = np.array([backend.model.jnt_range[backend.model.joint(n).id][1] for n in JOINT_NAMES_6], dtype=np.float64)
    lows[3] = max(lows[3], -math.radians(max_abs_j4_deg))
    highs[3] = min(highs[3], math.radians(max_abs_j4_deg))
    lows[5] = max(lows[5], -math.radians(max_abs_j6_deg))
    highs[5] = min(highs[5], math.radians(max_abs_j6_deg))

    lam2 = 1e-4
    for _ in range(max_iters):
        t_cur = flange_pose_matrix(backend, q)
        err = _pose_error_vec(t_cur, t_target)
        pos_err = float(np.linalg.norm(err[:3]))
        rot_err_deg = float(math.degrees(np.linalg.norm(err[3:])))
        if pos_err < 1e-5 and rot_err_deg < 0.005:
            return q, pos_err, rot_err_deg
        jac = np.zeros((6, 6), dtype=np.float64)
        for j in range(6):
            qp = q.copy()
            qp[j] += eps
            tp = flange_pose_matrix(backend, qp)
            jac[:, j] = _pose_error_vec(t_cur, tp) / eps
        dq = jac.T @ np.linalg.solve(jac @ jac.T + lam2 * np.eye(6, dtype=np.float64), err)
        max_step = float(np.max(np.abs(dq)))
        if max_step > 0.25:
            dq *= 0.25 / max_step
        q = np.clip(q + dq, lows, highs)

    t_final = flange_pose_matrix(backend, q)
    err = _pose_error_vec(t_final, t_target)
    return q, float(np.linalg.norm(err[:3])), float(math.degrees(np.linalg.norm(err[3:])))


def solve_symmetric_aligned_ik(
    backend: MujocoCollisionBackend,
    pos_m: tuple[float, float, float] | FloatArray,
    cube_yaw_deg: float,
    q_seed: FloatArray,
    *,
    max_abs_j6_deg: float = MAX_ABS_J6_DEG,
) -> tuple[FloatArray, float, float, float]:
    """Solve IK for the 90-degree-equivalent cube yaw minimizing ``|J6|``."""
    base_yaw = choose_symmetric_yaw_deg(cube_yaw_deg, (float(pos_m[0]), float(pos_m[1])))
    candidates = [base_yaw, base_yaw + 90.0, base_yaw - 90.0]
    best: tuple[float, FloatArray, float, float, float] | None = None
    for yaw in candidates:
        q_seed_try = q_seed.copy()
        q_seed_try[5] = 0.0
        q, pe, re = solve_ik_dls(
            backend,
            flange_target_matrix(pos_m, yaw),
            q_seed_try,
            max_abs_j6_deg=MAX_ABS_J6_SEARCH_DEG,
        )
        if pe <= IK_MAX_POS_ERR_M and re <= IK_MAX_ROT_ERR_DEG:
            abs_j6 = abs(math.degrees(float(q[5])))
            if best is None or abs_j6 < best[0]:
                best = (abs_j6, q, pe, re, yaw)
    if best is None:
        raise RuntimeError(f"IK failed for all symmetric yaw candidates at pos={pos_m}, yaw={cube_yaw_deg:.1f} deg")
    abs_j6, q, pe, re, yaw = best
    if abs_j6 > max_abs_j6_deg + 2.0:
        raise RuntimeError(f"Aligned IK violates |J6|<={max_abs_j6_deg} deg: got {abs_j6:.2f} deg")
    return q, pe, re, yaw


@dataclass(frozen=True)
class SegmentPreflight:
    label: str
    max_dq_deg: float
    min_flange_z_mm: float
    min_dist_mm: float
    closest_pair: str
    environment: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "max_dq_deg": round(self.max_dq_deg, 2),
            "min_flange_z_mm": round(self.min_flange_z_mm, 2),
            "min_dist_mm": round(self.min_dist_mm, 2),
            "closest_pair": self.closest_pair,
            "environment": self.environment,
        }


def check_segment_clearance(
    backend: MujocoCollisionBackend,
    q_start: FloatArray,
    q_end: FloatArray,
    *,
    label: str,
    samples: int = INTERP_SAMPLES_PER_SEG,
    min_clearance_m: float = MIN_COLLISION_CLEARANCE_M,
    max_step_dq_deg: float = 95.0,
) -> SegmentPreflight:
    """Fail-closed linear joint-space collision and step-jump preflight."""
    max_dq_deg = float(np.max(np.abs(np.degrees(q_end - q_start))))
    if max_dq_deg > max_step_dq_deg:
        raise RuntimeError(f"Segment {label!r} exceeds max joint jump {max_step_dq_deg} deg: {max_dq_deg:.2f} deg")
    min_dist = math.inf
    min_flange_z = math.inf
    closest_pair = ""
    closest_env = False
    for i in range(samples + 1):
        alpha = i / samples
        q = (1.0 - alpha) * q_start + alpha * q_end
        pos, _ = backend.body_pose_in_base("link6", q)
        min_flange_z = min(min_flange_z, float(pos[2]))
        res = backend.check(q, stage=label)
        if not math.isfinite(res.min_distance_m):
            raise RuntimeError(f"Segment {label!r} step {i} returned non-finite collision distance")
        if res.min_distance_m < min_dist:
            min_dist = float(res.min_distance_m)
            closest_pair = f"{res.link_a}<->{res.link_b}"
            closest_env = bool(res.environment)
        if res.colliding or res.min_distance_m < min_clearance_m:
            raise RuntimeError(
                f"Segment {label!r} failed collision preflight at step {i}: "
                f"{res.min_distance_m * 1000:.1f} mm < {min_clearance_m * 1000:.1f} mm "
                f"({res.link_a}<->{res.link_b}, env={res.environment})"
            )
    return SegmentPreflight(
        label=label,
        max_dq_deg=max_dq_deg,
        min_flange_z_mm=min_flange_z * 1000.0,
        min_dist_mm=min_dist * 1000.0,
        closest_pair=closest_pair,
        environment=closest_env,
    )


def check_cartesian_segment_clearance(
    backend: MujocoCollisionBackend,
    pos_start_m: tuple[float, float, float] | FloatArray,
    yaw_start_deg: float,
    pos_end_m: tuple[float, float, float] | FloatArray,
    yaw_end_deg: float,
    q_start: FloatArray,
    *,
    label: str,
    samples: int = INTERP_SAMPLES_PER_SEG,
    min_clearance_m: float = MIN_COLLISION_CLEARANCE_M,
    max_step_deg: float = 20.0,
    max_abs_j6_deg: float = 52.0,
    max_abs_j4_deg: float = MAX_ABS_J4_DEG,
) -> SegmentPreflight:
    """Fail-closed Cartesian straight-line (MoveL) IK continuity and collision preflight."""
    p0 = np.asarray(pos_start_m, dtype=np.float64)
    p1 = np.asarray(pos_end_m, dtype=np.float64)
    dyaw_deg = (float(yaw_end_deg) - float(yaw_start_deg) + 180.0) % 360.0 - 180.0
    q_prev = np.asarray(q_start, dtype=np.float64).copy()
    min_dist = math.inf
    min_flange_z = math.inf
    closest_pair = ""
    closest_env = False
    for i in range(samples + 1):
        alpha = i / samples
        pos_i = (1.0 - alpha) * p0 + alpha * p1
        yaw_i = float(yaw_start_deg) + alpha * dyaw_deg
        q_i, pe, re = solve_ik_dls(
            backend,
            flange_target_matrix(pos_i, yaw_i),
            q_prev,
            max_abs_j4_deg=max_abs_j4_deg,
            max_abs_j6_deg=MAX_ABS_J6_SEARCH_DEG,
        )
        if pe > IK_MAX_POS_ERR_M or re > IK_MAX_ROT_ERR_DEG:
            raise RuntimeError(f"Cartesian segment {label!r} step {i} IK failed: {pe * 1000:.2f} mm / {re:.2f} deg")
        if abs(math.degrees(float(q_i[5]))) > max_abs_j6_deg:
            raise RuntimeError(
                f"Cartesian segment {label!r} step {i} violates |J6|<={max_abs_j6_deg:.1f} deg: "
                f"{math.degrees(float(q_i[5])):.2f} deg"
            )
        if abs(math.degrees(float(q_i[3]))) > max_abs_j4_deg:
            raise RuntimeError(
                f"Cartesian segment {label!r} step {i} violates |J4|<={max_abs_j4_deg:.1f} deg: "
                f"{math.degrees(float(q_i[3])):.2f} deg"
            )
        if i > 0:
            step_deg = float(np.max(np.abs(np.degrees(q_i - q_prev))))
            if step_deg > max_step_deg:
                raise RuntimeError(
                    f"Cartesian segment {label!r} step {i} jump {step_deg:.2f} deg > {max_step_deg:.1f} deg"
                )
        fk_pos, _ = backend.body_pose_in_base("link6", q_i)
        min_flange_z = min(min_flange_z, float(fk_pos[2]))
        res = backend.check(q_i, stage=label)
        if not math.isfinite(res.min_distance_m):
            raise RuntimeError(f"Cartesian segment {label!r} step {i} returned non-finite collision distance")
        if res.min_distance_m < min_dist:
            min_dist = float(res.min_distance_m)
            closest_pair = f"{res.link_a}<->{res.link_b}"
            closest_env = bool(res.environment)
        if res.colliding or res.min_distance_m < min_clearance_m:
            raise RuntimeError(
                f"Cartesian segment {label!r} failed collision preflight at step {i}: "
                f"{res.min_distance_m * 1000:.1f} mm < {min_clearance_m * 1000:.1f} mm "
                f"({res.link_a}<->{res.link_b}, env={res.environment})"
            )
        q_prev = q_i
    max_dq_deg = float(np.max(np.abs(np.degrees(q_prev - q_start))))
    return SegmentPreflight(
        label=label,
        max_dq_deg=max_dq_deg,
        min_flange_z_mm=min_flange_z * 1000.0,
        min_dist_mm=min_dist * 1000.0,
        closest_pair=closest_pair,
        environment=closest_env,
    )


def adaptive_arch_blend_radius_m(
    cube_y_m: float,
    box_spec: BoxTaskSpec,
    *,
    box_xy_margin_m: float = DEFAULT_BOX_XY_MARGIN_M,
    min_radius_m: float = DEFAULT_BLEND_RADIUS_MIN_M,
    max_radius_m: float = DEFAULT_BLEND_RADIUS_MAX_M,
) -> float:
    """Compute inverted-U corner blend radius scaled to clearance before the inflated box wall."""
    wall_ny_outer_y = (
        box_spec.box_center_xy_m[1] - box_spec.box_outer_size_m[1] / 2.0 - max(0.0, float(box_xy_margin_m))
    )
    dist_to_wall = max(0.0, wall_ny_outer_y - float(cube_y_m))
    return max(min_radius_m, min(max_radius_m, 0.55 * dist_to_wall))


def check_blended_corner_clearance(
    backend: MujocoCollisionBackend,
    pos_a_m: tuple[float, float, float] | FloatArray,
    pos_corner_m: tuple[float, float, float] | FloatArray,
    pos_b_m: tuple[float, float, float] | FloatArray,
    yaw_a_deg: float,
    yaw_corner_deg: float,
    yaw_b_deg: float,
    q_corner: FloatArray,
    *,
    radius_m: float,
    label: str,
    samples: int = 25,
    min_clearance_m: float = MIN_COLLISION_CLEARANCE_M,
    max_abs_j6_deg: float = 52.0,
    max_abs_j4_deg: float = MAX_ABS_J4_DEG,
) -> SegmentPreflight:
    """Fail-closed quadratic Bezier corner-blend IK continuity and collision preflight."""
    pa = np.asarray(pos_a_m, dtype=np.float64)
    pc = np.asarray(pos_corner_m, dtype=np.float64)
    pb = np.asarray(pos_b_m, dtype=np.float64)
    v_in = pc - pa
    v_out = pb - pc
    d_in = float(np.linalg.norm(v_in))
    d_out = float(np.linalg.norm(v_out))
    if d_in < 1e-6 or d_out < 1e-6:
        raise RuntimeError(f"Blended corner {label!r} has degenerate segment length: in={d_in:.6f}, out={d_out:.6f}")
    u_in = v_in / d_in
    u_out = v_out / d_out
    r_eff = min(max(0.0, float(radius_m)), 0.45 * d_in, 0.45 * d_out)
    p_in = pc - r_eff * u_in
    p_out = pc + r_eff * u_out

    def _wrap180(deg: float) -> float:
        return (deg + 180.0) % 360.0 - 180.0

    dyaw_in = _wrap180(float(yaw_corner_deg) - float(yaw_a_deg))
    dyaw_out = _wrap180(float(yaw_b_deg) - float(yaw_corner_deg))
    d_yc_in = -(r_eff / d_in) * dyaw_in
    d_yc_out = (r_eff / d_out) * dyaw_out

    q_prev = np.asarray(q_corner, dtype=np.float64).copy()
    q_first: FloatArray | None = None
    min_dist = math.inf
    min_flange_z = math.inf
    closest_pair = ""
    closest_env = False
    for i in range(samples + 1):
        t = i / samples
        omt = 1.0 - t
        pos_i = (omt * omt) * p_in + (2.0 * omt * t) * pc + (t * t) * p_out
        yaw_i = float(yaw_corner_deg) + (omt * omt) * d_yc_in + (t * t) * d_yc_out
        q_i, pe, re = solve_ik_dls(
            backend,
            flange_target_matrix(pos_i, yaw_i),
            q_prev,
            max_abs_j4_deg=max_abs_j4_deg,
            max_abs_j6_deg=MAX_ABS_J6_SEARCH_DEG,
        )
        if pe > IK_MAX_POS_ERR_M or re > IK_MAX_ROT_ERR_DEG:
            raise RuntimeError(f"Blended corner {label!r} step {i} IK failed: {pe * 1000:.2f} mm / {re:.2f} deg")
        if abs(math.degrees(float(q_i[5]))) > max_abs_j6_deg:
            raise RuntimeError(
                f"Blended corner {label!r} step {i} violates |J6|<={max_abs_j6_deg:.1f} deg: "
                f"{math.degrees(float(q_i[5])):.2f} deg"
            )
        if abs(math.degrees(float(q_i[3]))) > max_abs_j4_deg:
            raise RuntimeError(
                f"Blended corner {label!r} step {i} violates |J4|<={max_abs_j4_deg:.1f} deg: "
                f"{math.degrees(float(q_i[3])):.2f} deg"
            )
        fk_pos, _ = backend.body_pose_in_base("link6", q_i)
        min_flange_z = min(min_flange_z, float(fk_pos[2]))
        res = backend.check(q_i, stage=label)
        if not math.isfinite(res.min_distance_m):
            raise RuntimeError(f"Blended corner {label!r} step {i} returned non-finite collision distance")
        if res.min_distance_m < min_dist:
            min_dist = float(res.min_distance_m)
            closest_pair = f"{res.link_a}<->{res.link_b}"
            closest_env = bool(res.environment)
        if res.colliding or res.min_distance_m < min_clearance_m:
            raise RuntimeError(
                f"Blended corner {label!r} failed collision preflight at step {i}: "
                f"{res.min_distance_m * 1000:.1f} mm < {min_clearance_m * 1000:.1f} mm "
                f"({res.link_a}<->{res.link_b}, env={res.environment})"
            )
        if q_first is None:
            q_first = q_i.copy()
        q_prev = q_i
    assert q_first is not None
    max_dq_deg = float(np.max(np.abs(np.degrees(q_prev - q_first))))
    return SegmentPreflight(
        label=label,
        max_dq_deg=max_dq_deg,
        min_flange_z_mm=min_flange_z * 1000.0,
        min_dist_mm=min_dist * 1000.0,
        closest_pair=closest_pair,
        environment=closest_env,
    )


def compute_pick_place_heights_m(
    urdf_path: Path,
    box_spec: BoxTaskSpec,
    z_desk_m: float,
    *,
    cube_top_z_m: float,
    grasp_tip_clearance_m: float = 0.005,
    pregrasp_above_cube_m: float = DEFAULT_PREGRASP_ABOVE_CUBE_M,
    air_test_offset_m: float = 0.0,
) -> dict[str, float]:
    """Compute exact link6 flange Z heights using the loaded URDF with camera_stand."""
    drive_z = _urdf_drive_joint_z_from_link6(urdf_path)
    _, tip_below_open = g2_pad_heights_below_link6_m(0.050, drive_z_from_link6_m=drive_z)
    _, tip_below_cube = g2_pad_heights_below_link6_m(box_spec.cube_size_m, drive_z_from_link6_m=drive_z)
    z_grasp = float(z_desk_m) + grasp_tip_clearance_m + tip_below_cube
    z_pregrasp = float(cube_top_z_m) + pregrasp_above_cube_m + tip_below_open
    # Cube bottom sits grasp_tip_clearance_m below pad tip while held.
    cube_bottom_below_link6 = tip_below_cube + grasp_tip_clearance_m
    z_rim = box_spec.rim_z_m(z_desk_m)
    z_release_base = max(
        z_rim + box_spec.release_bottom_clearance_m + cube_bottom_below_link6,
        DEFAULT_RELEASE_MIN_Z_M,
        z_pregrasp + 0.040,
    )
    return {
        "drive_z_from_link6_m": drive_z,
        "tip_below_open_m": tip_below_open,
        "tip_below_cube_m": tip_below_cube,
        "z_desk_m": float(z_desk_m),
        "z_rim_m": z_rim,
        "z_pregrasp_m": z_pregrasp + air_test_offset_m,
        "z_grasp_m": z_grasp + air_test_offset_m,
        "z_transit_m": z_release_base + air_test_offset_m,
        "z_release_m": z_release_base + air_test_offset_m,
    }
