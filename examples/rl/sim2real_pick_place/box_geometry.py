"""Box geometry, gripper fingertip height, symmetric yaw alignment, IK, and MuJoCo trajectory checks."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray
from ufactory.cameras import (
    CameraCalibration,
    compute_flange_to_optical_cv,
    compute_link_to_frame_transform,
    load_camera_calibration,
    resolve_stream_extrinsic,
)
from ufactory.config import discover_asset_locator
from ufactory.grippers.g2 import (
    G2_LINKAGE_GEOMETRY,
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
from ufactory.safety.cartesian import (
    CartesianCheckResult,
    flange_down_target_matrix,
    solve_mujoco_pose_ik_dls,
)
from ufactory.safety.cartesian import (
    check_blended_corner_clearance as _core_check_blended_corner_clearance,
)
from ufactory.safety.cartesian import (
    check_cartesian_segment_clearance as _core_check_cartesian_segment_clearance,
)
from ufactory.safety.cartesian import (
    clamp_blend_radius_m as clamp_blend_radius_m,
)

from examples.rl.sim2real_pick_place.camera_spec import (
    DEFAULT_CAMERA,
    get_camera_spec,
)
from examples.rl.sim2real_pick_place.gripper_spec import (
    DEFAULT_GRIPPER,
    get_gripper_spec,
)

FloatArray = NDArray[np.float64]

_ASSET_LOCATOR = discover_asset_locator()
DEFAULT_IP: str | None = None
DEFAULT_EXPECTED_SN: str | None = None
DEFAULT_CAMERA_SN: str | None = None
DEFAULT_KINEMATICS_YAML: Path | None = None
DEFAULT_PACKAGING_YAML = _ASSET_LOCATOR.require("assets/configs/tasks/packaging.yaml")

JOINT_NAMES_6: tuple[str, ...] = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")

# Authoritative combined tool load (URDF: G2 751.4 g + camera_stand 48.0 g + D435 75.0 g)
COMBINED_TOOL_LOAD_KG = 0.874
COMBINED_TOOL_COM_MM: tuple[float, float, float] = (7.0, -1.2, 62.2)
RECOMMENDED_COLLISION_SENSITIVITY = 2

# Default high-overview scan pose covering spawn zone and box front rim
SCAN_FLANGE_POS_M: tuple[float, float, float] = (0.320, 0.000, 0.420)
DEFAULT_PREGRASP_ABOVE_CUBE_M = 0.040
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

# Safe cube spawn keep-in zone aligned with D435 SCAN FOV and RL training distribution.
SPAWN_X_RANGE_M: tuple[float, float] = (0.275, 0.505)
SPAWN_Y_RANGE_M: tuple[float, float] = (-0.210, 0.095)


# Speed & G2 status constants (xArm SDK G2 speed unit is mm/s in [15, 225]; acc = 10 * vel)
DEFAULT_MOVEL_SPEED_MM_S = 250.0
DEFAULT_MOVEL_ACC_MM_S2 = 2500.0
DEFAULT_EMPTY_SPEED_MM_S = 400.0
DEFAULT_EMPTY_ACC_MM_S2 = 4000.0
DEFAULT_MOVEJ_SPEED_RAD_S = 0.7
G2_OPEN_GAP_M = 0.084
G2_MAX_REACH_GAP_M = 0.018
G2_DEFAULT_SPEED_MM_S = 112
# Re-exported from ufactory.grippers.g2 (G2_STATUS_STOPPED, G2_STATUS_MOVING, G2_STATUS_CAUGHT).


@dataclass(frozen=True)
class BoxTaskSpec:
    """Packaging box and cube specification loaded from ``packaging.yaml``."""

    cube_size_m: float
    cube_mass_kg: float
    box_outer_size_m: tuple[float, float, float]
    box_center_xy_m: tuple[float, float]
    box_wall_thickness_m: float
    box_floor_top_z_m: float
    release_bottom_clearance_m: float
    grasp_gap_m: float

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
        )

    def rim_z_m(self, z_desk_m: float) -> float:
        return float(z_desk_m) + self.box_floor_top_z_m + self.box_outer_size_m[2]

    def build_obstacles(
        self,
        z_desk_m: float,
        *,
        include_box: bool = True,
        desk_size_xy_m: tuple[float, float] = (1.4, 1.4),
        desk_thickness_m: float = 0.040,
        desk_center_xy_m: tuple[float, float] = (0.35, 0.0),
    ) -> list[EnvironmentObstacle]:
        """Build base-frame desk and physical 5-panel cardboard box obstacles."""
        obstacles = [
            EnvironmentObstacle(
                name="desk",
                size_m=(desk_size_xy_m[0], desk_size_xy_m[1], desk_thickness_m),
                center_m=(desk_center_xy_m[0], desk_center_xy_m[1], float(z_desk_m) - desk_thickness_m / 2.0),
            )
        ]
        if not include_box:
            return obstacles
        ox, oy, oz = self.box_outer_size_m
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


def urdf_drive_joint_z_from_link6(urdf_path: Path, *, gripper: str = DEFAULT_GRIPPER) -> float:
    spec = get_gripper_spec(gripper)
    base_z = float(compute_link_to_frame_transform(urdf_path, "link6", spec.base_link)[2, 3])
    return base_z + spec.base_joint_z_m


def _urdf_drive_joint_z_from_link6(urdf_path: Path, *, gripper: str = DEFAULT_GRIPPER) -> float:
    return urdf_drive_joint_z_from_link6(urdf_path, gripper=gripper)


def gripper_pad_heights_below_link6_m(
    gap_m: float,
    *,
    drive_z_from_link6_m: float | None = None,
    gripper: str = DEFAULT_GRIPPER,
) -> tuple[float, float]:
    """Return ``(pad_center_below_link6_m, pad_tip_below_link6_m)`` for a parallel gripper gap."""
    spec = get_gripper_spec(gripper)
    if drive_z_from_link6_m is None:
        # Nominal flange-to-drive Z with camera_stand (3 mm) + Robotiq adapter (11 mm if applicable).
        adapter_lift = 0.011 if spec.name == "robotiq_2f_85" else 0.0
        drive_z_from_link6_m = spec.base_joint_z_m + CAMERA_STAND_THICKNESS_M + adapter_lift
    return spec.pad_heights_below_link6_m(gap_m, drive_z_from_link6_m=drive_z_from_link6_m)


def g2_pad_heights_below_link6_m(
    gap_m: float,
    *,
    drive_z_from_link6_m: float = G2_LINKAGE_GEOMETRY.base_joint_z_m + CAMERA_STAND_THICKNESS_M,
) -> tuple[float, float]:
    """Return ``(pad_center_below_link6_m, pad_tip_below_link6_m)`` for a parallel G2 gap."""
    return gripper_pad_heights_below_link6_m(
        gap_m,
        drive_z_from_link6_m=drive_z_from_link6_m,
        gripper="gripper_g2",
    )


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


def combined_tool_payload(
    gripper: str = DEFAULT_GRIPPER,
    camera: str = DEFAULT_CAMERA,
) -> tuple[float, tuple[float, float, float]]:
    """Return combined ``(mass_kg, com_mm)`` adjusted for wrist camera mass delta vs D435 (75 g)."""
    grip_spec = get_gripper_spec(gripper)
    cam_spec = get_camera_spec(camera)
    mass_kg = round(grip_spec.combined_tool_load_kg + (cam_spec.mass_kg - 0.075), 3)
    return mass_kg, grip_spec.combined_tool_com_mm


def compose_calibrated_urdf(
    expected_sn: str | None = DEFAULT_EXPECTED_SN,
    *,
    kinematics_yaml: Path | None = DEFAULT_KINEMATICS_YAML,
    gripper: str = DEFAULT_GRIPPER,
    camera: str = DEFAULT_CAMERA,
) -> Path:
    spec = get_gripper_spec(gripper)
    cam_spec = get_camera_spec(camera)
    base_urdf = compose_robot_urdf("xarm6", spec.name, accessory=cam_spec.name, mounting_plate=True)
    if kinematics_yaml is not None:
        kin_path = Path(kinematics_yaml)
        if not kin_path.is_file():
            raise FileNotFoundError(f"kinematics calibration YAML not found: {kin_path}")
        if not expected_sn:
            raise ValueError("kinematics calibration requires a non-empty expected_sn")
        kin_cal = load_kinematics_calibration(
            str(kin_path),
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
    gripper_drive_rad: float | None = None,
    gripper: str = DEFAULT_GRIPPER,
) -> MujocoCollisionBackend:
    """Build MuJoCo collision backend with desk + optional 5-panel box and flange-subtree filter."""
    grip_spec = get_gripper_spec(gripper)
    spec = box_spec or BoxTaskSpec.from_packaging_yaml()
    obstacles = spec.build_obstacles(z_desk_m, include_box=include_box)
    drive_val = grip_spec.sim_open_drive if gripper_drive_rad is None else float(gripper_drive_rad)
    backend = MujocoCollisionBackend(
        urdf_path,
        joint_names=JOINT_NAMES_6,
        ee_link="link6",
        obstacles=obstacles,
        passive_joint_positions={grip_spec.drive_joint: drive_val},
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
    return flange_down_target_matrix(pos_m, yaw_deg)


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
    return solve_mujoco_pose_ik_dls(
        backend,
        t_target,
        q_init,
        joint_names=JOINT_NAMES_6,
        ee_link="link6",
        joint_abs_limits_deg={3: float(max_abs_j4_deg), 5: float(max_abs_j6_deg)},
        max_iters=max_iters,
        eps=eps,
    )


def validate_ik_solution(
    q: FloatArray,
    pos_err_m: float,
    rot_err_deg: float,
    *,
    label: str,
    max_pos_err_m: float = IK_MAX_POS_ERR_M,
    max_rot_err_deg: float = IK_MAX_ROT_ERR_DEG,
) -> FloatArray:
    """Fail-closed check that an IK solution and residuals are finite and within tolerances."""
    q_arr = np.asarray(q, dtype=np.float64).reshape(-1)
    pe = float(pos_err_m)
    re = float(rot_err_deg)
    if (
        q_arr.shape[0] != len(JOINT_NAMES_6)
        or not np.all(np.isfinite(q_arr))
        or not math.isfinite(pe)
        or not math.isfinite(re)
        or pe > float(max_pos_err_m)
        or re > float(max_rot_err_deg)
    ):
        raise RuntimeError(f"{label} IK failed: {pe * 1000:.2f} mm / {re:.2f} deg")
    return q_arr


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
        if (
            np.all(np.isfinite(q))
            and math.isfinite(pe)
            and math.isfinite(re)
            and pe <= IK_MAX_POS_ERR_M
            and re <= IK_MAX_ROT_ERR_DEG
        ):
            abs_j6 = abs(math.degrees(float(q[5])))
            if best is None or abs_j6 < best[0]:
                best = (abs_j6, q, pe, re, yaw)
    if best is None:
        raise RuntimeError(f"IK failed for all symmetric yaw candidates at pos={pos_m}, yaw={cube_yaw_deg:.1f} deg")
    abs_j6, q, pe, re, yaw = best
    if abs_j6 > max_abs_j6_deg + 2.0:
        raise RuntimeError(f"Aligned IK violates |J6|<={max_abs_j6_deg} deg: got {abs_j6:.2f} deg")
    return q, pe, re, yaw


SegmentCheckResult = CartesianCheckResult


def sample_gripper_clearance_gaps_m(
    *gaps_m: float | None,
    gripper: str = DEFAULT_GRIPPER,
    dedup_tol_m: float = 1e-4,
) -> list[float]:
    """Return deduplicated gripper gaps covering an interval, injecting the linkage max-reach peak."""
    return get_gripper_spec(gripper).sample_clearance_gaps_m(*gaps_m, dedup_tol_m=dedup_tol_m)


def sample_g2_clearance_gaps_m(
    *gaps_m: float | None,
    max_reach_gap_m: float = G2_MAX_REACH_GAP_M,
    open_gap_m: float = G2_OPEN_GAP_M,
    dedup_tol_m: float = 1e-4,
) -> list[float]:
    """Return deduplicated G2 gaps covering an interval, injecting the 18 mm fingertip peak."""
    raw: list[float] = []
    for g_opt in gaps_m:
        if g_opt is None:
            continue
        g_val = float(g_opt)
        if not math.isfinite(g_val):
            raise ValueError(f"non-finite g2 gap: {g_opt!r}")
        raw.append(max(0.0, min(float(open_gap_m), g_val)))
    if not raw:
        return []
    min_g, max_g = min(raw), max(raw)
    if min_g < float(max_reach_gap_m) < max_g:
        raw.append(float(max_reach_gap_m))
    unique: list[float] = []
    for g_val in raw:
        if all(abs(g_val - prev) > float(dedup_tol_m) for prev in unique):
            unique.append(g_val)
    return unique


def check_gripper_gap_sweep_clearance(
    backend: MujocoCollisionBackend,
    q_rad: FloatArray,
    gap_start_m: float,
    gap_end_m: float,
    *,
    label: str,
    samples: int = 11,
    min_clearance_m: float = MIN_COLLISION_CLEARANCE_M,
    gripper: str = DEFAULT_GRIPPER,
) -> CartesianCheckResult:
    """Fail-closed in-place jaw sweep clearance check from ``gap_start_m`` to ``gap_end_m``."""
    spec = get_gripper_spec(gripper)
    q = np.asarray(q_rad, dtype=np.float64).reshape(-1)
    g0 = float(gap_start_m)
    g1 = float(gap_end_m)
    if q.shape != (len(JOINT_NAMES_6),) or not np.all(np.isfinite(q)):
        raise RuntimeError(f"Gripper sweep {label!r} contains non-finite joint configuration")
    if not (math.isfinite(g0) and math.isfinite(g1)):
        raise RuntimeError(f"Gripper sweep {label!r} contains non-finite gap bounds")
    g0 = spec.clamp_gap_m(g0)
    g1 = spec.clamp_gap_m(g1)
    n_samples = max(2, int(samples))
    grid = list(np.linspace(g0, g1, n_samples, dtype=np.float64))
    lo_g, hi_g = min(g0, g1), max(g0, g1)
    if lo_g < spec.max_reach_gap_m < hi_g:
        grid.append(spec.max_reach_gap_m)
    unique_gaps: list[float] = []
    for g_val in grid:
        if all(abs(float(g_val) - prev) > 1e-4 for prev in unique_gaps):
            unique_gaps.append(float(g_val))

    pos, _ = backend.body_pose_in_base("link6", q)
    if not np.all(np.isfinite(pos)):
        raise RuntimeError(f"Gripper sweep {label!r} returned non-finite FK position")
    min_dist = math.inf
    closest_pair = ""
    closest_env = False
    for g_m in unique_gaps:
        drive = spec.gap_m_to_sim_drive(g_m)
        res = backend.check(q, stage=label, gripper_drive=drive)
        if not math.isfinite(res.min_distance_m):
            raise RuntimeError(f"Gripper sweep {label!r} at gap {g_m * 1000:.1f} mm returned non-finite distance")
        if res.min_distance_m < min_dist:
            min_dist = float(res.min_distance_m)
            closest_pair = f"{res.link_a}<->{res.link_b}"
            closest_env = bool(res.environment)
        if res.colliding or res.min_distance_m < min_clearance_m:
            raise RuntimeError(
                f"Gripper sweep {label!r} failed collision check at gap {g_m * 1000:.1f} mm: "
                f"{res.min_distance_m * 1000:.1f} mm < {min_clearance_m * 1000:.1f} mm "
                f"({res.link_a}<->{res.link_b}, env={res.environment})"
            )
    return CartesianCheckResult(
        label=label,
        max_dq_deg=0.0,
        min_ee_z_mm=float(pos[2]) * 1000.0,
        min_dist_mm=min_dist * 1000.0,
        closest_pair=closest_pair,
        environment=closest_env,
    )


def check_g2_gap_sweep_clearance(
    backend: MujocoCollisionBackend,
    q_rad: FloatArray,
    gap_start_m: float,
    gap_end_m: float,
    *,
    label: str,
    samples: int = 11,
    min_clearance_m: float = MIN_COLLISION_CLEARANCE_M,
) -> CartesianCheckResult:
    """Fail-closed in-place G2 jaw sweep clearance check from ``gap_start_m`` to ``gap_end_m``."""
    return check_gripper_gap_sweep_clearance(
        backend,
        q_rad,
        gap_start_m,
        gap_end_m,
        label=label,
        samples=samples,
        min_clearance_m=min_clearance_m,
        gripper="gripper_g2",
    )


def check_segment_clearance(
    backend: MujocoCollisionBackend,
    q_start: FloatArray,
    q_end: FloatArray,
    *,
    label: str,
    samples: int = INTERP_SAMPLES_PER_SEG,
    min_clearance_m: float = MIN_COLLISION_CLEARANCE_M,
    max_step_dq_deg: float = 95.0,
    gripper_drives: Sequence[float | None] | None = None,
) -> CartesianCheckResult:
    """Fail-closed linear joint-space collision and step-jump trajectory check."""
    q0 = np.asarray(q_start, dtype=np.float64)
    q1 = np.asarray(q_end, dtype=np.float64)
    if not (np.all(np.isfinite(q0)) and np.all(np.isfinite(q1))):
        raise RuntimeError(f"Segment {label!r} contains non-finite joint targets")
    max_dq_deg = float(np.max(np.abs(np.degrees(q1 - q0))))
    if not math.isfinite(max_dq_deg) or max_dq_deg > max_step_dq_deg:
        raise RuntimeError(f"Segment {label!r} exceeds max joint jump {max_step_dq_deg} deg: {max_dq_deg:.2f} deg")
    drives: tuple[float | None, ...] | None = None
    if gripper_drives is not None:
        drives = tuple(gripper_drives)
        if not drives:
            raise ValueError("gripper_drives must be non-empty when provided")
    min_dist = math.inf
    min_flange_z = math.inf
    closest_pair = ""
    closest_env = False
    for i in range(samples + 1):
        alpha = i / samples
        q = (1.0 - alpha) * q0 + alpha * q1
        pos, _ = backend.body_pose_in_base("link6", q)
        if not np.all(np.isfinite(pos)):
            raise RuntimeError(f"Segment {label!r} step {i} returned non-finite FK position")
        min_flange_z = min(min_flange_z, float(pos[2]))
        if drives is None:
            step_results = [backend.check(q, stage=label)]
        else:
            step_results = [
                backend.check(q, stage=label) if d is None else backend.check(q, stage=label, gripper_drive=float(d))
                for d in drives
            ]
        for res in step_results:
            if not math.isfinite(res.min_distance_m):
                raise RuntimeError(f"Segment {label!r} step {i} returned non-finite collision distance")
            if res.min_distance_m < min_dist:
                min_dist = float(res.min_distance_m)
                closest_pair = f"{res.link_a}<->{res.link_b}"
                closest_env = bool(res.environment)
            if res.colliding or res.min_distance_m < min_clearance_m:
                raise RuntimeError(
                    f"Segment {label!r} failed collision check at step {i}: "
                    f"{res.min_distance_m * 1000:.1f} mm < {min_clearance_m * 1000:.1f} mm "
                    f"({res.link_a}<->{res.link_b}, env={res.environment})"
                )
    return CartesianCheckResult(
        label=label,
        max_dq_deg=max_dq_deg,
        min_ee_z_mm=min_flange_z * 1000.0,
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
    gripper_drives: Sequence[float | None] | None = None,
) -> CartesianCheckResult:
    """Fail-closed Cartesian straight-line (MoveL) trajectory check delegating to ``ufactory.safety.cartesian``."""

    def _ik(target_pose: FloatArray, q_prev: FloatArray) -> tuple[FloatArray, float, float]:
        return solve_ik_dls(
            backend,
            target_pose,
            q_prev,
            max_abs_j4_deg=max_abs_j4_deg,
            max_abs_j6_deg=MAX_ABS_J6_SEARCH_DEG,
        )

    return _core_check_cartesian_segment_clearance(
        backend,
        pos_start_m,
        yaw_start_deg,
        pos_end_m,
        yaw_end_deg,
        q_start,
        label=label,
        ik_solver=_ik,
        ee_link="link6",
        samples=samples,
        min_clearance_m=min_clearance_m,
        max_ik_pos_err_m=IK_MAX_POS_ERR_M,
        max_ik_rot_err_deg=IK_MAX_ROT_ERR_DEG,
        max_step_deg=max_step_deg,
        joint_abs_limits_deg={3: float(max_abs_j4_deg), 5: float(max_abs_j6_deg)},
        gripper_drives=gripper_drives,
    )


def adaptive_arch_blend_radius_m(
    cube_y_m: float,
    box_spec: BoxTaskSpec,
    *,
    min_radius_m: float = DEFAULT_BLEND_RADIUS_MIN_M,
    max_radius_m: float = DEFAULT_BLEND_RADIUS_MAX_M,
) -> float:
    """Compute inverted-U corner blend radius scaled to clearance before the box wall."""
    wall_ny_outer_y = box_spec.box_center_xy_m[1] - box_spec.box_outer_size_m[1] / 2.0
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
    max_step_deg: float = 20.0,
    max_abs_j6_deg: float = 52.0,
    max_abs_j4_deg: float = MAX_ABS_J4_DEG,
    gripper_drives: Sequence[float | None] | None = None,
) -> CartesianCheckResult:
    """Fail-closed quadratic Bezier corner-blend trajectory check delegating to ``ufactory.safety.cartesian``."""

    def _ik(target_pose: FloatArray, q_prev: FloatArray) -> tuple[FloatArray, float, float]:
        return solve_ik_dls(
            backend,
            target_pose,
            q_prev,
            max_abs_j4_deg=max_abs_j4_deg,
            max_abs_j6_deg=MAX_ABS_J6_SEARCH_DEG,
        )

    return _core_check_blended_corner_clearance(
        backend,
        pos_a_m,
        pos_corner_m,
        pos_b_m,
        yaw_a_deg,
        yaw_corner_deg,
        yaw_b_deg,
        q_corner,
        radius_m=radius_m,
        label=label,
        ik_solver=_ik,
        ee_link="link6",
        samples=samples,
        min_clearance_m=min_clearance_m,
        max_ik_pos_err_m=IK_MAX_POS_ERR_M,
        max_ik_rot_err_deg=IK_MAX_ROT_ERR_DEG,
        max_step_deg=max_step_deg,
        joint_abs_limits_deg={3: float(max_abs_j4_deg), 5: float(max_abs_j6_deg)},
        gripper_drives=gripper_drives,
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
    gripper: str = DEFAULT_GRIPPER,
) -> dict[str, float]:
    """Compute exact link6 flange Z heights using the loaded URDF with camera_stand."""
    drive_z = urdf_drive_joint_z_from_link6(urdf_path, gripper=gripper)
    _, tip_below_open = gripper_pad_heights_below_link6_m(0.050, drive_z_from_link6_m=drive_z, gripper=gripper)
    _, tip_below_cube = gripper_pad_heights_below_link6_m(
        box_spec.cube_size_m, drive_z_from_link6_m=drive_z, gripper=gripper
    )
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


def resolve_wrist_camera_extrinsic(
    urdf_path: Path,
    calib_path: Path | None,
    *,
    camera: str = DEFAULT_CAMERA,
    expected_camera_sn: str | None = None,
    expected_robot_sn: str | None = None,
    require_robot_sn: bool = False,
) -> tuple[FloatArray, CameraCalibration | None]:
    """Resolve ``T_link6_optical_cv`` from CAD or a validated wrist-camera calibration YAML."""
    cam_spec = get_camera_spec(camera)
    if calib_path is None:
        return compute_link_to_frame_transform(urdf_path, "link6", cam_spec.urdf_optical_frame), None
    calib = load_camera_calibration(
        calib_path,
        expected_camera=cam_spec.name,
        expected_serial=expected_camera_sn,
        expected_robot_sn=expected_robot_sn,
        require_robot_sn=require_robot_sn,
    )
    if calib.t_flange_optical_cv is None:
        raise RuntimeError(f"Camera calibration {calib_path} missing hand-eye transform T_flange_optical_cv")
    nominal_by_stream = {
        stream: compute_flange_to_optical_cv(urdf_path, "link6", cam_spec.name, stream=stream)
        for stream in cam_spec.streams
    }
    return resolve_stream_extrinsic(calib, cam_spec.reference_stream, nominal_by_stream), calib


def verify_live_camera_calibration(
    cam: Any,
    calib: CameraCalibration | None,
    *,
    camera: str = DEFAULT_CAMERA,
    expected_camera_sn: str | None = None,
) -> None:
    """Confirm an opened camera matches the expected model, bound calibration, and serial."""
    cam_spec = get_camera_spec(camera)
    get_profile = getattr(cam, "get_calibration", None)
    if not callable(get_profile):
        return
    live_prof = get_profile()
    label = "D435" if cam_spec.name == "d435" else cam_spec.display_name
    if str(getattr(live_prof, "camera_model", "")) != cam_spec.name:
        raise RuntimeError(f"Expected live {label} camera, got {getattr(live_prof, 'camera_model', None)!r}")
    live_sn = str(getattr(live_prof, "camera_sn", "")).strip()
    if calib is not None and live_sn != calib.camera_sn:
        raise RuntimeError(f"Live {label} serial {live_sn!r} does not match calibration serial {calib.camera_sn!r}")
    if expected_camera_sn is not None and live_sn != str(expected_camera_sn).strip():
        raise RuntimeError(f"Live {label} serial {live_sn!r} does not match expected serial {expected_camera_sn!r}")


def resolve_d435_color_extrinsic(
    urdf_path: Path,
    calib_path: Path | None,
    *,
    expected_camera_sn: str | None = None,
    expected_robot_sn: str | None = None,
    require_robot_sn: bool = False,
) -> tuple[FloatArray, CameraCalibration | None]:
    """Backward-compatible wrapper resolving ``T_link6_color_optical_cv`` for D435."""
    return resolve_wrist_camera_extrinsic(
        urdf_path,
        calib_path,
        camera="d435",
        expected_camera_sn=expected_camera_sn,
        expected_robot_sn=expected_robot_sn,
        require_robot_sn=require_robot_sn,
    )


def verify_live_d435_calibration(
    cam: Any,
    calib: CameraCalibration | None,
    *,
    expected_camera_sn: str | None = None,
) -> None:
    """Backward-compatible wrapper confirming an opened camera is the expected D435."""
    verify_live_camera_calibration(cam, calib, camera="d435", expected_camera_sn=expected_camera_sn)
