#!/usr/bin/env python3
"""Closed-loop Genesis 1.7.0 rigid-body physics comparison vs MuJoCo kinematics.

Strictly offline (no real-robot connection). Reuses the project's calibrated
xArm6 + Gripper G2 + D435 URDF, JointServoDrive, G2GenesisController, mimic
equalities, GLB double-sided PBR surfaces, and deferred flicker-free viewer.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from numpy.typing import NDArray
from ufactory.config import load_robot_config
from ufactory.kinematics.orientation import quat_wxyz_to_rotation, wrap_angle_deg
from ufactory.manipulation.packaging.scene import (
    BLOCK_COLOR,
    CARDBOARD_COLOR,
    CARDBOARD_FRICTION,
    FINGER_FRICTION_MU,
    TABLE_TOP_COLOR,
    color_rough,
)
from ufactory.robots.params import get_robot_params
from ufactory.simulation import (
    JointServoDrive,
    add_contact_force_sensor,
    configure_g2_mimic_constraints,
    make_rigid_options,
    reset_arm_servo,
    reset_scene_sensors,
    step_arm_servo,
    validate_g2_contact_substeps,
)
from ufactory.simulation.collision import apply_collision_geometry_filters
from ufactory.simulation.g2_adapter import G2GenesisController, configure_g2_drive
from ufactory.simulation.robotiq_adapter import (
    RobotiqGenesisController,
    configure_robotiq_drive,
    configure_robotiq_mimic_constraints,
    validate_robotiq_contact_substeps,
)
from ufactory.trajectory.scene import OBJ_FRICTION, gripper_dof_multipliers
from ufactory.visualization.glb import glb_pbr_surfaces, glb_view_surface
from ufactory.visualization.viewer import prime_visual_states, start_deferred_viewer

from examples.rl.sim2real_pick_place.box_geometry import (
    DEFAULT_EXPECTED_SN,
    JOINT_NAMES_6,
    BoxTaskSpec,
    build_collision_backend,
    compose_calibrated_urdf,
    compute_pick_place_heights_m,
    flange_target_matrix,
    solve_ik_dls,
    solve_symmetric_aligned_ik,
)
from examples.rl.sim2real_pick_place.camera_spec import DEFAULT_CAMERA, SUPPORTED_CAMERAS, get_camera_spec
from examples.rl.sim2real_pick_place.gripper_spec import DEFAULT_GRIPPER, SUPPORTED_GRIPPERS, get_gripper_spec

FloatArray = NDArray[np.float64]

OUTPUT_DIR = Path(__file__).resolve().parents[4] / "outputs" / "viz"
Z_DESK_DEFAULT_M = -0.00576
G2_PREGRASP_S = 0.50
G2_CLOSE_S = 0.41
G2_OPEN_S = 0.83
Q_SEED_SCAN = np.radians([-0.73, -31.61, -42.31, 0.33, 74.12, -0.32]).astype(np.float64)


def _build_blended_chain(
    waypoints_m: list[tuple[float, float, float]],
    yaws_deg: list[float],
    radii_m: list[float],
    *,
    v_max_m_s: float,
    acc_m_s2: float,
    dt_s: float = 0.04,
) -> tuple[list[tuple[float, FloatArray, float, float]], float]:
    """Sample a blended Cartesian polyline with curvature-limited trapezoidal speed profile."""
    pts = [np.asarray(p, dtype=np.float64) for p in waypoints_m]
    n_seg = len(pts) - 1
    assert n_seg >= 1 and len(yaws_deg) == len(pts) and len(radii_m) == max(0, len(pts) - 2)
    pieces: list[tuple[FloatArray, float, float]] = []

    def _add_line(p0: FloatArray, p1: FloatArray, y0: float, y1: float, vlim: float) -> None:
        dist = float(np.linalg.norm(p1 - p0))
        steps = max(2, int(math.ceil(dist / 0.004)))
        dy = wrap_angle_deg(y1 - y0)
        start_idx = 0 if not pieces else 1
        for i in range(start_idx, steps + 1):
            u = i / steps
            pieces.append(((1.0 - u) * p0 + u * p1, y0 + u * dy, vlim))

    def _add_corner(
        p_in: FloatArray,
        p_c: FloatArray,
        p_out: FloatArray,
        y_in: float,
        y_c: float,
        y_out: float,
        v_corner: float,
    ) -> None:
        arc_est = float(np.linalg.norm(p_c - p_in) + np.linalg.norm(p_out - p_c))
        steps = max(6, int(math.ceil(arc_est / 0.003)))
        dy_in = wrap_angle_deg(y_in - y_c)
        dy_out = wrap_angle_deg(y_out - y_c)
        start_idx = 0 if not pieces else 1
        for i in range(start_idx, steps + 1):
            u = i / steps
            omu = 1.0 - u
            pos = (omu * omu) * p_in + (2.0 * omu * u) * p_c + (u * u) * p_out
            yaw = y_c + (omu * omu) * dy_in + (u * u) * dy_out
            pieces.append((pos, yaw, v_corner))

    t_in_list: list[FloatArray] = []
    t_out_list: list[FloatArray] = []
    y_in_list: list[float] = []
    y_out_list: list[float] = []
    v_corner_list: list[float] = []
    for i in range(1, len(pts) - 1):
        vin = pts[i] - pts[i - 1]
        vout = pts[i + 1] - pts[i]
        din = float(np.linalg.norm(vin))
        dout = float(np.linalg.norm(vout))
        uin = vin / max(din, 1e-9)
        uout = vout / max(dout, 1e-9)
        r_eff = min(max(0.0, float(radii_m[i - 1])), 0.45 * din, 0.45 * dout)
        t_in = pts[i] - r_eff * uin
        t_out = pts[i] + r_eff * uout
        dy_in = wrap_angle_deg(yaws_deg[i] - yaws_deg[i - 1])
        dy_out = wrap_angle_deg(yaws_deg[i + 1] - yaws_deg[i])
        y_in = yaws_deg[i] - (r_eff / max(din, 1e-9)) * dy_in
        y_out = yaws_deg[i] + (r_eff / max(dout, 1e-9)) * dy_out
        cos_theta = float(np.clip(np.dot(uin, uout), -1.0, 1.0))
        theta = math.acos(cos_theta)
        sin_half = math.sin(0.5 * theta)
        if r_eff < 1e-6 or sin_half < 1e-4:
            v_corner = v_max_m_s
        else:
            rho_min = r_eff * (math.cos(0.5 * theta) ** 2) / sin_half
            v_corner = min(v_max_m_s, math.sqrt(acc_m_s2 * rho_min))
        t_in_list.append(t_in)
        t_out_list.append(t_out)
        y_in_list.append(y_in)
        y_out_list.append(y_out)
        v_corner_list.append(v_corner)

    cur_p = pts[0]
    cur_y = yaws_deg[0]
    for i in range(len(t_in_list)):
        _add_line(cur_p, t_in_list[i], cur_y, y_in_list[i], v_max_m_s)
        _add_corner(
            t_in_list[i], pts[i + 1], t_out_list[i], y_in_list[i], yaws_deg[i + 1], y_out_list[i], v_corner_list[i]
        )
        cur_p = t_out_list[i]
        cur_y = y_out_list[i]
    _add_line(cur_p, pts[-1], cur_y, yaws_deg[-1], v_max_m_s)

    m = len(pieces)
    s = np.zeros(m, dtype=np.float64)
    v_lim = np.array([p[2] for p in pieces], dtype=np.float64)
    for i in range(1, m):
        s[i] = s[i - 1] + float(np.linalg.norm(pieces[i][0] - pieces[i - 1][0]))
    total_len = float(s[-1])
    v = v_lim.copy()
    v[0] = 0.0
    v[-1] = 0.0
    for i in range(1, m):
        v[i] = min(v[i], math.sqrt(v[i - 1] * v[i - 1] + 2.0 * acc_m_s2 * (s[i] - s[i - 1])))
    for i in range(m - 2, -1, -1):
        v[i] = min(v[i], math.sqrt(v[i + 1] * v[i + 1] + 2.0 * acc_m_s2 * (s[i + 1] - s[i])))

    t_arr = np.zeros(m, dtype=np.float64)
    for i in range(1, m):
        v_avg = max(1e-3, 0.5 * (v[i] + v[i - 1]))
        t_arr[i] = t_arr[i - 1] + (s[i] - s[i - 1]) / v_avg
    total_t = float(t_arr[-1])
    pos_arr = np.stack([p[0] for p in pieces], axis=0)
    yaw_unwrap = np.zeros(m, dtype=np.float64)
    yaw_unwrap[0] = pieces[0][1]
    for i in range(1, m):
        yaw_unwrap[i] = yaw_unwrap[i - 1] + wrap_angle_deg(pieces[i][1] - pieces[i - 1][1])
    n_out = max(2, int(math.ceil(total_t / dt_s)))
    sample_ts = np.linspace(0.0, total_t, n_out + 1)
    samples: list[tuple[float, FloatArray, float, float]] = []
    for ts in sample_ts:
        idx = max(0, min(m - 2, int(np.searchsorted(t_arr, ts, side="right")) - 1))
        dt_seg = max(1e-9, float(t_arr[idx + 1] - t_arr[idx]))
        u = float(np.clip((ts - t_arr[idx]) / dt_seg, 0.0, 1.0))
        pos = (1.0 - u) * pos_arr[idx] + u * pos_arr[idx + 1]
        yaw = float((1.0 - u) * yaw_unwrap[idx] + u * yaw_unwrap[idx + 1])
        spd = float((1.0 - u) * v[idx] + u * v[idx + 1])
        samples.append((float(ts), pos, yaw, spd))
    return samples, total_len


def _draw_tier_curve_in_genesis(
    scene: Any,
    frames: list[dict[str, Any]],
    *,
    radius: float = 0.004,
) -> None:
    for i in range(1, len(frames)):
        if frames[i]["tier"] == "g2_wait":
            continue
        p0 = [v / 1000.0 for v in frames[i - 1]["tip"]]
        p1 = [v / 1000.0 for v in frames[i]["tip"]]
        if math.dist(p0, p1) < 1e-4:
            continue
        col = (0.04, 0.78, 0.90, 0.96) if frames[i]["tier"] == "empty" else (0.98, 0.45, 0.09, 0.96)
        scene.draw_debug_line(p0, p1, radius=radius, color=col)


@dataclass(frozen=True)
class PhysicsCase:
    key: str
    label: str
    cube_xy_m: tuple[float, float]
    cube_yaw_deg: float
    variant: str  # "baseline" | "plan_a" | "plan_b" | "plan_b_tiered"
    z_desk_m: float = Z_DESK_DEFAULT_M


CASES: tuple[PhysicsCase, ...] = (
    PhysicsCase("trial3_baseline", "基准门字 R=35 a=1500", (0.38843, -0.12048), -16.64, "baseline"),
    PhysicsCase("trial3_plan_a", "方案A 斜爬升 a=2500", (0.38843, -0.12048), -16.64, "plan_a"),
    PhysicsCase("trial3_plan_b", "倒U 方案B R=100 a=2500", (0.38843, -0.12048), -16.64, "plan_b"),
    PhysicsCase("trial3_plan_b_tiered", "倒U R=100 + 空400/持250", (0.38843, -0.12048), -16.64, "plan_b_tiered"),
    PhysicsCase("near_box_plan_b", "近壁倒U(300,+95) R=44", (0.300, 0.095), 15.0, "plan_b"),
)


def _quat_yaw_wxyz(yaw_deg: float) -> list[float]:
    half = 0.5 * math.radians(float(yaw_deg))
    return [math.cos(half), 0.0, 0.0, math.sin(half)]


def _tensor_vec3(val: Any) -> FloatArray:
    arr = val.detach().cpu().numpy() if hasattr(val, "detach") else np.asarray(val)
    return np.asarray(arr, dtype=np.float64).reshape(-1)[:3]


def _tensor_vec4(val: Any) -> FloatArray:
    arr = val.detach().cpu().numpy() if hasattr(val, "detach") else np.asarray(val)
    return np.asarray(arr, dtype=np.float64).reshape(-1)[:4]


def _has_contact(robot: Any, entity: Any) -> bool:
    info = robot.get_contacts(with_entity=entity)
    if not isinstance(info, dict):
        return False
    mask = info.get("valid_mask")
    if mask is not None:
        m = mask.detach().cpu().numpy() if hasattr(mask, "detach") else np.asarray(mask)
        return bool(np.any(m))
    pos = info.get("position")
    if pos is None:
        return False
    p = pos.detach().cpu().numpy() if hasattr(pos, "detach") else np.asarray(pos)
    return p.size > 0


def _compile_case_trajectory(
    case: PhysicsCase,
    spec: BoxTaskSpec,
    urdf_path: Path,
    grasp_be: Any,
    dt_s: float,
    *,
    gripper: str = DEFAULT_GRIPPER,
    camera: str = DEFAULT_CAMERA,
) -> dict[str, Any]:
    cx, cy = case.cube_xy_m
    bx, by = spec.box_center_xy_m
    z_desk = case.z_desk_m
    heights = compute_pick_place_heights_m(
        urdf_path, spec, z_desk, cube_top_z_m=z_desk + spec.cube_size_m, gripper=gripper
    )
    pos_scan = get_camera_spec(camera).scan_flange_pos_m
    pos_pre = (cx, cy, heights["z_pregrasp_m"])
    pos_grasp = (cx, cy, heights["z_grasp_m"])
    z_rel = heights["z_release_m"]
    pos_rel = (bx, by, z_rel)

    q_scan, _, _ = solve_ik_dls(grasp_be, flange_target_matrix(pos_scan, 0.0), Q_SEED_SCAN)
    q_pre, _, _, aligned_yaw = solve_symmetric_aligned_ik(grasp_be, pos_pre, case.cube_yaw_deg, q_scan)
    q_grasp, _, _ = solve_ik_dls(grasp_be, flange_target_matrix(pos_grasp, aligned_yaw), q_pre)
    j6_carry_deg = max(-35.0, min(35.0, math.degrees(float(q_grasp[5]))))
    box_yaw = math.degrees(math.atan2(by, bx)) - j6_carry_deg

    if case.variant == "baseline":
        v_e, a_e, v_l, a_l = 0.25, 1.5, 0.25, 1.5
        carry_pts = [pos_grasp, (cx, cy, z_rel), pos_rel]
        carry_yaws = [aligned_yaw, aligned_yaw, box_yaw]
        carry_rads = [0.035]
    elif case.variant == "plan_a":
        v_e, a_e, v_l, a_l = 0.25, 2.5, 0.25, 2.5
        if cy < 0.080:
            pos_cl = (cx, cy, pos_grasp[2] + 0.050)
            y_entry = 0.105
            t_e = (y_entry - cy) / (by - cy)
            pos_e = (cx + t_e * (bx - cx), y_entry, z_rel)
            yaw_e = aligned_yaw + t_e * wrap_angle_deg(box_yaw - aligned_yaw)
            carry_pts = [pos_grasp, pos_cl, pos_e, pos_rel]
            carry_yaws = [aligned_yaw, aligned_yaw, yaw_e, box_yaw]
            carry_rads = [0.020, 0.035]
        else:
            carry_pts = [pos_grasp, (cx, cy, z_rel), pos_rel]
            carry_yaws = [aligned_yaw, aligned_yaw, box_yaw]
            carry_rads = [0.035]
    elif case.variant == "plan_b":
        v_e, a_e, v_l, a_l = 0.25, 2.5, 0.25, 2.5
        r_b = max(0.035, min(0.100, 0.55 * max(0.0, 0.175 - cy)))
        carry_pts = [pos_grasp, (cx, cy, z_rel), pos_rel]
        carry_yaws = [aligned_yaw, aligned_yaw, box_yaw]
        carry_rads = [r_b]
    elif case.variant == "plan_b_tiered":
        v_e, a_e, v_l, a_l = 0.40, 4.0, 0.25, 2.5
        r_b = max(0.035, min(0.100, 0.55 * max(0.0, 0.175 - cy)))
        carry_pts = [pos_grasp, (cx, cy, z_rel), pos_rel]
        carry_yaws = [aligned_yaw, aligned_yaw, box_yaw]
        carry_rads = [r_b]
    else:
        raise ValueError(f"Unknown variant: {case.variant}")

    def _compile_seg(
        pts: list[tuple[float, float, float]],
        yaws: list[float],
        rads: list[float],
        v_max: float,
        acc: float,
        q_seed: FloatArray,
        *,
        check_carry_min_d: bool = False,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, float, float]:
        samps, arc_len = _build_blended_chain(pts, yaws, rads, v_max_m_s=v_max, acc_m_s2=acc, dt_s=0.04)
        ts_coarse: list[float] = []
        qs_coarse: list[FloatArray] = []
        ps_coarse: list[FloatArray] = []
        q_prev = q_seed.copy()
        min_d_mm = math.inf
        for ts, pos_m, yaw_deg, _ in samps:
            q_i, _, _ = solve_ik_dls(grasp_be, flange_target_matrix(pos_m, yaw_deg), q_prev)
            q_prev = q_i
            ts_coarse.append(ts)
            qs_coarse.append(q_i)
            ps_coarse.append(pos_m)
            if not check_carry_min_d or float(pos_m[2]) >= pos_grasp[2] + 0.015:
                d_mm = float(grasp_be.check(q_i, stage="compile").min_distance_m) * 1000.0
                min_d_mm = min(min_d_mm, d_mm)
        t_c = np.asarray(ts_coarse, dtype=np.float64)
        q_c = np.stack(qs_coarse, axis=0)
        p_c = np.stack(ps_coarse, axis=0)
        dur = float(t_c[-1])
        n_ticks = max(2, int(math.ceil(dur / dt_s)))
        t_fine = np.linspace(0.0, dur, n_ticks + 1)
        q_fine = np.column_stack([np.interp(t_fine, t_c, q_c[:, j]) for j in range(6)])
        p_fine = np.column_stack([np.interp(t_fine, t_c, p_c[:, k]) for k in range(3)])
        qd_fine = np.gradient(q_fine, dt_s, axis=0)
        qd_fine[0] = 0.0
        qd_fine[-1] = 0.0
        return t_fine, q_fine, qd_fine, p_fine, arc_len, min_d_mm

    s_pre = _compile_seg([pos_scan, pos_pre], [0.0, aligned_yaw], [], v_e, a_e, q_scan)
    s_desc = _compile_seg([pos_pre, pos_grasp], [aligned_yaw, aligned_yaw], [], v_l, a_l, s_pre[1][-1])
    s_carry = _compile_seg(carry_pts, carry_yaws, carry_rads, v_l, a_l, s_desc[1][-1], check_carry_min_d=True)
    s_ret = _compile_seg([pos_rel, pos_scan], [box_yaw, 0.0], [], v_e, a_e, s_carry[1][-1])

    tip_below = heights["tip_below_cube_m"]
    debug_frames: list[dict[str, Any]] = []
    for tier, seg in (("empty", s_pre), ("loaded", s_desc), ("loaded", s_carry), ("empty", s_ret)):
        for p in seg[3][::8]:
            debug_frames.append({"tier": tier, "tip": [p[0] * 1000.0, p[1] * 1000.0, (p[2] - tip_below) * 1000.0]})

    mj_arm_s = float(s_pre[0][-1] + s_desc[0][-1] + s_carry[0][-1] + s_ret[0][-1])
    mj_g2_s = G2_PREGRASP_S + G2_CLOSE_S + G2_OPEN_S
    return {
        "q_scan": q_scan,
        "aligned_yaw_deg": aligned_yaw,
        "box_yaw_deg": box_yaw,
        "carry_radii_mm": [round(r * 1000.0, 1) for r in carry_rads],
        "segs": {"scan->pregrasp": s_pre, "pregrasp->grasp": s_desc, "carry": s_carry, "release->scan": s_ret},
        "debug_frames": debug_frames,
        "mujoco": {
            "total_s": round(mj_arm_s + mj_g2_s, 3),
            "arm_s": round(mj_arm_s, 3),
            "g2_s": round(mj_g2_s, 3),
            "total_path_mm": round((s_pre[4] + s_desc[4] + s_carry[4] + s_ret[4]) * 1000.0, 1),
            "carry_path_mm": round(s_carry[4] * 1000.0, 1),
            "min_dist_carry_mm": round(s_carry[5], 2),
        },
        "speeds": {
            "empty_mm_s": round(v_e * 1000),
            "loaded_mm_s": round(v_l * 1000),
            "acc_empty": round(a_e * 1000),
            "acc_loaded": round(a_l * 1000),
        },
    }


def _overlay_lines(img_rgb: NDArray[np.uint8], lines: list[tuple[str, tuple[int, int, int]]]) -> NDArray[np.uint8]:
    out = img_rgb.copy()
    cv2.rectangle(out, (10, 10), (500, 18 + 24 * len(lines)), (18, 22, 30), -1)
    cv2.rectangle(out, (10, 10), (500, 18 + 24 * len(lines)), (85, 95, 115), 1)
    y = 31
    for text, col in lines:
        cv2.putText(out, text, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, col, 1, cv2.LINE_AA)
        y += 24
    return out


def run_closed_loop(
    out_dir: Path,
    *,
    show_viewer: bool = False,
    gripper: str = DEFAULT_GRIPPER,
    camera: str = DEFAULT_CAMERA,
) -> dict[str, Any]:
    import genesis as gs

    grip_spec = get_gripper_spec(gripper)
    out_dir.mkdir(parents=True, exist_ok=True)
    config = load_robot_config("xarm6", gripper=grip_spec.name, task="packaging")
    spec = BoxTaskSpec.from_packaging_yaml()
    urdf_path = compose_calibrated_urdf(DEFAULT_EXPECTED_SN, gripper=grip_spec.name, camera=camera)
    dt_s = 1.0 / float(config.simulation.rate_hz)
    substeps = int(config.simulation.substeps)
    if grip_spec.name == "gripper_g2":
        validate_g2_contact_substeps(dt=dt_s, substeps=substeps)
    else:
        validate_robotiq_contact_substeps(dt=dt_s, substeps=substeps, variant=grip_spec.name)
    constraint_timeconst = max(float(config.simulation.constraint_time_constant_s), 2.0 * dt_s / substeps)

    if not getattr(gs, "_initialized", False):
        try:
            gs.init(backend=gs.gpu, logging_level="warning")
        except Exception:
            gs.init(backend=gs.cpu, logging_level="warning")

    z_desk = Z_DESK_DEFAULT_M
    scene = gs.Scene(
        show_viewer=False,
        sim_options=gs.options.SimOptions(dt=dt_s, substeps=substeps),
        rigid_options=make_rigid_options(
            gs,
            constraint_solver=config.simulation.constraint_solver,
            friction_cone=config.simulation.friction_cone,
            contact_resolution=config.simulation.contact_resolution,
            enable_collision=True,
            enable_joint_limit=True,
            iterations=int(config.simulation.solver_iterations),
            noslip_iterations=int(config.simulation.noslip_iterations),
            constraint_timeconst=float(constraint_timeconst),
            use_gjk_collision=config.simulation.use_gjk_collision,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.45, -0.85, 0.76),
            camera_lookat=(0.28, 0.08, 0.24),
            camera_fov=38,
            refresh_rate=60,
        ),
        vis_options=gs.options.VisOptions(show_world_frame=False, plane_reflection=False),
    )

    scene.add_entity(
        gs.morphs.Box(size=(1.1, 1.1, 0.040), pos=(0.32, 0.08, z_desk - 0.020), fixed=True),
        material=gs.materials.Rigid(friction=0.9),
        surface=color_rough(TABLE_TOP_COLOR),
    )

    bx, by = spec.box_center_xy_m
    ox, oy, oz = spec.box_outer_size_m
    t_w = spec.box_wall_thickness_m
    fh = spec.box_floor_top_z_m
    iz0 = z_desk + fh
    box_entities = []
    for sz, pos in (
        ((ox, oy, fh), (bx, by, z_desk + fh / 2.0)),
        ((ox, t_w, oz), (bx, by - oy / 2.0 + t_w / 2.0, iz0 + oz / 2.0)),
        ((ox, t_w, oz), (bx, by + oy / 2.0 - t_w / 2.0, iz0 + oz / 2.0)),
        ((t_w, oy - 2.0 * t_w, oz), (bx - ox / 2.0 + t_w / 2.0, by, iz0 + oz / 2.0)),
        ((t_w, oy - 2.0 * t_w, oz), (bx + ox / 2.0 - t_w / 2.0, by, iz0 + oz / 2.0)),
    ):
        ent = scene.add_entity(
            gs.morphs.Box(size=sz, pos=pos, fixed=True),
            material=gs.materials.Rigid(friction=CARDBOARD_FRICTION),
            surface=color_rough(CARDBOARD_COLOR),
        )
        box_entities.append(ent)

    with glb_pbr_surfaces():
        robot = scene.add_entity(
            gs.morphs.URDF(file=str(urdf_path), pos=(0.0, 0.0, 0.0), euler=(0.0, 0.0, 0.0), fixed=True),
            surface=glb_view_surface(),
        )

    cube = scene.add_entity(
        gs.morphs.Box(
            size=(spec.cube_size_m, spec.cube_size_m, spec.cube_size_m),
            pos=(0.38843, -0.12048, z_desk + spec.cube_size_m * 0.5),
            fixed=False,
        ),
        surface=color_rough(BLOCK_COLOR),
    )

    apply_collision_geometry_filters(robot, config.gripper.excluded_geometry_pairs)
    left_finger = robot.get_link(grip_spec.left_finger_link)
    right_finger = robot.get_link(grip_spec.right_finger_link)
    link6 = robot.get_link("link6")
    left_sensor = add_contact_force_sensor(scene, left_finger, keep_entities=(cube,), gs_module=gs)
    right_sensor = add_contact_force_sensor(scene, right_finger, keep_entities=(cube,), gs_module=gs)

    # Only register offscreen capture cameras in headless mode; otherwise Genesis
    # promotes the first 4:3 camera to pyrender's main_camera_node and freezes
    # aspect_ratio=1.3333, stretching wide/maximized interactive windows.
    cam_iso = None
    cam_side = None
    if not show_viewer:
        cam_iso = scene.add_camera(
            res=(720, 540), pos=(1.35, -0.78, 0.72), lookat=(0.28, 0.08, 0.25), fov=42, debug=True
        )
        cam_side = scene.add_camera(
            res=(720, 540), pos=(1.42, 0.08, 0.28), lookat=(0.28, 0.08, 0.24), fov=40, debug=True
        )

    scene.build(n_envs=1)
    if grip_spec.name == "gripper_g2":
        configure_g2_mimic_constraints(robot)
    else:
        configure_robotiq_mimic_constraints(robot, grip_spec.name)

    arm_dof_idx = [robot.get_joint(n).dofs_idx_local[0] for n in JOINT_NAMES_6]
    open_drive = grip_spec.gap_m_to_sim_drive(0.084)

    JointServoDrive.configure_entity(robot, arm_dof_idx, robot_params=config)
    left_finger.set_friction(float(FINGER_FRICTION_MU))
    right_finger.set_friction(float(FINGER_FRICTION_MU))
    if grip_spec.name == "gripper_g2":
        _, grip_dof_idx = configure_g2_drive(
            robot, damping=config.gripper.damping, frictionloss=config.gripper.frictionloss
        )
    else:
        _, grip_dof_idx = configure_robotiq_drive(
            robot, grip_spec.name, damping=config.gripper.damping, frictionloss=config.gripper.frictionloss
        )
    grip_mults = gripper_dof_multipliers(get_robot_params("xarm6", gripper=grip_spec.name).gripper)
    cube.set_friction(float(OBJ_FRICTION))
    cube.set_links_mass(torch.tensor([spec.cube_mass_kg], device=gs.device, dtype=gs.tc_float))

    g2: Any = (
        G2GenesisController(robot, left_finger, right_finger, initial_position_mm=84.0, axis_link=link6)
        if grip_spec.name == "gripper_g2"
        else RobotiqGenesisController(
            robot, left_finger, right_finger, variant=grip_spec.name, initial_position_mm=84.0, axis_link=link6
        )
    )
    arm_servo = JointServoDrive.from_robot_params(config, enable_delay=False, enable_integral=True)

    grasp_be = build_collision_backend(
        urdf_path,
        z_desk_m=z_desk,
        box_spec=spec,
        include_box=True,
        gripper_drive_rad=grip_spec.gap_m_to_sim_drive(spec.cube_size_m),
        gripper=grip_spec.name,
    )

    def _reset_world(q_scan: FloatArray, cube_xy: tuple[float, float], cube_yaw_deg: float) -> None:
        q_arm_t = torch.tensor(q_scan, device=gs.device, dtype=gs.tc_float)
        robot.set_dofs_position(q_arm_t, arm_dof_idx)
        q_grip_t = torch.tensor([open_drive * m for m in grip_mults], device=gs.device, dtype=gs.tc_float)
        robot.set_dofs_position(q_grip_t, grip_dof_idx)
        robot.zero_all_dofs_velocity()
        reset_arm_servo(arm_servo, q_arm_t.unsqueeze(0))
        g2.reset(84.0)
        reset_scene_sensors(scene)
        cube.set_pos(
            torch.tensor(
                [[cube_xy[0], cube_xy[1], z_desk + spec.cube_size_m * 0.5]], device=gs.device, dtype=gs.tc_float
            )
        )
        cube.set_quat(torch.tensor([_quat_yaw_wxyz(cube_yaw_deg)], device=gs.device, dtype=gs.tc_float))
        cube.zero_all_dofs_velocity()
        for _ in range(50):
            step_arm_servo(robot, arm_dof_idx, q_arm_t.unsqueeze(0), dt_s=dt_s, arm_servo=arm_servo)
            g2.apply(dt_s)
            scene.step()

    def _arm_settle(q_target: FloatArray, cap_s: float = 0.5) -> float:
        q_t = torch.tensor(q_target, device=gs.device, dtype=gs.tc_float).unsqueeze(0)
        zero_qd = np.zeros(6, dtype=np.float64)
        steps = 0
        max_steps = int(round(cap_s / dt_s))
        for _ in range(max_steps):
            step_arm_servo(robot, arm_dof_idx, q_t, dt_s=dt_s, arm_servo=arm_servo, target_qd=zero_qd)
            g2.apply(dt_s)
            scene.step()
            steps += 1
            q_now = robot.get_dofs_position(arm_dof_idx).detach().cpu().numpy().reshape(-1)
            qd_now = robot.get_dofs_velocity(arm_dof_idx).detach().cpu().numpy().reshape(-1)
            if float(np.max(np.abs(q_now - q_target))) < 0.005 and float(np.max(np.abs(qd_now))) < 0.05:
                break
        return steps * dt_s

    video_frames: list[NDArray[np.uint8]] = []
    overview_img: NDArray[np.uint8] | None = None
    results: list[dict[str, Any]] = []

    cases_to_run = [c for c in CASES if c.key == "trial3_plan_b_tiered"] if show_viewer else list(CASES)

    def _execute_case(case: PhysicsCase) -> dict[str, Any]:
        nonlocal overview_img
        compiled = _compile_case_trajectory(
            case, spec, urdf_path, grasp_be, dt_s, gripper=grip_spec.name, camera=camera
        )
        _reset_world(compiled["q_scan"], case.cube_xy_m, case.cube_yaw_deg)

        record_video = case.key == "trial3_plan_b_tiered"
        if record_video:
            scene.draw_debug_box(
                ((0.125, 0.173, iz0), (0.475, 0.177, iz0 + oz)),
                color=(0.95, 0.22, 0.22, 0.92),
                wireframe=True,
                wireframe_radius=0.003,
            )
            _draw_tier_curve_in_genesis(scene, compiled["debug_frames"], radius=0.005)
            if show_viewer:
                prime_visual_states(scene)
                start_deferred_viewer(scene)

        tick = 0
        sim_t = 0.0
        arm_t = 0.0
        g2_t = 0.0
        box_contact_steps = 0
        carry_ee_errs: list[float] = []
        carry_slips: list[float] = []
        carry_forces: list[float] = []
        p_rel_0: FloatArray | None = None
        carry_mid_captured = False

        def _capture_if_needed(phase_label: str) -> None:
            nonlocal overview_img
            if not record_video or show_viewer or cam_iso is None or cam_side is None or (tick % 10 != 0):
                return
            ri = cam_iso.render(rgb=True)[0]
            rs = cam_side.render(rgb=True)[0]
            gap_now = g2.gap_mm()
            ri = _overlay_lines(
                ri,
                [
                    (f"Genesis Closed-Loop Physics | {case.label}", (235, 240, 248)),
                    (f"t={sim_t:.2f}s | {phase_label} | G2={gap_now:.1f}mm", (52, 220, 240)),
                ],
            )
            rs = _overlay_lines(
                rs,
                [
                    ("Side (Y-Z) - Double-Sided GLB + Rigid Contact", (235, 240, 248)),
                    ("Cyan=Empty 400/4000 | Orange=Loaded 250/2500", (255, 160, 65)),
                ],
            )
            comp = np.concatenate([ri, rs], axis=1)
            video_frames.append(comp)
            if phase_label == "carry" and overview_img is None and carry_mid_captured:
                overview_img = comp

        def _run_seg(seg_name: str, *, track_carry: bool = False) -> float:
            nonlocal tick, sim_t, arm_t, box_contact_steps, carry_mid_captured
            t_f, q_f, qd_f, p_f, _, _ = compiled["segs"][seg_name]
            t_start = sim_t
            n_s = len(t_f)
            for i in range(n_s):
                q_t = torch.tensor(q_f[i], device=gs.device, dtype=gs.tc_float).unsqueeze(0)
                step_arm_servo(robot, arm_dof_idx, q_t, dt_s=dt_s, arm_servo=arm_servo, target_qd=qd_f[i])
                g2.apply(dt_s)
                scene.step()
                tick += 1
                sim_t += dt_s
                if track_carry:
                    if i >= n_s // 2:
                        carry_mid_captured = True
                    l6_p = _tensor_vec3(link6.get_pos())
                    l6_r = quat_wxyz_to_rotation(_tensor_vec4(link6.get_quat()))
                    c_p = _tensor_vec3(cube.get_pos())
                    carry_ee_errs.append(float(np.linalg.norm(l6_p - p_f[i])) * 1000.0)
                    if p_rel_0 is not None:
                        p_rel = l6_r.T @ (c_p - l6_p)
                        carry_slips.append(float(np.linalg.norm(p_rel - p_rel_0)) * 1000.0)
                    fl = float(np.linalg.norm(_tensor_vec3(left_sensor.read())))
                    fr = float(np.linalg.norm(_tensor_vec3(right_sensor.read())))
                    carry_forces.append(0.5 * (fl + fr))
                    for panel in box_entities:
                        if _has_contact(robot, panel):
                            box_contact_steps += 1
                            break
                if show_viewer and record_video and (tick % 4 == 0):
                    scene.visualizer.update()
                _capture_if_needed(seg_name)
            settle_s = _arm_settle(q_f[-1])
            sim_t += settle_s
            dur = sim_t - t_start
            arm_t += dur
            return dur

        def _wait_g2(cmd_mm: float, speed_pct: float, force_pct: float, mode: str, cap_s: float = 1.5) -> float:
            nonlocal tick, sim_t, g2_t
            g2.command(cmd_mm, speed_percent=speed_pct, force_percent=force_pct)
            max_steps = int(round(cap_s / dt_s))
            hist: list[float] = []
            stable = 0
            steps = 0
            q_hold = robot.get_dofs_position(arm_dof_idx).detach().clone().reshape(1, 6)
            zero_qd = np.zeros(6, dtype=np.float64)
            for _ in range(max_steps):
                step_arm_servo(robot, arm_dof_idx, q_hold, dt_s=dt_s, arm_servo=arm_servo, target_qd=zero_qd)
                g2.apply(dt_s)
                scene.step()
                tick += 1
                sim_t += dt_s
                steps += 1
                gap = g2.gap_mm()
                hist.append(gap)
                if mode == "pregrasp":
                    stable = stable + 1 if abs(gap - cmd_mm) < 1.5 else 0
                    if stable >= 20:
                        break
                elif mode == "close":
                    if len(hist) > 30 and steps >= 63 and abs(gap - hist[-31]) < 0.25:
                        break
                elif mode == "open":
                    if gap >= 82.0:
                        break
                if show_viewer and record_video and (tick % 4 == 0):
                    scene.visualizer.update()
                _capture_if_needed(f"g2_{mode}")
            dur = steps * dt_s
            g2_t += dur
            return dur

        t_pre = _run_seg("scan->pregrasp")
        g2_pre_s = _wait_g2(55.0, 50.0, 30.0, "pregrasp")
        t_desc = _run_seg("pregrasp->grasp")
        g2_close_s = _wait_g2(22.0, 50.0, 35.0, "close")
        hold_gap_mm = g2.gap_mm()
        l6_p0 = _tensor_vec3(link6.get_pos())
        l6_r0 = quat_wxyz_to_rotation(_tensor_vec4(link6.get_quat()))
        p_rel_0 = l6_r0.T @ (_tensor_vec3(cube.get_pos()) - l6_p0)

        t_carry = _run_seg("carry", track_carry=True)
        g2_open_s = _wait_g2(84.0, 50.0, 30.0, "open")
        t_ret = _run_seg("release->scan")

        # Settle cube after drop
        q_end = torch.tensor(compiled["q_scan"], device=gs.device, dtype=gs.tc_float).unsqueeze(0)
        for _ in range(125):
            step_arm_servo(robot, arm_dof_idx, q_end, dt_s=dt_s, arm_servo=arm_servo)
            g2.apply(dt_s)
            scene.step()
            tick += 1
            sim_t += dt_s
            _capture_if_needed("settle")
            if float(np.linalg.norm(_tensor_vec3(cube.get_vel()))) < 0.02:
                break

        c_final = _tensor_vec3(cube.get_pos())
        in_box = (
            abs(float(c_final[0]) - bx) < 0.130
            and abs(float(c_final[1]) - by) < 0.080
            and z_desk <= float(c_final[2]) <= z_desk + 0.045
        )

        rec = {
            "key": case.key,
            "label": case.label,
            "carry_radii_mm": compiled["carry_radii_mm"],
            "speeds": compiled["speeds"],
            "mujoco": compiled["mujoco"],
            "genesis_physics": {
                "total_s": round(arm_t + g2_t, 3),
                "arm_s": round(arm_t, 3),
                "g2_s": round(g2_t, 3),
                "g2_pregrasp_s": round(g2_pre_s, 3),
                "g2_close_s": round(g2_close_s, 3),
                "g2_open_s": round(g2_open_s, 3),
                "seg_s": {
                    "scan->pregrasp": round(t_pre, 3),
                    "pregrasp->grasp": round(t_desc, 3),
                    "carry": round(t_carry, 3),
                    "release->scan": round(t_ret, 3),
                },
                "hold_gap_mm": round(hold_gap_mm, 2),
                "mean_ee_err_mm": round(float(np.mean(carry_ee_errs)), 2) if carry_ee_errs else 0.0,
                "max_ee_err_mm": round(float(np.max(carry_ee_errs)), 2) if carry_ee_errs else 0.0,
                "max_cube_slip_mm": round(float(np.max(carry_slips)), 2) if carry_slips else 0.0,
                "mean_grip_force_n": round(float(np.mean(carry_forces)), 2) if carry_forces else 0.0,
                "min_grip_force_n": round(float(np.min(carry_forces)), 2) if carry_forces else 0.0,
                "max_grip_force_n": round(float(np.max(carry_forces)), 2) if carry_forces else 0.0,
                "box_wall_contact_steps": int(box_contact_steps),
                "final_cube_mm": [round(float(v) * 1000.0, 1) for v in c_final],
                "in_box": bool(in_box),
            },
        }
        mj = rec["mujoco"]
        gp = rec["genesis_physics"]
        print(
            f"[{case.key:20s}] MJ={mj['total_s']:.2f}s (arm {mj['arm_s']:.2f}+g2 {mj['g2_s']:.2f}) | "
            f"GS={gp['total_s']:.2f}s (arm {gp['arm_s']:.2f}+g2 {gp['g2_s']:.2f}) | "
            f"eeErr={gp['max_ee_err_mm']:.2f}mm slip={gp['max_cube_slip_mm']:.2f}mm "
            f"F={gp['mean_grip_force_n']:.1f}N boxHit={gp['box_wall_contact_steps']} inBox={gp['in_box']}"
        )
        return rec

    for case in cases_to_run:
        results.append(_execute_case(case))

    if show_viewer:
        print("[VIEWER] Simulation complete. Close Genesis window to exit.")
        try:
            while scene.viewer.is_alive():
                scene.visualizer.update()
                time.sleep(0.02)
        except KeyboardInterrupt:
            pass
    else:
        if overview_img is not None:
            imageio.imwrite(out_dir / "genesis_physics_compare.png", overview_img)
            print(f"[SAVED] {out_dir / 'genesis_physics_compare.png'}")
        if video_frames:
            imageio.mimsave(out_dir / "genesis_physics_arch_tiered.mp4", video_frames, fps=25, macro_block_size=1)
            print(f"[SAVED] {out_dir / 'genesis_physics_arch_tiered.mp4'}")

    payload = {
        "physics_config": {
            "dt_s": dt_s,
            "substeps": substeps,
            "solver": config.simulation.constraint_solver,
            "iterations": int(config.simulation.solver_iterations),
            "cube_mass_kg": spec.cube_mass_kg,
            "cube_friction": float(OBJ_FRICTION),
            "finger_friction": float(FINGER_FRICTION_MU),
            "cardboard_friction": float(CARDBOARD_FRICTION),
            "real_trial3_total_s": 8.51,
            "real_trial3_g2_s": 1.746,
        },
        "cases": results,
    }
    out_json = out_dir / "physics_vs_mujoco.json"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SAVED] {out_json}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--gripper", choices=SUPPORTED_GRIPPERS, default=DEFAULT_GRIPPER)
    parser.add_argument("--camera", choices=SUPPORTED_CAMERAS, default=DEFAULT_CAMERA)
    parser.add_argument("--viewer", action="store_true")
    args = parser.parse_args()
    run_closed_loop(args.out_dir, show_viewer=bool(args.viewer), gripper=str(args.gripper), camera=str(args.camera))


if __name__ == "__main__":
    main()
