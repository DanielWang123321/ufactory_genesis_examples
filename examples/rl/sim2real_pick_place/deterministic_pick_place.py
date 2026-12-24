#!/usr/bin/env python3
"""Stage A deterministic D435 pick-and-place into the fixed packaging box (300x200x150 mm).

Safety defaults:
- Default mode is ``--mode dry-run`` (strictly read-only: no motion, no enables, no parameter writes).
- ``--mode air-test`` and ``--mode live`` require explicit ``--confirm-motion``.
- Never calls ``clean_error`` or ``clean_warn``.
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
import numpy as np
from numpy.typing import NDArray
from ufactory.grippers.g2 import gripper_g2_gap_m_to_sim_drive
from ufactory.hardware.cameras import RealSenseCamera
from ufactory.hardware.xarm import (
    MODE_POSITION,
    REPORT_STATE_STOPPING,
    assert_no_controller_error,
    disable_modbus_baud_autocheck,
    prepare_arm_for_motion,
    verify_controller_robot,
)
from ufactory.kinematics.tcp_offset import read_tcp_offset

from examples.rl.sim2real_pick_place.box_geometry import (
    COMBINED_TOOL_COM_MM,
    COMBINED_TOOL_LOAD_KG,
    DEFAULT_CAMERA_SN,
    DEFAULT_DESK_Z_M,
    DEFAULT_EMPTY_ACC_MM_S2,
    DEFAULT_EMPTY_SPEED_MM_S,
    DEFAULT_EXPECTED_SN,
    DEFAULT_IP,
    DEFAULT_MOVEJ_SPEED_RAD_S,
    DEFAULT_MOVEL_ACC_MM_S2,
    DEFAULT_MOVEL_SPEED_MM_S,
    DEFAULT_PREGRASP_ABOVE_CUBE_M,
    G2_DEFAULT_SPEED_MM_S,
    G2_STATUS_CAUGHT,
    G2_STATUS_STOPPED,
    MAX_ABS_J6_DEG,
    MIN_COLLISION_CLEARANCE_M,
    RECOMMENDED_COLLISION_SENSITIVITY,
    SCAN_FLANGE_POS_M,
    SPAWN_X_RANGE_M,
    SPAWN_Y_RANGE_M,
    BoxTaskSpec,
    SegmentPreflight,
    adaptive_arch_blend_radius_m,
    build_collision_backend,
    check_blended_corner_clearance,
    check_cartesian_segment_clearance,
    check_segment_clearance,
    clamp_blend_radius_m,
    compose_calibrated_urdf,
    compute_pick_place_heights_m,
    flange_pose_matrix,
    flange_target_matrix,
    flange_to_controller_tcp_mm_rad,
    resolve_d435_color_extrinsic,
    solve_ik_dls,
    solve_symmetric_aligned_ik,
    validate_ik_solution,
    verify_live_d435_calibration,
)
from examples.rl.sim2real_pick_place.perception import CubeDetection, CubePerceptionConfig, TabletopCubePerceptor

FloatArray = NDArray[np.float64]

EMPTY_SPAWN_REASONS: frozenset[str] = frozenset({"no red cube candidate found", "no red cube in spawn ROI"})


@dataclass(frozen=True)
class TrialPlan:
    q_scan: FloatArray
    q_pregrasp: FloatArray
    q_grasp: FloatArray
    q_lift: FloatArray
    q_release: FloatArray
    pos_scan: tuple[float, float, float]
    pos_pregrasp: tuple[float, float, float]
    pos_grasp: tuple[float, float, float]
    pos_lift: tuple[float, float, float]
    pos_release: tuple[float, float, float]
    aligned_yaw_deg: float
    box_yaw_deg: float
    blend_radius_m: float
    heights_m: dict[str, float]
    preflight: tuple[SegmentPreflight, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "aligned_yaw_deg": round(self.aligned_yaw_deg, 2),
            "box_yaw_deg": round(self.box_yaw_deg, 2),
            "blend_radius_mm": round(self.blend_radius_m * 1000.0, 2),
            "carry_delta_j6_deg": round(abs(math.degrees(float(self.q_release[5] - self.q_lift[5]))), 2),
            "heights_mm": {k: round(v * 1000.0, 2) for k, v in self.heights_m.items()},
            "pos_mm": {
                "scan": [round(v * 1000.0, 2) for v in self.pos_scan],
                "pregrasp": [round(v * 1000.0, 2) for v in self.pos_pregrasp],
                "grasp": [round(v * 1000.0, 2) for v in self.pos_grasp],
                "lift": [round(v * 1000.0, 2) for v in self.pos_lift],
                "release": [round(v * 1000.0, 2) for v in self.pos_release],
            },
            "q_deg": {
                "scan": np.round(np.degrees(self.q_scan), 2).tolist(),
                "pregrasp": np.round(np.degrees(self.q_pregrasp), 2).tolist(),
                "grasp": np.round(np.degrees(self.q_grasp), 2).tolist(),
                "lift": np.round(np.degrees(self.q_lift), 2).tolist(),
                "release": np.round(np.degrees(self.q_release), 2).tolist(),
            },
            "preflight": [p.to_dict() for p in self.preflight],
        }


def plan_pick_place_trial(
    backend: Any,
    urdf_path: Path,
    box_spec: BoxTaskSpec,
    q_start: FloatArray,
    cube_det: CubeDetection,
    *,
    air_test_offset_m: float = 0.0,
    grasp_tip_clearance_m: float = 0.005,
    pregrasp_above_cube_m: float = DEFAULT_PREGRASP_ABOVE_CUBE_M,
    blend_radius_m: float | None = None,
    min_clearance_m: float = MIN_COLLISION_CLEARANCE_M,
) -> TrialPlan:
    """Plan and MuJoCo-preflight MoveJ entry, MoveL segments, and lift corner blend."""
    if not cube_det.valid:
        raise RuntimeError(f"Cannot plan with invalid detection: {cube_det.reason}")
    assert cube_det.cube_center_base_m is not None
    assert cube_det.cube_top_z_m is not None
    assert cube_det.cube_yaw_deg is not None
    assert cube_det.z_desk_m is not None

    cx, cy, _ = cube_det.cube_center_base_m
    if not (SPAWN_X_RANGE_M[0] <= cx <= SPAWN_X_RANGE_M[1] and SPAWN_Y_RANGE_M[0] <= cy <= SPAWN_Y_RANGE_M[1]):
        raise RuntimeError(
            f"Detected cube XY ({cx * 1000:.1f}, {cy * 1000:.1f}) mm is outside safe spawn zone "
            f"X=[{SPAWN_X_RANGE_M[0] * 1000:.0f}, {SPAWN_X_RANGE_M[1] * 1000:.0f}] mm, "
            f"Y=[{SPAWN_Y_RANGE_M[0] * 1000:.0f}, {SPAWN_Y_RANGE_M[1] * 1000:.0f}] mm"
        )
    z_desk = cube_det.z_desk_m
    heights = compute_pick_place_heights_m(
        urdf_path,
        box_spec,
        z_desk,
        cube_top_z_m=cube_det.cube_top_z_m,
        grasp_tip_clearance_m=grasp_tip_clearance_m,
        pregrasp_above_cube_m=pregrasp_above_cube_m,
        air_test_offset_m=air_test_offset_m,
    )

    pos_scan = SCAN_FLANGE_POS_M
    pos_pregrasp = (cx, cy, heights["z_pregrasp_m"])
    pos_grasp = (cx, cy, heights["z_grasp_m"])
    pos_lift = (cx, cy, heights["z_transit_m"])
    bx, by = box_spec.box_center_xy_m
    pos_release = (bx, by, heights["z_release_m"])

    q_scan, pe_s, re_s = solve_ik_dls(
        backend,
        flange_target_matrix(pos_scan, 0.0),
        q_start,
        max_abs_j6_deg=MAX_ABS_J6_DEG,
    )
    q_scan = validate_ik_solution(q_scan, pe_s, re_s, label="SCAN")

    q_pregrasp, _, _, aligned_yaw = solve_symmetric_aligned_ik(
        backend,
        pos_pregrasp,
        cube_det.cube_yaw_deg,
        q_scan,
    )
    q_grasp, pe_g, re_g = solve_ik_dls(
        backend,
        flange_target_matrix(pos_grasp, aligned_yaw),
        q_pregrasp,
        max_abs_j6_deg=MAX_ABS_J6_DEG + 2.0,
    )
    q_grasp = validate_ik_solution(q_grasp, pe_g, re_g, label="GRASP")

    q_lift, pe_l, re_l = solve_ik_dls(
        backend,
        flange_target_matrix(pos_lift, aligned_yaw),
        q_grasp,
        max_abs_j6_deg=MAX_ABS_J6_DEG + 2.0,
    )
    q_lift = validate_ik_solution(q_lift, pe_l, re_l, label="LIFT")

    # Preserve J6 across the carry segment (bounded within ±35 deg) to avoid redundant wrist rotation.
    j6_carry_deg = max(-35.0, min(35.0, math.degrees(float(q_lift[5]))))
    box_yaw_deg = math.degrees(math.atan2(by, bx)) - j6_carry_deg

    q_release, pe_r, re_r = solve_ik_dls(
        backend,
        flange_target_matrix(pos_release, box_yaw_deg),
        q_lift,
        max_abs_j6_deg=MAX_ABS_J6_DEG + 2.0,
    )
    q_release = validate_ik_solution(q_release, pe_r, re_r, label="RELEASE")

    # Validate desk-approaching segments using the lowest fingertip position (cube gap)
    # and also check actual open (84 mm) / pregrasp (55 mm) widths against real box walls.
    grasp_backend = build_collision_backend(
        urdf_path,
        z_desk_m=z_desk,
        box_spec=box_spec,
        include_box=True,
        gripper_drive_rad=gripper_g2_gap_m_to_sim_drive(box_spec.cube_size_m),
    )
    pregrasp_backend = build_collision_backend(
        urdf_path,
        z_desk_m=z_desk,
        box_spec=box_spec,
        include_box=True,
        gripper_drive_rad=gripper_g2_gap_m_to_sim_drive(0.055),
    )
    resolved_blend_m = (
        clamp_blend_radius_m(pos_grasp, pos_lift, pos_release, adaptive_arch_blend_radius_m(cy, box_spec))
        if blend_radius_m is None
        else float(blend_radius_m)
    )
    grasp_min_clearance_m = min(min_clearance_m, max(0.0025, grasp_tip_clearance_m + air_test_offset_m - 0.001))
    scan_pregrasp_low = check_cartesian_segment_clearance(
        grasp_backend,
        pos_scan,
        0.0,
        pos_pregrasp,
        aligned_yaw,
        q_scan,
        label="scan->pregrasp",
        min_clearance_m=min_clearance_m,
    )
    scan_pregrasp_open = check_cartesian_segment_clearance(
        backend,
        pos_scan,
        0.0,
        pos_pregrasp,
        aligned_yaw,
        q_scan,
        label="scan->pregrasp",
        min_clearance_m=min_clearance_m,
    )
    scan_pregrasp_res = (
        scan_pregrasp_open if scan_pregrasp_open.min_dist_mm < scan_pregrasp_low.min_dist_mm else scan_pregrasp_low
    )
    pregrasp_grasp_low = check_cartesian_segment_clearance(
        grasp_backend,
        pos_pregrasp,
        aligned_yaw,
        pos_grasp,
        aligned_yaw,
        q_pregrasp,
        label="pregrasp->grasp",
        min_clearance_m=grasp_min_clearance_m,
    )
    pregrasp_grasp_actual = check_cartesian_segment_clearance(
        pregrasp_backend,
        pos_pregrasp,
        aligned_yaw,
        pos_grasp,
        aligned_yaw,
        q_pregrasp,
        label="pregrasp->grasp",
        min_clearance_m=grasp_min_clearance_m,
    )
    pregrasp_grasp_res = (
        pregrasp_grasp_actual
        if pregrasp_grasp_actual.min_dist_mm < pregrasp_grasp_low.min_dist_mm
        else pregrasp_grasp_low
    )
    release_open84 = backend.check(q_release, stage="release_open84")
    if (
        not math.isfinite(release_open84.min_distance_m)
        or release_open84.colliding
        or release_open84.min_distance_m < min_clearance_m
    ):
        raise RuntimeError(
            f"Release open-84mm pose failed collision preflight: "
            f"{release_open84.min_distance_m * 1000:.1f} mm < {min_clearance_m * 1000:.1f} mm "
            f"({release_open84.link_a}<->{release_open84.link_b}, env={release_open84.environment})"
        )
    preflight = (
        check_segment_clearance(backend, q_start, q_scan, label="start->scan", min_clearance_m=min_clearance_m),
        scan_pregrasp_res,
        pregrasp_grasp_res,
        check_cartesian_segment_clearance(
            grasp_backend,
            pos_grasp,
            aligned_yaw,
            pos_lift,
            aligned_yaw,
            q_grasp,
            label="grasp->lift",
            min_clearance_m=grasp_min_clearance_m,
        ),
        check_blended_corner_clearance(
            grasp_backend,
            pos_grasp,
            pos_lift,
            pos_release,
            aligned_yaw,
            aligned_yaw,
            box_yaw_deg,
            q_lift,
            radius_m=resolved_blend_m,
            label="blend@lift",
            min_clearance_m=min_clearance_m,
        ),
        check_cartesian_segment_clearance(
            grasp_backend,
            pos_lift,
            aligned_yaw,
            pos_release,
            box_yaw_deg,
            q_lift,
            label="lift->release",
            min_clearance_m=min_clearance_m,
        ),
        check_cartesian_segment_clearance(
            backend,
            pos_lift,
            aligned_yaw,
            pos_scan,
            0.0,
            q_lift,
            label="lift->scan",
            min_clearance_m=min_clearance_m,
        ),
        check_cartesian_segment_clearance(
            backend,
            pos_release,
            box_yaw_deg,
            pos_scan,
            0.0,
            q_release,
            label="release->scan",
            min_clearance_m=min_clearance_m,
        ),
    )
    return TrialPlan(
        q_scan=q_scan,
        q_pregrasp=q_pregrasp,
        q_grasp=q_grasp,
        q_lift=q_lift,
        q_release=q_release,
        pos_scan=pos_scan,
        pos_pregrasp=pos_pregrasp,
        pos_grasp=pos_grasp,
        pos_lift=pos_lift,
        pos_release=pos_release,
        aligned_yaw_deg=aligned_yaw,
        box_yaw_deg=box_yaw_deg,
        blend_radius_m=resolved_blend_m,
        heights_m=heights,
        preflight=preflight,
    )


def _check_arm_and_g2_readonly(arm: Any, expected_sn: str | None) -> dict[str, Any]:
    disable_modbus_baud_autocheck(arm)
    verify_controller_robot(arm, "xarm6_1305")
    sn_code, sn = arm.get_robot_sn()
    if int(sn_code) != 0:
        raise RuntimeError(f"get_robot_sn failed: ({sn_code}, {sn})")
    if expected_sn and str(sn) != expected_sn:
        raise RuntimeError(f"Expected SN {expected_sn}, got ({sn_code}, {sn})")
    assert_no_controller_error(arm)
    g_err_code, g_err = arm.get_gripper_err_code(check_baud=False)
    if int(g_err_code) != 0 or int(g_err) != 0:
        raise RuntimeError(f"Gripper G2 error: code={g_err_code}, err={g_err}; recover manually")
    js_code, js = arm.get_joint_states(is_radian=True, num=3)
    if int(js_code) != 0:
        raise RuntimeError(f"get_joint_states failed: {js_code}")
    g_code, g_pos = arm.get_gripper_g2_position(check_baud=False)
    if int(g_code) != 0:
        raise RuntimeError(f"get_gripper_g2_position failed: {g_code}")
    tcp_offset = read_tcp_offset(arm)
    gs_code, g_status = arm.get_gripper_status()
    if int(gs_code) != 0:
        raise RuntimeError(
            f"get_gripper_status failed: code={gs_code}; verify G2 RS485 baudrate manually without automatic switching"
        )
    return {
        "sn": str(sn),
        "version": str(arm.version),
        "state": int(arm.state),
        "mode": int(arm.mode),
        "error_code": int(arm.error_code),
        "warn_code": int(arm.warn_code),
        "tcp_offset": [float(v) for v in tcp_offset],
        "tcp_load": [float(arm.tcp_load[0]), [float(v) for v in arm.tcp_load[1]]],
        "collision_sensitivity": getattr(arm, "collision_sensitivity", None),
        "q_rad": [float(v) for v in js[0][:6]],
        "g2_pos_mm": int(g_pos),
        "g2_status": int(g_status),
        "g2_supports_status": bool(getattr(getattr(arm, "_arm", None), "gripper_is_support_status", False)),
    }


def _apply_controller_params(
    arm: Any,
    *,
    mass_kg: float,
    com_mm: tuple[float, float, float],
    col_sens: int,
) -> dict[str, Any]:
    """Update controller tcp_load and collision_sensitivity, then re-verify ready state."""
    prepare_arm_for_motion(arm, mode=MODE_POSITION, dof=6)
    code = int(arm.set_tcp_load(float(mass_kg), [float(v) for v in com_mm]))
    if code != 0:
        raise RuntimeError(f"set_tcp_load failed: code={code}")
    code = int(arm.set_collision_sensitivity(int(col_sens)))
    if code != 0:
        raise RuntimeError(f"set_collision_sensitivity failed: code={code}")
    prepare_arm_for_motion(arm, mode=MODE_POSITION, dof=6)
    return {
        "tcp_load": [float(arm.tcp_load[0]), [float(v) for v in arm.tcp_load[1]]],
        "collision_sensitivity": getattr(arm, "collision_sensitivity", None),
        "state": int(arm.state),
        "error_code": int(arm.error_code),
        "warn_code": int(arm.warn_code),
    }


def _move_joint(arm: Any, q_rad: FloatArray, *, speed_rad_s: float) -> None:
    assert_no_controller_error(arm)
    code = int(arm.set_servo_angle(angle=q_rad.tolist(), speed=float(speed_rad_s), mvtime=0, wait=True, is_radian=True))
    if code != 0:
        arm.set_state(REPORT_STATE_STOPPING)
        raise RuntimeError(f"set_servo_angle failed: code={code}")


def _move_linear(
    arm: Any,
    pos_m: tuple[float, float, float] | FloatArray,
    yaw_deg: float,
    tcp_offset_mm_rad: FloatArray,
    *,
    speed_mm_s: float,
    mvacc_mm_s2: float,
    radius_mm: float | None = None,
    wait: bool = True,
) -> None:
    """Execute straight-line Cartesian MoveL using the controller's active tcp_offset."""
    assert_no_controller_error(arm)
    tcp_pose = flange_to_controller_tcp_mm_rad(pos_m, yaw_deg, tcp_offset_mm_rad)
    code = int(
        arm.set_position(
            x=float(tcp_pose[0]),
            y=float(tcp_pose[1]),
            z=float(tcp_pose[2]),
            roll=float(tcp_pose[3]),
            pitch=float(tcp_pose[4]),
            yaw=float(tcp_pose[5]),
            radius=radius_mm,
            speed=float(speed_mm_s),
            mvacc=float(mvacc_mm_s2),
            is_radian=True,
            wait=wait,
        )
    )
    if code != 0:
        arm.set_state(REPORT_STATE_STOPPING)
        raise RuntimeError(
            f"set_position failed: code={code} target_mm={np.round(tcp_pose[:3], 2).tolist()} yaw={yaw_deg:.2f} deg"
        )


def _move_g2(
    arm: Any,
    *,
    pos_mm: float,
    speed_mm_s: int,
    force: int,
    timeout_s: float = 3.0,
    require_reached: bool = False,
    pos_tol_mm: float = 5.0,
) -> dict[str, Any]:
    """Command G2 via SDK ``wait=True`` and verify final status/position with a single read."""
    t0 = time.perf_counter()
    code = int(
        arm.set_gripper_g2_position(
            pos=float(pos_mm),
            speed=int(speed_mm_s),
            force=int(force),
            wait=True,
            timeout=float(timeout_s),
            wait_motion=False,
            check_baud=False,
        )
    )
    if code != 0:
        raise RuntimeError(f"set_gripper_g2_position({pos_mm}) failed: code={code}")
    sc, status = arm.get_gripper_status()
    gc, gp = arm.get_gripper_g2_position(check_baud=False)
    if int(sc) != 0 or int(gc) != 0:
        raise RuntimeError(f"G2 feedback failed after move to {pos_mm} mm: status_code={sc}, pos_code={gc}")
    final_status = int(status)
    final_state = final_status & 0x03
    final_pos = int(gp)
    if require_reached and (final_state != G2_STATUS_STOPPED or abs(final_pos - float(pos_mm)) > float(pos_tol_mm)):
        raise RuntimeError(
            f"G2 did not reach target {pos_mm:.1f} mm: final_mm={final_pos}, "
            f"g_state={final_state}, status={final_status}"
        )
    return {
        "cmd_mm": float(pos_mm),
        "speed_mm_s": int(speed_mm_s),
        "force": int(force),
        "final_mm": final_pos,
        "final_status": final_status,
        "g_state": final_state,
        "object_caught": final_state == G2_STATUS_CAUGHT,
        "duration_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def _wait_for_live_cube(
    perceptor: Any,
    cam: Any,
    t_base_cam: FloatArray,
    *,
    trial_num: int,
    total_trials: int,
    poll_interval_s: float = 0.4,
    prompt_interval_s: float = 2.0,
    settle_after_wait_s: float = 1.5,
) -> tuple[CubeDetection, NDArray[np.uint8], NDArray[np.float32]]:
    """Wait at SCAN with a throttled prompt until a valid red cube is placed in the ROI."""
    det, rgb, depth_m, _ = perceptor.capture_and_detect(cam, t_base_cam, warmup=3, samples=3)
    if det.valid:
        return det, rgb, depth_m

    last_prompt_t = -math.inf
    while True:
        now = time.monotonic()
        if now - last_prompt_t >= prompt_interval_s:
            print(
                f"[WAITING {trial_num}/{total_trials}] 未检测到抓区内红色方块（{det.reason}），"
                f"请放入安全区 X∈[{SPAWN_X_RANGE_M[0] * 1000:.0f},{SPAWN_X_RANGE_M[1] * 1000:.0f}], "
                f"Y∈[{SPAWN_Y_RANGE_M[0] * 1000:.0f},{SPAWN_Y_RANGE_M[1] * 1000:.0f}] mm 并撤手，等待中...",
                flush=True,
            )
            last_prompt_t = now
        time.sleep(poll_interval_s)
        det, rgb, depth_m, _ = perceptor.capture_and_detect(cam, t_base_cam, warmup=1, samples=3)
        if not det.valid:
            continue
        print(
            f"[WAITING {trial_num}/{total_trials}] 已检测到红块，{settle_after_wait_s:.1f}s 后确认并抓取（请确认已撤手）...",
            flush=True,
        )
        time.sleep(settle_after_wait_s)
        det, rgb, depth_m, _ = perceptor.capture_and_detect(cam, t_base_cam, warmup=2, samples=3)
        if det.valid:
            return det, rgb, depth_m
        last_prompt_t = -math.inf


def _countdown_wait(seconds: float, *, completed_trial: int, total_trials: int) -> None:
    """Wait at SCAN with a 1-second flushed countdown so the operator can re-place the cube."""
    dur = max(0.0, float(seconds))
    deadline = time.monotonic() + dur
    last_rem: int | None = None
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            break
        rem_int = max(1, int(math.ceil(remaining)))
        if rem_int != last_rem:
            if dur >= 1.0:
                print(
                    f"[WAIT {completed_trial}/{total_trials}] 已回到初始扫描位，{rem_int}s 后开始第 "
                    f"{completed_trial + 1}/{total_trials} 次（请放置红块并撤手）...",
                    flush=True,
                )
            last_rem = rem_int
        time.sleep(min(0.1, remaining))


def _summarize_trials(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)
    passed = sum(1 for r in results if r.get("status") == "completed" and r.get("spawn_zone_cleared") is True)
    rate = (passed / total) if total > 0 else 0.0
    motion_vals = [float(r["motion_cycle_s"]) for r in results if "motion_cycle_s" in r]
    dur_vals = [float(r["duration_s"]) for r in results if "duration_s" in r]
    return {
        "total_trials": total,
        "passed_trials": passed,
        "success_rate": round(rate, 4),
        "mean_motion_cycle_s": round(float(np.mean(motion_vals)), 2) if motion_vals else None,
        "mean_duration_s": round(float(np.mean(dur_vals)), 2) if dur_vals else None,
        "gate_passed": total >= 20 and rate >= 0.95,
    }


def _save_frame(path: Path, rgb: NDArray[np.uint8], depth_m: NDArray[np.float32], det: CubeDetection) -> None:
    np.savez(path, rgb=rgb, depth_m=depth_m)
    if det.rgb_rect is not None:
        img = det.rgb_rect.copy()
        if det.valid and det.rect_corners_uv is not None:
            pts = np.round(det.rect_corners_uv).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [pts], True, (255, 255, 0), 2)
        cv2.imwrite(str(path.with_suffix(".png")), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def validate_cli_args(args: argparse.Namespace) -> None:
    """Validate CLI flags before loading models or opening hardware connections."""
    if args.mode in ("air-test", "live") and not args.confirm_motion:
        raise SystemExit(f"Refusing --mode {args.mode} without explicit --confirm-motion")
    if args.apply_controller_params:
        if args.mode == "dry-run":
            raise SystemExit("Refusing --apply-controller-params in read-only --mode dry-run")
        if not args.confirm_motion:
            raise SystemExit("Refusing --apply-controller-params without --confirm-motion")
        if not args.expected_sn:
            raise SystemExit("Refusing --apply-controller-params without --expected-sn")
    if not args.ip:
        raise SystemExit("--ip is required to connect to a real robot")
    if args.mode in ("air-test", "live") and not args.expected_sn:
        raise SystemExit("--expected-sn is required for air-test and live modes")
    if int(args.trials) < 1:
        raise SystemExit("--trials must be >= 1")


def run(args: argparse.Namespace) -> None:
    validate_cli_args(args)

    run_dir = args.out_dir / time.strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)

    box_spec = BoxTaskSpec.from_packaging_yaml()
    urdf_path = compose_calibrated_urdf(args.expected_sn, kinematics_yaml=args.kinematics_yaml)
    model_info = {
        "urdf_path": str(urdf_path),
        "kinematics_calibrated": args.kinematics_yaml is not None,
        "kinematics_yaml": None if args.kinematics_yaml is None else str(Path(args.kinematics_yaml).resolve()),
    }
    t_link6_cam, loaded_calib = resolve_d435_color_extrinsic(
        urdf_path,
        args.calib,
        expected_camera_sn=args.serial,
        expected_robot_sn=args.expected_sn,
        require_robot_sn=(args.mode in ("air-test", "live")),
    )

    backend = build_collision_backend(urdf_path, z_desk_m=DEFAULT_DESK_Z_M, box_spec=box_spec, include_box=True)
    perceptor = TabletopCubePerceptor(CubePerceptionConfig(desk_z_prior_m=DEFAULT_DESK_Z_M))

    from xarm.wrapper import XArmAPI

    arm = XArmAPI(args.ip, do_not_open=False, is_radian=True, baud_checkset=False)
    motion_session_active = False
    try:
        disable_modbus_baud_autocheck(arm)
        time.sleep(0.3)
        status_before = _check_arm_and_g2_readonly(arm, args.expected_sn)
        tcp_offset_mm_rad = np.asarray(status_before["tcp_offset"], dtype=np.float64)
        q_start = np.asarray(status_before["q_rad"], dtype=np.float64)
        print(f"[PRECHECK] SN={status_before['sn']} state={status_before['state']} err={status_before['error_code']}")
        print(
            f"[PRECHECK] urdf={urdf_path.name} calibrated={model_info['kinematics_calibrated']} "
            f"tcp_load={status_before['tcp_load']} col_sens={status_before['collision_sensitivity']} "
            f"g2={status_before['g2_pos_mm']}mm status={status_before['g2_status']} "
            f"support_status={status_before['g2_supports_status']}"
        )

        status_after_params: dict[str, Any] | None = None
        if args.apply_controller_params:
            motion_session_active = True
            print(
                f"[PARAMS] Updating tcp_load -> {COMBINED_TOOL_LOAD_KG} kg {list(COMBINED_TOOL_COM_MM)}, "
                f"collision_sensitivity -> {args.collision_sensitivity}"
            )
            status_after_params = _apply_controller_params(
                arm,
                mass_kg=COMBINED_TOOL_LOAD_KG,
                com_mm=COMBINED_TOOL_COM_MM,
                col_sens=args.collision_sensitivity,
            )
            print(f"[PARAMS OK] {json.dumps(status_after_params)}")

        results: list[dict[str, Any]] = []
        air_offset = 0.080 if args.mode == "air-test" else 0.0
        out_json = run_dir / "summary.json"
        motion_cfg = {
            "movel_speed_mm_s": args.speed_mm_s,
            "descent_speed_mm_s": args.descent_speed_mm_s,
            "mvacc_mm_s2": args.mvacc_mm_s2,
            "empty_speed_mm_s": args.empty_speed_mm_s,
            "empty_mvacc_mm_s2": args.empty_mvacc_mm_s2,
            "movej_speed_rad_s": args.movej_speed_rad_s,
            "blend_radius_mm": "adaptive" if args.blend_radius_mm is None else args.blend_radius_mm,
            "pregrasp_above_cube_m": args.pregrasp_above_cube_m,
            "inter_trial_wait_s": args.inter_trial_wait_s,
            "g2_speed_mm_s": args.g2_speed,
            "g2_force": args.g2_force,
        }

        def _flush_summary(status_after_val: dict[str, Any] | None = None) -> dict[str, Any]:
            metrics = _summarize_trials(results)
            summary_obj: dict[str, Any] = {
                "mode": args.mode,
                "model": model_info,
                "motion": motion_cfg,
                "status_before": status_before,
                "status_after_params": status_after_params,
                "status_after": status_after_val,
                "metrics": metrics,
                "trials": results,
            }
            out_json.write_text(json.dumps(summary_obj, indent=2), encoding="utf-8")
            return summary_obj

        with RealSenseCamera(serial=args.serial, color_res=(848, 480), depth_res=(848, 480), fps=30) as cam:
            verify_live_d435_calibration(cam, loaded_calib, expected_camera_sn=args.serial)
            # One-time auto-exposure/depth stream warmup after opening the camera.
            for _ in range(8):
                cam.read_frame(align_to_color=True)
            if args.mode in ("air-test", "live"):
                motion_session_active = True
                prepare_arm_for_motion(arm, mode=MODE_POSITION, dof=6)
                g_prep = int(arm.set_gripper_enable(True, check_baud=False))
                if g_prep != 0:
                    raise RuntimeError(f"set_gripper_enable failed: {g_prep}")
                g_mode = int(arm.set_gripper_mode(0, check_baud=False))
                if g_mode != 0:
                    raise RuntimeError(f"set_gripper_mode failed: {g_mode}")
                gs_code, _ = arm.get_gripper_status()
                if int(gs_code) != 0:
                    raise RuntimeError(f"get_gripper_status failed: code={gs_code}")
                if not bool(getattr(getattr(arm, "_arm", None), "gripper_is_support_status", False)):
                    raise RuntimeError("Connected G2 gripper does not report status support")
                q_scan_init, pe, re = solve_ik_dls(
                    backend,
                    flange_target_matrix(SCAN_FLANGE_POS_M, 0.0),
                    q_start,
                    max_abs_j6_deg=MAX_ABS_J6_DEG,
                )
                q_scan_init = validate_ik_solution(q_scan_init, pe, re, label="Initial SCAN")
                check_segment_clearance(backend, q_start, q_scan_init, label="init->scan")
                _move_g2(arm, pos_mm=84.0, speed_mm_s=args.g2_speed, force=30, require_reached=True)
                _move_joint(arm, q_scan_init, speed_rad_s=args.movej_speed_rad_s)
                js_code, js_now = arm.get_joint_states(is_radian=True, num=3)
                if int(js_code) != 0:
                    raise RuntimeError(f"get_joint_states failed after initial move to SCAN: code={js_code}")
                q_cur = np.asarray(js_now[0][:6], dtype=np.float64)
            else:
                q_cur = q_start

            n_trials = 1 if args.mode == "dry-run" else int(args.trials)

            def _wait_next_trial(done_idx: int) -> None:
                if args.mode == "live" and done_idx + 1 < n_trials:
                    if args.inter_trial_wait_s is not None:
                        _countdown_wait(
                            args.inter_trial_wait_s,
                            completed_trial=done_idx + 1,
                            total_trials=n_trials,
                        )
                    else:
                        input(f"[TRIAL {done_idx + 2}/{n_trials}] Place red cube in workspace, then press Enter...")

            for trial_idx in range(n_trials):
                t_base_cam = flange_pose_matrix(backend, q_cur) @ t_link6_cam
                if args.mode == "live":
                    det, rgb, depth_m = _wait_for_live_cube(
                        perceptor,
                        cam,
                        t_base_cam,
                        trial_num=trial_idx + 1,
                        total_trials=n_trials,
                    )
                else:
                    det, rgb, depth_m, _ = perceptor.capture_and_detect(cam, t_base_cam, warmup=3, samples=3)
                _save_frame(run_dir / f"trial_{trial_idx:02d}_scan.npz", rgb, depth_m, det)
                print(f"[DETECT {trial_idx:02d}] {json.dumps(det.to_summary_dict())}", flush=True)
                synthetic_air_test = False
                if not det.valid:
                    if args.mode == "air-test":
                        z_desk_fallback = (
                            float(det.z_desk_m)
                            if det.z_desk_m is not None and math.isfinite(det.z_desk_m)
                            else DEFAULT_DESK_Z_M
                        )
                        det = CubeDetection(
                            valid=True,
                            reason="synthetic_air_test",
                            cube_center_base_m=(0.340, -0.030, z_desk_fallback + box_spec.cube_size_m * 0.5),
                            cube_top_z_m=z_desk_fallback + box_spec.cube_size_m,
                            cube_height_m=box_spec.cube_size_m,
                            cube_yaw_deg=20.0,
                            z_desk_m=z_desk_fallback,
                            desk_tilt_deg=det.desk_tilt_deg,
                        )
                        synthetic_air_test = True
                        print(f"[AIR-TEST] Using synthetic target pose: {json.dumps(det.to_summary_dict())}")
                    else:
                        results.append(
                            {"trial": trial_idx, "status": "detect_failed", "detection": det.to_summary_dict()}
                        )
                        _flush_summary()
                        if args.mode == "dry-run":
                            raise RuntimeError(f"dry-run cube detection failed: {det.reason}")
                        _wait_next_trial(trial_idx)
                        continue

                assert det.z_desk_m is not None
                plan_backend = build_collision_backend(
                    urdf_path,
                    z_desk_m=det.z_desk_m,
                    box_spec=box_spec,
                    include_box=True,
                )
                try:
                    plan = plan_pick_place_trial(
                        plan_backend,
                        urdf_path,
                        box_spec,
                        q_cur,
                        det,
                        air_test_offset_m=air_offset,
                        grasp_tip_clearance_m=args.grasp_tip_clearance_m,
                        pregrasp_above_cube_m=args.pregrasp_above_cube_m,
                        blend_radius_m=(args.blend_radius_mm / 1000.0 if args.blend_radius_mm is not None else None),
                    )
                except RuntimeError as exc:
                    if n_trials > 1 and args.mode == "live":
                        print(f"[PLAN REJECTED {trial_idx:02d}] {exc}", flush=True)
                        results.append(
                            {
                                "trial": trial_idx,
                                "status": "plan_rejected",
                                "reason": str(exc),
                                "detection": det.to_summary_dict(),
                            }
                        )
                        _flush_summary()
                        _wait_next_trial(trial_idx)
                        continue
                    raise
                rec: dict[str, Any] = {
                    "trial": trial_idx,
                    "mode": args.mode,
                    "synthetic_air_test": synthetic_air_test,
                    "detection": det.to_summary_dict(),
                    "plan": plan.to_dict(),
                }

                if args.mode == "dry-run":
                    rec["status"] = "dry_run_ok"
                    results.append(rec)
                    _flush_summary()
                    print(
                        f"[DRY-RUN OK] All {len(plan.preflight)} preflight checks passed "
                        "(start->scan + 5 MoveL + lift->scan + blend@lift)"
                    )
                    continue

                t_trial0 = time.perf_counter()
                _move_linear(
                    arm,
                    plan.pos_pregrasp,
                    plan.aligned_yaw_deg,
                    tcp_offset_mm_rad,
                    speed_mm_s=args.empty_speed_mm_s,
                    mvacc_mm_s2=args.empty_mvacc_mm_s2,
                )
                rec["g2_pregrasp"] = _move_g2(
                    arm, pos_mm=55.0, speed_mm_s=args.g2_speed, force=30, require_reached=True
                )
                _move_linear(
                    arm,
                    plan.pos_grasp,
                    plan.aligned_yaw_deg,
                    tcp_offset_mm_rad,
                    speed_mm_s=args.descent_speed_mm_s,
                    mvacc_mm_s2=args.mvacc_mm_s2,
                )
                g2_close = _move_g2(
                    arm,
                    pos_mm=box_spec.grasp_gap_m * 1000.0,
                    speed_mm_s=args.g2_speed,
                    force=args.g2_force,
                )
                rec["g2_close"] = g2_close
                g_close_mm = int(g2_close["final_mm"]) if g2_close["final_mm"] is not None else -1
                g_report_mm = g_close_mm
                object_caught_report = bool(g2_close["object_caught"])

                if args.mode == "live" and not (g2_close["object_caught"] and 25 <= g_close_mm <= 35):
                    print(
                        f"[EMPTY GRASP] g2_close={g_close_mm}mm status={g2_close['final_status']} "
                        f"caught={g2_close['object_caught']}; opening, lifting, and returning to SCAN",
                        flush=True,
                    )
                    _move_g2(arm, pos_mm=84.0, speed_mm_s=args.g2_speed, force=30, require_reached=True)
                    _move_linear(
                        arm,
                        plan.pos_lift,
                        plan.aligned_yaw_deg,
                        tcp_offset_mm_rad,
                        speed_mm_s=args.descent_speed_mm_s,
                        mvacc_mm_s2=args.mvacc_mm_s2,
                    )
                    _move_linear(
                        arm,
                        plan.pos_scan,
                        0.0,
                        tcp_offset_mm_rad,
                        speed_mm_s=args.empty_speed_mm_s,
                        mvacc_mm_s2=args.empty_mvacc_mm_s2,
                    )
                    rec["status"] = "empty_grasp"
                else:
                    _move_linear(
                        arm,
                        plan.pos_lift,
                        plan.aligned_yaw_deg,
                        tcp_offset_mm_rad,
                        speed_mm_s=args.descent_speed_mm_s,
                        mvacc_mm_s2=args.mvacc_mm_s2,
                        radius_mm=plan.blend_radius_m * 1000.0,
                        wait=False,
                    )
                    _move_linear(
                        arm,
                        plan.pos_release,
                        plan.box_yaw_deg,
                        tcp_offset_mm_rad,
                        speed_mm_s=args.speed_mm_s,
                        mvacc_mm_s2=args.mvacc_mm_s2,
                        radius_mm=None,
                        wait=True,
                    )
                    peak_cur = [float(abs(v)) for v in arm.currents[:6]]
                    rec["peak_currents_a_after_carry"] = [round(v, 3) for v in peak_cur]

                    sc, g_status_carry = arm.get_gripper_status()
                    gc, g_after_carry = arm.get_gripper_g2_position(check_baud=False)
                    if int(sc) != 0 or int(gc) != 0:
                        raise RuntimeError(f"G2 feedback failed after carry: status_code={sc}, pos_code={gc}")
                    g_carry_mm = int(g_after_carry)
                    g_status_val = int(g_status_carry)
                    g_state_carry = g_status_val & 0x03
                    object_caught_carry = g_state_carry == G2_STATUS_CAUGHT
                    rec["g2_after_carry_mm"] = g_carry_mm
                    rec["g2_status_after_carry"] = g_status_val
                    rec["g2_state_after_carry"] = g_state_carry
                    rec["object_caught_after_carry"] = object_caught_carry
                    g_report_mm = g_carry_mm
                    object_caught_report = object_caught_carry

                    rec["g2_open"] = _move_g2(
                        arm, pos_mm=84.0, speed_mm_s=args.g2_speed, force=30, require_reached=True
                    )
                    _move_linear(
                        arm,
                        plan.pos_scan,
                        0.0,
                        tcp_offset_mm_rad,
                        speed_mm_s=args.empty_speed_mm_s,
                        mvacc_mm_s2=args.empty_mvacc_mm_s2,
                        radius_mm=None,
                        wait=True,
                    )
                    rec["status"] = (
                        "dropped_in_transit" if args.mode == "live" and not object_caught_carry else "completed"
                    )
                js_code, js_now = arm.get_joint_states(is_radian=True, num=3)
                if int(js_code) != 0:
                    raise RuntimeError(f"get_joint_states failed after trial {trial_idx}: code={js_code}")
                q_cur = np.asarray(js_now[0][:6], dtype=np.float64)
                rec["motion_cycle_s"] = round(time.perf_counter() - t_trial0, 2)
                if args.mode == "live":
                    t_post0 = time.perf_counter()
                    t_post_cam = flange_pose_matrix(backend, q_cur) @ t_link6_cam
                    post_det, post_rgb, post_depth, _ = perceptor.capture_and_detect(
                        cam, t_post_cam, warmup=3, samples=3
                    )
                    _save_frame(run_dir / f"trial_{trial_idx:02d}_post.npz", post_rgb, post_depth, post_det)
                    if not post_det.valid or post_det.cube_center_base_m is None:
                        if post_det.reason in EMPTY_SPAWN_REASONS:
                            cleared_post, post_clear_reason = True, "empty"
                        else:
                            cleared_post, post_clear_reason = False, f"indeterminate:{post_det.reason}"
                    else:
                        in_spawn = (
                            SPAWN_X_RANGE_M[0] <= post_det.cube_center_base_m[0] <= SPAWN_X_RANGE_M[1]
                            and SPAWN_Y_RANGE_M[0] <= post_det.cube_center_base_m[1] <= SPAWN_Y_RANGE_M[1]
                        )
                        cleared_post = not in_spawn
                        post_clear_reason = "cube_outside_spawn" if cleared_post else "cube_in_spawn"
                    rec["post_detection"] = post_det.to_summary_dict()
                    rec["spawn_zone_cleared"] = cleared_post
                    rec["post_clear_reason"] = post_clear_reason
                    rec["post_verify_s"] = round(time.perf_counter() - t_post0, 2)
                else:
                    rec["post_verify_s"] = 0.0
                rec["duration_s"] = round(time.perf_counter() - t_trial0, 2)
                results.append(rec)
                _flush_summary()
                print(
                    f"[TRIAL {trial_idx:02d}] status={rec['status']} g2_mm={g_report_mm}mm "
                    f"caught={object_caught_report} cleared={rec.get('spawn_zone_cleared')} "
                    f"R={plan.blend_radius_m * 1000:.0f}mm "
                    f"motion={rec['motion_cycle_s']:.2f}s post={rec['post_verify_s']:.2f}s total={rec['duration_s']:.2f}s",
                    flush=True,
                )
                _wait_next_trial(trial_idx)

        status_after = _check_arm_and_g2_readonly(arm, args.expected_sn)
        summary = _flush_summary(status_after)
        m = summary["metrics"]
        print(
            f"[SUMMARY] passed={m['passed_trials']}/{m['total_trials']} "
            f"({m['success_rate'] * 100:.1f}%) mean_motion={m['mean_motion_cycle_s']}s "
            f"mean_total={m['mean_duration_s']}s gate_20_95={m['gate_passed']}",
            flush=True,
        )
        print(f"[SAVED] {out_json}", flush=True)
    except BaseException:
        if motion_session_active:
            try:
                arm.set_state(REPORT_STATE_STOPPING)
            except Exception:
                pass
        raise
    finally:
        arm.disconnect()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("dry-run", "air-test", "live"), default="dry-run")
    parser.add_argument("--confirm-motion", action="store_true")
    parser.add_argument("--apply-controller-params", action="store_true")
    parser.add_argument("--collision-sensitivity", type=int, default=RECOMMENDED_COLLISION_SENSITIVITY)
    parser.add_argument("--ip", default=DEFAULT_IP)
    parser.add_argument("--expected-sn", default=DEFAULT_EXPECTED_SN)
    parser.add_argument("--kinematics-yaml", type=Path, default=None)
    parser.add_argument("--serial", default=DEFAULT_CAMERA_SN)
    parser.add_argument("--calib", type=Path, default=None)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument(
        "--inter-trial-wait-s",
        type=float,
        default=None,
        help="Auto-wait seconds at SCAN after each trial instead of waiting for Enter",
    )
    parser.add_argument("--speed-mm-s", type=float, default=DEFAULT_MOVEL_SPEED_MM_S)
    parser.add_argument("--descent-speed-mm-s", type=float, default=DEFAULT_MOVEL_SPEED_MM_S)
    parser.add_argument("--mvacc-mm-s2", type=float, default=DEFAULT_MOVEL_ACC_MM_S2)
    parser.add_argument("--empty-speed-mm-s", type=float, default=DEFAULT_EMPTY_SPEED_MM_S)
    parser.add_argument("--empty-mvacc-mm-s2", type=float, default=DEFAULT_EMPTY_ACC_MM_S2)
    parser.add_argument("--movej-speed-rad-s", type=float, default=DEFAULT_MOVEJ_SPEED_RAD_S)
    parser.add_argument("--blend-radius-mm", type=float, default=None)
    parser.add_argument("--pregrasp-above-cube-m", type=float, default=DEFAULT_PREGRASP_ABOVE_CUBE_M)
    parser.add_argument("--grasp-tip-clearance-m", type=float, default=0.005)
    parser.add_argument("--g2-speed", type=int, default=G2_DEFAULT_SPEED_MM_S)
    parser.add_argument("--g2-force", type=int, default=35)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "outputs" / "stage_a",
    )
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
