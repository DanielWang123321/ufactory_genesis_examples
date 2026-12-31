#!/usr/bin/env python3
"""Real-robot Actor-only deployment runner for Force-Free Asymmetric PPO Sim2Real.

Safety invariants:
- Strictly zero cross-task ``examples.*`` imports (only ``examples.rl.sim2real_pick_place.*``) and zero Genesis runtime imports.
- Strictly Actor-only (33-dim ``obs["policy"]``; zero force/tactile/live-truth inputs).
- Never attempts automatic controller fault recovery.
- Default mode is ``--mode dry-run`` (strictly read-only: no enables, no motion).
- ``--mode air-test`` (+80 mm Z offset) and ``--mode live`` require ``--confirm-motion``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from rsl_rl.models import MLPModel
from tensordict import TensorDict
from ufactory.grippers.g2 import is_g2_object_caught
from ufactory.hardware.cameras import OrbbecCamera, RealSenseCamera
from ufactory.hardware.xarm import (
    MODE_POSITION,
    MODE_SERVO,
    REPORT_READY_STATES,
    REPORT_STATE_STOPPING,
    disable_modbus_baud_autocheck,
    prepare_arm_for_motion,
)
from ufactory.kinematics.orientation import wrap_angle_deg
from ufactory.safety.adapters.mujoco import MujocoCollisionBackend

from examples.rl.sim2real_pick_place.box_geometry import (
    DEFAULT_CAMERA_SN,
    DEFAULT_DESK_Z_M,
    DEFAULT_EXPECTED_SN,
    DEFAULT_IP,
    DEFAULT_MOVEJ_SPEED_RAD_S,
    G2_DEFAULT_SPEED_MM_S,
    G2_OPEN_GAP_M,
    G2_STATUS_CAUGHT,
    G2_STATUS_STOPPED,
    MAX_ABS_J4_DEG,
    MIN_COLLISION_CLEARANCE_M,
    RECOMMENDED_COLLISION_SENSITIVITY,
    SCAN_FLANGE_POS_M,
    SPAWN_X_RANGE_M,
    SPAWN_Y_RANGE_M,
    BoxTaskSpec,
    build_collision_backend,
    check_gripper_gap_sweep_clearance,
    check_segment_clearance,
    choose_symmetric_yaw_deg,
    combined_tool_payload,
    compose_calibrated_urdf,
    flange_target_matrix,
    gripper_pad_heights_below_link6_m,
    resolve_wrist_camera_extrinsic,
    solve_ik_dls,
    urdf_drive_joint_z_from_link6,
    validate_ik_solution,
    verify_live_camera_calibration,
    verify_live_d435_calibration,
)
from examples.rl.sim2real_pick_place.box_geometry import (
    G2_MAX_REACH_GAP_M as G2_MAX_REACH_GAP_M,
)
from examples.rl.sim2real_pick_place.camera_spec import (
    DEFAULT_CAMERA,
    SUPPORTED_CAMERAS,
    get_camera_spec,
    parse_camera_res,
)
from examples.rl.sim2real_pick_place.deterministic_pick_place import (
    EMPTY_SPAWN_REASONS,
    _apply_controller_params,
    _check_arm_and_gripper_readonly,
    _countdown_wait,
    _move_g2,
    _save_frame,
    _wait_for_live_cube,
)
from examples.rl.sim2real_pick_place.gripper_spec import (
    DEFAULT_GRIPPER,
    SUPPORTED_GRIPPERS,
    GripperStatus,
    Sim2RealGripperIO,
    create_gripper_io,
    get_gripper_spec,
)
from examples.rl.sim2real_pick_place.perception import CubeDetection, CubePerceptionConfig, TabletopCubePerceptor
from examples.rl.sim2real_pick_place.rl.checkpoint import validate_and_load_sim2real_checkpoint

FloatArray = NDArray[np.float64]

NUM_POLICY_OBS = 33
NUM_ACTIONS = 4
G2_CLOSE_FLOOR_GAP_M = 0.015
G2_MIN_CARRY_GAP_MM = 22.0
G2_MAX_CAUGHT_GAP_MM = 40.0
G2_CAUGHT_SUPPRESS_MARGIN_MM = 2.0
DEFAULT_RL_MIN_CLEARANCE_MM = 3.0
DEFAULT_RL_MIN_CLEARANCE_M = DEFAULT_RL_MIN_CLEARANCE_MM / 1000.0
DEFAULT_COLLISION_QUERY_MARGIN_M = 0.040
DEFAULT_MAX_TRACKING_ERR_RAD = 0.25
DEFAULT_MAX_STEP_ACCEL_RAD = 0.022
AIR_TEST_Z_OFFSET_M = 0.080
DEFAULT_CHECKPOINT = Path(__file__).resolve().parents[3] / "outputs/rl/model_1200.pt"
_HARDWARE_ABORT_PREFIXES: tuple[str, ...] = ("poll_error_", "set_servo_angle_j_code_", "g2_cmd_code_")


def _sleep_until(deadline_s: float) -> None:
    """Sleep until ``deadline_s`` (``time.perf_counter``) with a short spin tail for 100 Hz pacing."""
    while True:
        rem = deadline_s - time.perf_counter()
        if rem <= 0.0:
            return
        if rem > 0.0012:
            time.sleep(rem - 0.0008)


def is_g2_caught_valid(
    g2_status: int,
    g2_mm: float,
    *,
    max_caught_gap_mm: float = G2_MAX_CAUGHT_GAP_MM,
) -> bool:
    """Return True only when G2 reports caught status at a plausible object gap."""
    return is_g2_object_caught(g2_status, g2_mm, max_gap_mm=max_caught_gap_mm)


def _classify_timeout_end(
    mode: str,
    g_code: int,
    g_mm: float,
    gs_code: int,
    g_status: int,
    *,
    open_clear_gap_mm: float = 55.0,
    caught_override: bool | None = None,
) -> str | None:
    """Return an abort reason when a timed-out rollout may still hold an object or gripper feedback fails."""
    if int(g_code) != 0 or int(gs_code) != 0:
        return f"poll_error_timeout_end_{int(g_code)}_{int(gs_code)}"
    try:
        gap_mm = float(g_mm)
    except (TypeError, ValueError):
        return "poll_error_timeout_end_invalid_gap"
    if not math.isfinite(gap_mm):
        return "poll_error_timeout_end_nonfinite_gap"
    is_caught = is_g2_caught_valid(int(g_status), gap_mm) if caught_override is None else bool(caught_override)
    if is_caught:
        return f"timeout_holding_g2_{int(round(gap_mm))}mm"
    if mode == "live" and gap_mm < float(open_clear_gap_mm):
        return f"timeout_unconfirmed_release_g2_{int(round(gap_mm))}mm"
    return None


def is_spawn_zone_cleared(
    pre_xy_m: tuple[float, float],
    post_det: CubeDetection,
    *,
    same_spot_tol_m: float = 0.035,
) -> tuple[bool, str]:
    """Distinguish confirmed empty spawn, indeterminate perception failures, and residual cube."""
    if not post_det.valid or post_det.cube_center_base_m is None:
        reason = str(getattr(post_det, "reason", "") or "").strip()
        if reason in EMPTY_SPAWN_REASONS:
            if getattr(post_det, "rgb_rect", None) is not None and int(getattr(post_det, "desk_point_count", 0)) < 200:
                return False, "indeterminate:insufficient_desk_support"
            return True, "empty"
        return False, f"indeterminate:{reason or 'invalid_detection'}"
    post_xy = (float(post_det.cube_center_base_m[0]), float(post_det.cube_center_base_m[1]))
    dist_m = math.hypot(post_xy[0] - float(pre_xy_m[0]), post_xy[1] - float(pre_xy_m[1]))
    if dist_m <= float(same_spot_tol_m):
        return False, "cube_still_at_origin"
    return False, "cube_still_in_spawn_zone"


def reconcile_perceived_desk_z_m(
    det: CubeDetection,
    *,
    z_desk_nominal_m: float,
    min_clearance_m: float,
    min_desk_points: int = 200,
    max_desk_tilt_deg: float = 3.0,
) -> float:
    """Validate perceived tabletop height quality and deviation against nominal config."""
    if det.z_desk_m is None or not math.isfinite(float(det.z_desk_m)):
        raise RuntimeError("perceived desk plane height is missing or non-finite")
    z_meas = float(det.z_desk_m)
    if det.desk_tilt_deg is not None:
        tilt = float(det.desk_tilt_deg)
        if not math.isfinite(tilt) or tilt > float(max_desk_tilt_deg):
            raise RuntimeError(f"perceived desk plane tilt {tilt:.2f} deg > {float(max_desk_tilt_deg):.2f} deg")
    if int(det.desk_point_count) < int(min_desk_points):
        raise RuntimeError(
            f"insufficient desk plane support points: {int(det.desk_point_count)} < {int(min_desk_points)}"
        )
    max_allowed_dev_m = max(float(min_clearance_m), 0.002)
    delta_m = z_meas - float(z_desk_nominal_m)
    if abs(delta_m) > max_allowed_dev_m + 1e-9:
        raise RuntimeError(
            f"perceived desk height {z_meas * 1000:.2f} mm differs from nominal "
            f"{float(z_desk_nominal_m) * 1000:.2f} mm by {delta_m * 1000:+.2f} mm "
            f"(limit {max_allowed_dev_m * 1000:.2f} mm)"
        )
    return z_meas


def sync_desk_height(
    backend: MujocoCollisionBackend,
    guard: SafetyGuard,
    box_spec: BoxTaskSpec,
    *,
    z_desk_m: float,
    cube_tip_clearance_m: float,
    pad_center_below_m: float,
    tip_below_cube_m: float,
) -> tuple[float, float, float, float]:
    """Synchronize MuJoCo desk/box obstacles, guard floor, and rim/release heights to ``z_desk_m``."""
    z_val = float(z_desk_m)
    if not math.isfinite(z_val):
        raise ValueError(f"z_desk_m must be finite, got {z_desk_m!r}")
    for obs in box_spec.build_obstacles(z_val, include_box=True):
        backend.set_obstacle_center(obs.name, obs.center_m)
    rim_z = box_spec.rim_z_m(z_val)
    z_flange_floor = z_val + float(cube_tip_clearance_m) + float(tip_below_cube_m)
    z_release_flange = max(rim_z + box_spec.release_bottom_clearance_m + float(tip_below_cube_m) + 0.005, 0.385)
    z_release_tip = z_release_flange - float(pad_center_below_m)
    guard.z_flange_floor_m = z_flange_floor + guard.air_test_offset_m
    return rim_z, z_flange_floor, z_release_flange, z_release_tip


def cable_safe_scheduled_yaw_deg(
    target_xy_m: tuple[float, float] | FloatArray,
    aligned_yaw_deg: float,
    box_yaw_deg: float,
    *,
    spawn_y_max_m: float = 0.095,
    box_cy_m: float = 0.300,
    max_abs_j6_deg: float = 45.0,
) -> float:
    """Exact scalar parity with ``Sim2RealBoxPickPlaceEnv._scheduled_yaw_deg``."""
    tx, ty = float(target_xy_m[0]), float(target_xy_m[1])
    j1_deg = math.degrees(math.atan2(ty, tx))
    t = max(0.0, min(1.0, (ty - float(spawn_y_max_m)) / max(1e-6, float(box_cy_m) - float(spawn_y_max_m))))
    yaw_raw = float(aligned_yaw_deg) + t * wrap_angle_deg(float(box_yaw_deg) - float(aligned_yaw_deg))
    j6_clamped = max(-float(max_abs_j6_deg), min(float(max_abs_j6_deg), wrap_angle_deg(j1_deg - yaw_raw)))
    return j1_deg - j6_clamped


def load_actor_only(
    checkpoint_path: str | Path,
    *,
    device: str = "cpu",
) -> tuple[MLPModel, dict[str, Any]]:
    """Verify checkpoint metadata & config first, then load ONLY the Actor with ``weights_only=True``."""
    payload, cfg, _meta = validate_and_load_sim2real_checkpoint(
        checkpoint_path,
        device=device,
        require_resolved_config=True,
        require_meta=True,
        require_critic=False,
    )
    actor_cfg = deepcopy(cfg["train"]["actor"])
    actor_cfg.pop("class_name")
    num_actions = int(cfg["environment"].get("num_actions", NUM_ACTIONS))
    num_obs = int(cfg["environment"].get("num_obs", NUM_POLICY_OBS))

    dummy_obs = TensorDict({"policy": torch.zeros(1, num_obs, dtype=torch.float32, device=device)}, batch_size=[1])
    actor = MLPModel(
        dummy_obs,
        {"actor": ["policy"]},
        "actor",
        output_dim=num_actions,
        **actor_cfg,
    ).to(device)
    actor.load_state_dict(payload["actor_state_dict"], strict=True)
    actor.eval()
    return actor, cfg


@torch.inference_mode()
def infer_action_deterministic(
    actor: MLPModel, obs_33: NDArray[np.floating[Any]], *, device: str = "cpu"
) -> FloatArray:
    arr = np.asarray(obs_33, dtype=np.float32).reshape(1, NUM_POLICY_OBS)
    if not np.all(np.isfinite(arr)):
        raise ValueError("non-finite policy observation passed to Actor")
    td = TensorDict({"policy": torch.from_numpy(arr).to(device=device)}, batch_size=[1])
    out = actor(td, stochastic_output=False)
    act = out.detach().cpu().numpy().reshape(NUM_ACTIONS).astype(np.float64)
    if not np.all(np.isfinite(act)):
        raise ValueError("Actor returned non-finite action")
    return act


def build_policy_obs(
    *,
    q_arm_rad: NDArray[np.floating[Any]],
    qd_arm_rad_s: NDArray[np.floating[Any]],
    ee_pos_m: NDArray[np.floating[Any]],
    ee_vel_m_s: NDArray[np.floating[Any]],
    g2_gap_mm: float,
    g2_status: int,
    cube_xy_obs_m: tuple[float, float] | NDArray[np.floating[Any]],
    cube_top_z_obs_m: float,
    box_release_pos_m: tuple[float, float, float] | NDArray[np.floating[Any]],
    prev_action: NDArray[np.floating[Any]],
    pad_center_below_link6_m: float,
    cube_size_m: float = 0.030,
) -> NDArray[np.float32]:
    """Assemble deployable 33-dim ``obs["policy"]`` with exact simulation parity (zero force inputs)."""
    q = np.asarray(q_arm_rad, dtype=np.float64).reshape(6)
    qd = np.asarray(qd_arm_rad_s, dtype=np.float64).reshape(6)
    ee_p = np.asarray(ee_pos_m, dtype=np.float64).reshape(3)
    ee_v = np.asarray(ee_vel_m_s, dtype=np.float64).reshape(3)
    gap_1mm_m = max(0.0, min(G2_OPEN_GAP_M, round(float(g2_gap_mm)) / 1000.0))
    caught_bit = 1.0 if (int(g2_status) & 0x03) == G2_STATUS_CAUGHT else 0.0
    cxy = np.asarray(cube_xy_obs_m, dtype=np.float64).reshape(2)
    c_top = float(cube_top_z_obs_m)
    tip_pos = ee_p.copy()
    tip_pos[2] = ee_p[2] - float(pad_center_below_link6_m)
    cube_center = np.array([cxy[0], cxy[1], c_top - float(cube_size_m) * 0.5], dtype=np.float64)
    rel_cube = cube_center - tip_pos
    rel_box = np.asarray(box_release_pos_m, dtype=np.float64).reshape(3) - tip_pos
    prev_a = np.asarray(prev_action, dtype=np.float64).reshape(4)
    obs = np.concatenate(
        [
            q,
            qd,
            ee_p,
            ee_v,
            np.array([gap_1mm_m, caught_bit], dtype=np.float64),
            cxy,
            np.array([c_top], dtype=np.float64),
            rel_cube,
            rel_box,
            prev_a,
        ],
        axis=0,
    ).astype(np.float32)
    if obs.shape != (NUM_POLICY_OBS,) or not np.all(np.isfinite(obs)):
        raise ValueError(f"invalid policy obs shape={obs.shape} or non-finite values")
    return obs


class G2CommandThrottler:
    """Rate-limit and deadband Gripper G2 RS485 commands during 25 Hz RL control."""

    def __init__(
        self,
        *,
        initial_gap_m: float = G2_OPEN_GAP_M,
        action_scale_gap_m: float = 0.008,
        min_gap_m: float = G2_CLOSE_FLOOR_GAP_M,
        max_gap_m: float = G2_OPEN_GAP_M,
        deadband_mm: float = 2.0,
        min_interval_s: float = 0.10,
    ) -> None:
        self.gap_cmd_m = float(max(min_gap_m, min(max_gap_m, initial_gap_m)))
        self.action_scale_gap_m = float(action_scale_gap_m)
        self.min_gap_m = float(min_gap_m)
        self.max_gap_m = float(max_gap_m)
        self.deadband_mm = float(deadband_mm)
        self.min_interval_s = float(min_interval_s)
        self.last_sent_mm = int(round(self.gap_cmd_m * 1000.0))
        self.last_send_t = -math.inf

    def reset(self, *, initial_gap_m: float = G2_OPEN_GAP_M, now_s: float = 0.0) -> None:
        self.gap_cmd_m = float(max(self.min_gap_m, min(self.max_gap_m, initial_gap_m)))
        self.last_sent_mm = int(round(self.gap_cmd_m * 1000.0))
        self.last_send_t = float(now_s)

    def peek_target_gap_m(self, action_gap: float) -> float:
        """Compute the next clipped command gap without mutating throttler state."""
        clipped = max(-1.0, min(1.0, float(action_gap)))
        return max(self.min_gap_m, min(self.max_gap_m, self.gap_cmd_m + clipped * self.action_scale_gap_m))

    def step(
        self,
        action_gap: float,
        now_s: float,
        *,
        suppress_close_below_mm: float | None = None,
    ) -> int | None:
        self.gap_cmd_m = self.peek_target_gap_m(action_gap)
        target_mm = int(round(self.gap_cmd_m * 1000.0))
        if suppress_close_below_mm is not None and target_mm <= float(suppress_close_below_mm):
            return None
        if abs(target_mm - self.last_sent_mm) >= self.deadband_mm and (now_s - self.last_send_t) >= (
            self.min_interval_s - 1e-9
        ):
            self.last_sent_mm = target_mm
            self.last_send_t = float(now_s)
            return target_mm
        return None


@dataclass(frozen=True)
class GuardResult:
    accepted: bool
    q_next: FloatArray
    target_pos_m: FloatArray
    yaw_deg: float
    min_dist_mm: float
    closest_pair: str
    reason: str
    q_substeps: tuple[FloatArray, ...] = ()


class SafetyGuard:
    """Fail-closed per-step Cartesian, joint, IK, and MuJoCo collision guard."""

    def __init__(
        self,
        backend: MujocoCollisionBackend,
        *,
        ws_x_m: tuple[float, float],
        ws_y_m: tuple[float, float],
        z_flange_floor_m: float,
        ws_z_max_m: float,
        air_test_offset_m: float = 0.0,
        action_scale_xyz_m: float = 0.012,
        speed_scale: float = 1.0,
        setpoint_leash_m: float = 0.030,
        spawn_y_max_m: float = 0.095,
        box_cy_m: float = 0.300,
        max_abs_j4_deg: float = MAX_ABS_J4_DEG,
        max_abs_j6_deg: float = 52.0,
        max_step_jump_rad: float = 0.15,
        max_tracking_err_rad: float = DEFAULT_MAX_TRACKING_ERR_RAD,
        max_step_accel_rad: float | None = DEFAULT_MAX_STEP_ACCEL_RAD,
        collision_query_margin_m: float = DEFAULT_COLLISION_QUERY_MARGIN_M,
        max_ik_pos_err_m: float = 0.001,
        max_ik_rot_err_deg: float = 0.5,
        min_clearance_m: float = DEFAULT_RL_MIN_CLEARANCE_M,
        gripper: str = DEFAULT_GRIPPER,
    ) -> None:
        self.gripper_spec = get_gripper_spec(gripper)
        min_clear = float(min_clearance_m)
        if not math.isfinite(min_clear) or min_clear < 0.0:
            raise ValueError(f"min_clearance_m must be finite and >= 0, got {min_clearance_m!r}")
        max_track = float(max_tracking_err_rad)
        if not math.isfinite(max_track) or max_track <= 0.0:
            raise ValueError(f"max_tracking_err_rad must be finite and > 0, got {max_tracking_err_rad!r}")
        query_margin = float(collision_query_margin_m)
        if not math.isfinite(query_margin) or query_margin < 0.0:
            raise ValueError(f"collision_query_margin_m must be finite and >= 0, got {collision_query_margin_m!r}")
        max_accel: float | None = None
        if max_step_accel_rad is not None:
            max_accel = float(max_step_accel_rad)
            if not math.isfinite(max_accel) or max_accel <= 0.0:
                raise ValueError(f"max_step_accel_rad must be finite and > 0, got {max_step_accel_rad!r}")
        self.backend = backend
        self.ws_x_m = (float(ws_x_m[0]), float(ws_x_m[1]))
        self.ws_y_m = (float(ws_y_m[0]), float(ws_y_m[1]))
        self.air_test_offset_m = float(air_test_offset_m)
        self.z_flange_floor_m = float(z_flange_floor_m) + self.air_test_offset_m
        self.ws_z_max_m = float(ws_z_max_m) + self.air_test_offset_m
        self.action_scale_xyz_m = float(action_scale_xyz_m) * float(speed_scale)
        self.setpoint_leash_m = float(setpoint_leash_m)
        self.spawn_y_max_m = float(spawn_y_max_m)
        self.box_cy_m = float(box_cy_m)
        self.max_abs_j4_deg = float(max_abs_j4_deg)
        self.max_abs_j6_deg = float(max_abs_j6_deg)
        self.max_step_jump_rad = float(max_step_jump_rad)
        self.max_tracking_err_rad = max_track
        self.max_step_accel_rad = max_accel
        self.collision_query_margin_m = query_margin
        self.max_ik_pos_err_m = float(max_ik_pos_err_m)
        self.max_ik_rot_err_deg = float(max_ik_rot_err_deg)
        self.min_clearance_m = min_clear

    def _check_substep_clearance(
        self,
        q_sub: FloatArray,
        *,
        gripper_drive: float | None = None,
    ) -> tuple[bool, float, str]:
        """Return ``(colliding, min_distance_m, closest_pair)`` using broad-phase pruning when available."""
        check_margin = getattr(self.backend, "check_all_within_margin", None)
        if callable(check_margin):
            query_m = max(self.min_clearance_m, self.collision_query_margin_m)
            if gripper_drive is None:
                hits = check_margin(q_sub, stage="rl_step", margin_m=query_m)
            else:
                hits = check_margin(q_sub, stage="rl_step", margin_m=query_m, gripper_drive=gripper_drive)
            if not hits:
                return False, query_m, ""
            worst = min(hits, key=lambda c: float(c.min_distance_m))
            return bool(worst.colliding), float(worst.min_distance_m), f"{worst.link_a}<->{worst.link_b}"
        if gripper_drive is None:
            col = self.backend.check(q_sub, stage="rl_step")
        else:
            col = self.backend.check(q_sub, stage="rl_step", gripper_drive=gripper_drive)
        return bool(col.colliding), float(col.min_distance_m), f"{col.link_a}<->{col.link_b}"

    def _cartesian_bounds_error(
        self,
        fk_pos: FloatArray,
        *,
        ee_z_m: float,
        z_start_m: float | None = None,
        block_descent: bool,
        ws_tol_m: float = 1e-3,
        floor_tol_m: float = 1e-4,
        descent_tol_m: float = 5e-4,
        prefix: str = "",
    ) -> str | None:
        x, y, z = float(fk_pos[0]), float(fk_pos[1]), float(fk_pos[2])
        if x < self.ws_x_m[0] - ws_tol_m or x > self.ws_x_m[1] + ws_tol_m:
            return f"{prefix}ws_x_out_{x * 1000:.2f}mm"
        if y < self.ws_y_m[0] - ws_tol_m or y > self.ws_y_m[1] + ws_tol_m:
            return f"{prefix}ws_y_out_{y * 1000:.2f}mm"
        if z < self.z_flange_floor_m - floor_tol_m:
            return f"{prefix}z_below_floor_{z * 1000:.2f}mm<{self.z_flange_floor_m * 1000:.2f}mm"
        if block_descent:
            descent_anchor_z = float(ee_z_m) if z_start_m is None else min(float(ee_z_m), float(z_start_m))
            min_desc_z = max(self.z_flange_floor_m, min(descent_anchor_z, self.ws_z_max_m))
            if z < min_desc_z - descent_tol_m:
                return f"{prefix}z_below_floor_{z * 1000:.2f}mm<{min_desc_z * 1000:.2f}mm"
        if z > self.ws_z_max_m + ws_tol_m:
            return f"{prefix}ws_z_out_{z * 1000:.2f}mm"
        return None

    def validate_step(
        self,
        *,
        action_xyz: NDArray[np.floating[Any]],
        ee_setpoint_m: NDArray[np.floating[Any]],
        ee_pos_m: NDArray[np.floating[Any]],
        q_current_rad: NDArray[np.floating[Any]],
        q_cmd_prev_rad: NDArray[np.floating[Any]] | None = None,
        dq_prev_rad: NDArray[np.floating[Any]] | None = None,
        aligned_yaw_deg: float,
        box_yaw_deg: float,
        block_descent: bool = False,
        interp_substeps: int = 4,
        g2_gap_now_m: float | None = None,
        g2_gap_target_m: float | None = None,
    ) -> GuardResult:
        q_cur = np.asarray(q_current_rad, dtype=np.float64).reshape(6)
        q_start = q_cur if q_cmd_prev_rad is None else np.asarray(q_cmd_prev_rad, dtype=np.float64).reshape(6)
        sp = np.asarray(ee_setpoint_m, dtype=np.float64).reshape(3)
        ee = np.asarray(ee_pos_m, dtype=np.float64).reshape(3)
        a_xyz = np.clip(np.asarray(action_xyz, dtype=np.float64).reshape(3), -1.0, 1.0)
        if int(interp_substeps) < 1:
            return GuardResult(False, q_start, sp, 0.0, -math.inf, "", "invalid_interp_substeps")
        if not (
            np.all(np.isfinite(q_cur))
            and np.all(np.isfinite(q_start))
            and np.all(np.isfinite(sp))
            and np.all(np.isfinite(ee))
            and np.all(np.isfinite(a_xyz))
            and math.isfinite(float(aligned_yaw_deg))
            and math.isfinite(float(box_yaw_deg))
        ):
            return GuardResult(False, q_start, sp, 0.0, -math.inf, "", "non_finite_input")
        if q_cmd_prev_rad is not None:
            track_err = float(np.max(np.abs(q_start - q_cur)))
            if not math.isfinite(track_err) or track_err > self.max_tracking_err_rad:
                return GuardResult(False, q_start, sp, 0.0, -math.inf, "", f"tracking_err_{track_err:.3f}rad")
        dq_prev: FloatArray | None = None
        if dq_prev_rad is not None:
            dq_prev = np.asarray(dq_prev_rad, dtype=np.float64).reshape(6)
            if not np.all(np.isfinite(dq_prev)):
                return GuardResult(False, q_start, sp, 0.0, -math.inf, "", "non_finite_dq_prev")

        try:
            gaps_to_check = self.gripper_spec.sample_clearance_gaps_m(g2_gap_now_m, g2_gap_target_m)
        except ValueError:
            return GuardResult(False, q_start, sp, 0.0, -math.inf, "", "non_finite_g2_gap")

        target = sp + a_xyz * self.action_scale_xyz_m
        target[0] = np.clip(target[0], self.ws_x_m[0], self.ws_x_m[1])
        target[1] = np.clip(target[1], self.ws_y_m[0], self.ws_y_m[1])
        target[2] = np.clip(target[2], self.z_flange_floor_m, self.ws_z_max_m)
        if block_descent:
            target[2] = max(float(target[2]), min(float(ee[2]), self.ws_z_max_m))
        fk_start_pos, _ = self.backend.body_pose_in_base("link6", q_start)
        fk_start_arr = (
            np.asarray(fk_start_pos, dtype=np.float64).reshape(3) if np.all(np.isfinite(fk_start_pos)) else ee.copy()
        )
        z_start_m = float(fk_start_arr[2])

        # Predictive discrete braking envelope: smoothly decelerate before hard workspace/floor
        # boundaries so the joint-acceleration limiter never carries momentum past a limit.
        if dq_prev is not None and self.max_step_accel_rad is not None:
            a_brake_m = 0.16 * self.max_step_accel_rad

            def _brake_axis(val: float, cur: float, lo: float, hi: float) -> float:
                if val < cur:
                    d_lo = max(0.0, cur - lo)
                    v_max = 0.5 * (-a_brake_m + math.sqrt(a_brake_m * a_brake_m + 8.0 * a_brake_m * d_lo))
                    return max(val, cur - v_max)
                if val > cur:
                    d_hi = max(0.0, hi - cur)
                    v_max = 0.5 * (-a_brake_m + math.sqrt(a_brake_m * a_brake_m + 8.0 * a_brake_m * d_hi))
                    return min(val, cur + v_max)
                return val

            target[0] = _brake_axis(float(target[0]), float(fk_start_arr[0]), self.ws_x_m[0], self.ws_x_m[1])
            target[1] = _brake_axis(float(target[1]), float(fk_start_arr[1]), self.ws_y_m[0], self.ws_y_m[1])
            z_lo_brake = (
                max(self.z_flange_floor_m, min(float(ee[2]), z_start_m, self.ws_z_max_m))
                if block_descent
                else self.z_flange_floor_m
            )
            target[2] = _brake_axis(float(target[2]), z_start_m, z_lo_brake, self.ws_z_max_m)
            target[0] = np.clip(target[0], self.ws_x_m[0], self.ws_x_m[1])
            target[1] = np.clip(target[1], self.ws_y_m[0], self.ws_y_m[1])
            target[2] = np.clip(target[2], z_lo_brake, self.ws_z_max_m)

        delta = target - ee
        d_norm = float(np.linalg.norm(delta))
        if d_norm > self.setpoint_leash_m and d_norm > 1e-6:
            target = ee + delta * (self.setpoint_leash_m / d_norm)

        yaw_deg = cable_safe_scheduled_yaw_deg(
            (float(target[0]), float(target[1])),
            aligned_yaw_deg,
            box_yaw_deg,
            spawn_y_max_m=self.spawn_y_max_m,
            box_cy_m=self.box_cy_m,
            max_abs_j6_deg=45.0,
        )
        q_next, pe_m, re_deg = solve_ik_dls(
            self.backend,
            flange_target_matrix(target, yaw_deg),
            q_start,
            max_abs_j4_deg=self.max_abs_j4_deg,
            max_abs_j6_deg=self.max_abs_j6_deg,
        )
        q_next = np.asarray(q_next, dtype=np.float64).reshape(6)
        if not np.all(np.isfinite(q_next)):
            return GuardResult(False, q_start, sp, yaw_deg, -math.inf, "", "ik_non_finite")
        pe_val = float(pe_m)
        re_val = float(re_deg)
        if (
            not math.isfinite(pe_val)
            or not math.isfinite(re_val)
            or pe_val > self.max_ik_pos_err_m
            or re_val > self.max_ik_rot_err_deg
        ):
            return GuardResult(
                False, q_start, sp, yaw_deg, -math.inf, "", f"ik_residual_{pe_val * 1000:.2f}mm_{re_val:.2f}deg"
            )
        if abs(math.degrees(float(q_next[3]))) > self.max_abs_j4_deg + 0.1:
            return GuardResult(
                False, q_start, sp, yaw_deg, -math.inf, "", f"j4_limit_{math.degrees(float(q_next[3])):.1f}deg"
            )
        if abs(math.degrees(float(q_next[5]))) > self.max_abs_j6_deg + 0.1:
            return GuardResult(
                False, q_start, sp, yaw_deg, -math.inf, "", f"j6_limit_{math.degrees(float(q_next[5])):.1f}deg"
            )
        max_jump = float(np.max(np.abs(q_next - q_start)))
        if not math.isfinite(max_jump) or max_jump > self.max_step_jump_rad:
            return GuardResult(False, q_start, sp, yaw_deg, -math.inf, "", f"joint_jump_{max_jump:.3f}rad")

        # Soften abrupt full-speed joint velocity reversals (e.g. grasp-to-lift act_z: -1 -> +1)
        # using uniform scaling of ddq to preserve joint coordination while strictly enforcing
        # both joint acceleration and Cartesian/floor/block_descent bounds.
        if dq_prev is not None and self.max_step_accel_rad is not None:
            dq_raw = q_next - q_start
            ddq = dq_raw - dq_prev
            max_ddq = float(np.max(np.abs(ddq)))
            if max_ddq > self.max_step_accel_rad:
                scale = self.max_step_accel_rad / max_ddq
                dq_clamped = dq_prev + ddq * scale
                q_cand = q_start + dq_clamped
                fk_cand, _ = self.backend.body_pose_in_base("link6", q_cand)
                fk_cand_arr = np.asarray(fk_cand, dtype=np.float64).reshape(3)
                if not np.all(np.isfinite(fk_cand_arr)):
                    return GuardResult(False, q_start, sp, yaw_deg, -math.inf, "", "clamped_fk_non_finite")
                bounds_err = self._cartesian_bounds_error(
                    fk_cand_arr,
                    ee_z_m=float(ee[2]),
                    z_start_m=z_start_m,
                    block_descent=block_descent,
                    prefix="clamped_",
                )
                if bounds_err is not None:
                    return GuardResult(False, q_start, sp, yaw_deg, -math.inf, "", bounds_err)
                q_next = q_cand
                if abs(math.degrees(float(q_next[3]))) > self.max_abs_j4_deg + 0.1:
                    return GuardResult(
                        False, q_start, sp, yaw_deg, -math.inf, "", f"j4_limit_{math.degrees(float(q_next[3])):.1f}deg"
                    )
                if abs(math.degrees(float(q_next[5]))) > self.max_abs_j6_deg + 0.1:
                    return GuardResult(
                        False, q_start, sp, yaw_deg, -math.inf, "", f"j6_limit_{math.degrees(float(q_next[5])):.1f}deg"
                    )
                clamped_jump = float(np.max(np.abs(q_next - q_start)))
                if not math.isfinite(clamped_jump) or clamped_jump > self.max_step_jump_rad:
                    return GuardResult(False, q_start, sp, yaw_deg, -math.inf, "", f"joint_jump_{clamped_jump:.3f}rad")
                clamped_ddq = float(np.max(np.abs((q_next - q_start) - dq_prev)))
                if not math.isfinite(clamped_ddq) or clamped_ddq > self.max_step_accel_rad + 1e-9:
                    return GuardResult(False, q_start, sp, yaw_deg, -math.inf, "", f"joint_accel_{clamped_ddq:.4f}rad")
                target = fk_cand_arr

        # Validate every linearly interpolated servo substep that will actually be transmitted.
        min_d_mm = math.inf
        closest_pair = ""
        substeps: list[FloatArray] = []
        n_sub = int(interp_substeps)
        for sub in range(1, n_sub + 1):
            alpha = sub / n_sub
            q_sub = (1.0 - alpha) * q_start + alpha * q_next
            if not np.all(np.isfinite(q_sub)):
                return GuardResult(False, q_start, sp, yaw_deg, -math.inf, "", f"substep_{sub}_non_finite")
            if abs(math.degrees(float(q_sub[3]))) > self.max_abs_j4_deg + 0.1:
                return GuardResult(
                    False,
                    q_start,
                    sp,
                    yaw_deg,
                    -math.inf,
                    "",
                    f"substep_{sub}_j4_limit_{math.degrees(float(q_sub[3])):.1f}deg",
                )
            if abs(math.degrees(float(q_sub[5]))) > self.max_abs_j6_deg + 0.1:
                return GuardResult(
                    False,
                    q_start,
                    sp,
                    yaw_deg,
                    -math.inf,
                    "",
                    f"substep_{sub}_j6_limit_{math.degrees(float(q_sub[5])):.1f}deg",
                )
            fk_sub, _ = self.backend.body_pose_in_base("link6", q_sub)
            fk_arr = np.asarray(fk_sub, dtype=np.float64).reshape(3)
            if not np.all(np.isfinite(fk_arr)):
                return GuardResult(False, q_start, sp, yaw_deg, -math.inf, "", f"substep_{sub}_fk_non_finite")
            sub_bounds_err = self._cartesian_bounds_error(
                fk_arr,
                ee_z_m=float(ee[2]),
                z_start_m=z_start_m,
                block_descent=block_descent,
                prefix=f"substep_{sub}_",
            )
            if sub_bounds_err is not None:
                return GuardResult(False, q_start, sp, yaw_deg, -math.inf, "", sub_bounds_err)
            min_req_m = self.min_clearance_m
            if gaps_to_check:
                for g_m in gaps_to_check:
                    colliding, min_dist_m, pair = self._check_substep_clearance(
                        q_sub,
                        gripper_drive=self.gripper_spec.gap_m_to_sim_drive(g_m),
                    )
                    if not math.isfinite(min_dist_m):
                        return GuardResult(
                            False, q_start, sp, yaw_deg, -math.inf, "", f"substep_{sub}_collision_non_finite"
                        )
                    d_mm = float(min_dist_m) * 1000.0
                    if d_mm < min_d_mm:
                        min_d_mm = d_mm
                        closest_pair = pair
                    if colliding or float(min_dist_m) < min_req_m:
                        return GuardResult(
                            False,
                            q_start,
                            sp,
                            yaw_deg,
                            d_mm,
                            pair,
                            f"substep_{sub}_gap{g_m * 1000:.0f}mm_clearance_{d_mm:.2f}mm<{min_req_m * 1000:.1f}mm_{pair}",
                        )
            else:
                colliding, min_dist_m, pair = self._check_substep_clearance(q_sub)
                if not math.isfinite(min_dist_m):
                    return GuardResult(
                        False, q_start, sp, yaw_deg, -math.inf, "", f"substep_{sub}_collision_non_finite"
                    )
                d_mm = float(min_dist_m) * 1000.0
                if d_mm < min_d_mm:
                    min_d_mm = d_mm
                    closest_pair = pair
                if colliding or float(min_dist_m) < min_req_m:
                    return GuardResult(
                        False,
                        q_start,
                        sp,
                        yaw_deg,
                        d_mm,
                        pair,
                        f"substep_{sub}_clearance_{d_mm:.2f}mm<{min_req_m * 1000:.1f}mm_{pair}",
                    )
            substeps.append(q_sub)
        return GuardResult(True, q_next, target, yaw_deg, min_d_mm, closest_pair, "ok", tuple(substeps))


def _compute_yaw_pair_deg(
    cube_xy_obs_m: tuple[float, float],
    cube_yaw_obs_deg: float,
    box_center_xy_m: tuple[float, float],
    carry_j6_clamp_deg: float = 35.0,
) -> tuple[float, float]:
    aligned = choose_symmetric_yaw_deg(cube_yaw_obs_deg, cube_xy_obs_m)
    j1_cube_deg = math.degrees(math.atan2(cube_xy_obs_m[1], cube_xy_obs_m[0]))
    j6_pick = max(-carry_j6_clamp_deg, min(carry_j6_clamp_deg, j1_cube_deg - aligned))
    box_j1_deg = math.degrees(math.atan2(box_center_xy_m[1], box_center_xy_m[0]))
    return aligned, box_j1_deg - j6_pick


def _read_currents_a(arm: Any, js_efforts: Any) -> list[float]:
    raw_cur = getattr(arm, "currents", None)
    if raw_cur is not None and len(raw_cur) >= 6:
        vals = [float(v) for v in raw_cur[:6]]
        if all(math.isfinite(v) for v in vals):
            return vals
    if js_efforts is not None and len(js_efforts) >= 6:
        return [float(v) for v in js_efforts[:6]]
    return [0.0] * 6


def _send_g2_async(arm: Any, pos_mm: int, *, speed_mm_s: int = G2_DEFAULT_SPEED_MM_S, force_pct: int = 50) -> int:
    code = arm.set_gripper_g2_position(
        int(pos_mm),
        speed=int(speed_mm_s),
        force=int(force_pct),
        wait=False,
        wait_motion=False,
        check_baud=False,
    )
    return int(code)


def _summarize_rl_trials(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)
    live_results = [r for r in results if r.get("mode") == "live"]
    live_total = len(live_results)
    passed = sum(
        1
        for r in live_results
        if r.get("status") == "completed"
        and r.get("ever_over_box") is True
        and r.get("grasp_detected") is True
        and r.get("release_detected") is True
        and r.get("spawn_zone_cleared") is True
    )
    rate = (passed / live_total) if live_total > 0 else 0.0
    motion_vals = [float(r["motion_cycle_s"]) for r in results if r.get("motion_cycle_s") is not None]
    step_vals = [float(r["steps"]) for r in results if r.get("steps") is not None]
    return {
        "total_trials": total,
        "live_trials": live_total,
        "passed_trials": passed,
        "success_rate": round(rate, 4),
        "mean_motion_cycle_s": round(float(np.mean(motion_vals)), 3) if motion_vals else None,
        "mean_steps": round(float(np.mean(step_vals)), 2) if step_vals else None,
        "passed_20_95": total >= 20 and live_total == total and rate >= 0.95,
        "in_box_verification": "proxy_only_manual_check_required",
    }


def _send_servo_substeps(
    arm: Any,
    q_substeps: Sequence[FloatArray],
    *,
    sub_dt: float,
    next_tick_t: float | None,
    g2_sent_mm: int | None,
    g2_servo_speed_mm_s: int,
    clock_fn: Callable[[], float] = time.perf_counter,
    sleep_until_fn: Callable[[float], None] = _sleep_until,
    g2_sender_fn: Callable[..., int] = _send_g2_async,
) -> tuple[float | None, str | None]:
    """Emit 100 Hz ``servo_j`` substeps without back-to-back burst sends after an overrun."""
    now = clock_fn()
    if next_tick_t is None or (now - next_tick_t) > sub_dt:
        next_tick_t = now
    last_send_t: float | None = None
    for sub, q_sub in enumerate(q_substeps, start=1):
        now = clock_fn()
        if last_send_t is not None and next_tick_t <= now:
            # Reschedule past any expired slot while guaranteeing >= sub_dt after the last send.
            next_tick_t = max(now, last_send_t + sub_dt)
        sleep_until_fn(next_tick_t)
        send_t = clock_fn()
        sc = int(arm.set_servo_angle_j(angles=q_sub.tolist(), is_radian=True))
        last_send_t = send_t
        next_tick_t = max(next_tick_t + sub_dt, send_t + sub_dt)
        if sc != 0:
            return next_tick_t, f"set_servo_angle_j_code_{sc}"
        if sub == 1 and g2_sent_mm is not None:
            gc = g2_sender_fn(arm, g2_sent_mm, speed_mm_s=g2_servo_speed_mm_s)
            if gc != 0:
                return next_tick_t, f"g2_cmd_code_{gc}"
    return next_tick_t, None


def _read_live_gripper_gap_m(arm: Any, *, label: str, gripper_io: Sim2RealGripperIO) -> float:
    if gripper_io.spec.name == "gripper_g2":
        return _read_live_g2_gap_m(arm, label=label)
    st = gripper_io.read_status_readonly(arm)
    return gripper_io.spec.clamp_gap_m(st.gap_mm / 1000.0)


def _read_live_g2_gap_m(arm: Any, *, label: str) -> float:
    g_code, g_mm = arm.get_gripper_g2_position(check_baud=False)
    if int(g_code) != 0:
        raise RuntimeError(f"get_gripper_g2_position failed before {label}: {g_code}")
    try:
        gap_mm = float(g_mm)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"invalid G2 gap before {label}: {g_mm!r}") from exc
    if not math.isfinite(gap_mm):
        raise RuntimeError(f"non-finite G2 gap before {label}: {g_mm!r}")
    return max(0.0, min(G2_OPEN_GAP_M, gap_mm / 1000.0))


def _open_g2_checked(
    arm: Any,
    backend: MujocoCollisionBackend,
    *,
    target_pos_mm: float = 84.0,
    speed_mm_s: int = G2_DEFAULT_SPEED_MM_S,
    force: int = 50,
    min_clearance_m: float = MIN_COLLISION_CLEARANCE_M,
    label: str,
    gripper_io: Sim2RealGripperIO | None = None,
    speed_percent: float | None = None,
    force_percent: float | None = None,
) -> float:
    io = create_gripper_io("gripper_g2") if gripper_io is None else gripper_io
    spec = io.spec
    js_code, js = arm.get_joint_states(is_radian=True, num=3)
    if int(js_code) != 0:
        raise RuntimeError(f"get_joint_states failed before {label}: {js_code}")
    q_now = np.asarray(js[0][:6], dtype=np.float64)
    gap_now_m = _read_live_gripper_gap_m(arm, label=label, gripper_io=io)
    target_gap_m = spec.clamp_gap_m(float(target_pos_mm) / 1000.0)
    check_gripper_gap_sweep_clearance(
        backend,
        q_now,
        gap_now_m,
        target_gap_m,
        label=label,
        min_clearance_m=min_clearance_m,
        gripper=spec.name,
    )
    if spec.name == "gripper_g2":
        _move_g2(arm, pos_mm=target_pos_mm, speed_mm_s=speed_mm_s, force=force, require_reached=True)
    else:
        io.move_gap_blocking(
            arm,
            pos_mm=target_pos_mm,
            speed_percent=spec.default_speed_percent if speed_percent is None else float(speed_percent),
            force_percent=spec.default_force_percent if force_percent is None else float(force_percent),
            require_reached=True,
        )
    return _read_live_gripper_gap_m(arm, label=f"{label}_confirm", gripper_io=io)


def _movej_checked(
    arm: Any,
    backend: MujocoCollisionBackend,
    q_target: FloatArray,
    *,
    speed_rad_s: float = DEFAULT_MOVEJ_SPEED_RAD_S,
    min_clearance_m: float = MIN_COLLISION_CLEARANCE_M,
    label: str,
    g2_gap_m: float | None = None,
    gripper_io: Sim2RealGripperIO | None = None,
) -> None:
    io = create_gripper_io("gripper_g2") if gripper_io is None else gripper_io
    spec = io.spec
    js_code, js = arm.get_joint_states(is_radian=True, num=3)
    if int(js_code) != 0:
        raise RuntimeError(f"get_joint_states failed before {label}: {js_code}")
    q_now = np.asarray(js[0][:6], dtype=np.float64)
    gap_m = (
        _read_live_gripper_gap_m(arm, label=label, gripper_io=io) if g2_gap_m is None else spec.clamp_gap_m(g2_gap_m)
    )
    drive = spec.gap_m_to_sim_drive(gap_m)
    check_segment_clearance(
        backend,
        q_now,
        q_target,
        label=label,
        min_clearance_m=min_clearance_m,
        gripper_drives=(drive,),
    )
    code = int(arm.set_servo_angle(angle=q_target.tolist(), speed=speed_rad_s, is_radian=True, wait=True))
    if code != 0:
        raise RuntimeError(f"MoveJ {label} failed with code={code}")


def _assert_live_arm_healthy(arm: Any) -> None:
    err = int(getattr(arm, "error_code", 0) or 0)
    state = int(getattr(arm, "state", -1))
    if err != 0:
        raise RuntimeError(f"controller fault during RL servo loop: error_code={err}, state={state}")
    if state not in REPORT_READY_STATES:
        raise RuntimeError(f"controller left ready state during RL servo loop: state={state}")


def _run_dry_run_check(
    *,
    actor: MLPModel,
    cfg: dict[str, Any],
    guard: SafetyGuard,
    backend: MujocoCollisionBackend,
    box_spec: BoxTaskSpec,
    policy_start_pos: tuple[float, float, float],
    air_offset_m: float,
    pad_center_below_link6_m: float,
    z_release_tip_m: float,
    q_arm: FloatArray,
    g2_gap_mm: float,
    g2_status: int,
    det: CubeDetection,
    device: str,
    speed_scale: float = 1.0,
    scan_flange_pos_m: tuple[float, float, float] = SCAN_FLANGE_POS_M,
) -> dict[str, Any]:
    _ = g2_status  # Live/air-test opens G2 to 84 mm (stopped) at scan before starting policy.
    if (
        det.valid
        and det.cube_center_base_m is not None
        and det.cube_top_z_m is not None
        and det.cube_yaw_deg is not None
    ):
        cube_xy_obs = (float(det.cube_center_base_m[0]), float(det.cube_center_base_m[1]))
        cube_top_z_obs = float(det.cube_top_z_m)
        cube_yaw_obs = float(det.cube_yaw_deg)
    else:
        cube_xy_obs = (0.35, -0.05)
        cube_top_z_obs = DEFAULT_DESK_Z_M + box_spec.cube_size_m
        cube_yaw_obs = 0.0

    grip_spec = guard.gripper_spec
    gap_cur_m = grip_spec.clamp_gap_m(float(g2_gap_mm) / 1000.0)
    q_scan, pe_s, re_s = solve_ik_dls(backend, flange_target_matrix(scan_flange_pos_m, 0.0), q_arm)
    q_scan = validate_ik_solution(q_scan, pe_s, re_s, label="dry-run SCAN", max_pos_err_m=0.001, max_rot_err_deg=0.3)
    check_start_scan = check_segment_clearance(
        backend,
        q_arm,
        q_scan,
        label="start->scan",
        min_clearance_m=MIN_COLLISION_CLEARANCE_M,
        gripper_drives=(grip_spec.gap_m_to_sim_drive(gap_cur_m),),
    )
    check_open_g2 = check_gripper_gap_sweep_clearance(
        backend,
        q_scan,
        gap_cur_m,
        grip_spec.policy_open_gap_m,
        label="initial_g2_open",
        min_clearance_m=MIN_COLLISION_CLEARANCE_M,
        gripper=grip_spec.name,
    )

    aligned_yaw, box_yaw = _compute_yaw_pair_deg(cube_xy_obs, cube_yaw_obs, box_spec.box_center_xy_m)
    start_yaw = cable_safe_scheduled_yaw_deg(
        (policy_start_pos[0], policy_start_pos[1]),
        aligned_yaw,
        box_yaw,
        spawn_y_max_m=guard.spawn_y_max_m,
        box_cy_m=guard.box_cy_m,
        max_abs_j6_deg=45.0,
    )
    q_pstart, pe_p, re_p = solve_ik_dls(
        backend, flange_target_matrix(policy_start_pos, start_yaw), q_scan, max_abs_j6_deg=52.0
    )
    q_pstart = validate_ik_solution(
        q_pstart, pe_p, re_p, label="dry-run policy start", max_pos_err_m=0.001, max_rot_err_deg=0.3
    )
    check_pstart = check_segment_clearance(
        backend,
        q_scan,
        q_pstart,
        label="scan->policy_start",
        min_clearance_m=MIN_COLLISION_CLEARANCE_M,
        gripper_drives=(grip_spec.gap_m_to_sim_drive(grip_spec.policy_open_gap_m),),
    )
    ee_pstart, _ = backend.body_pose_in_base("link6", q_pstart)
    ee_pstart_obs = ee_pstart - np.array([0.0, 0.0, float(air_offset_m)], dtype=np.float64)
    box_rel = (box_spec.box_center_xy_m[0], box_spec.box_center_xy_m[1], z_release_tip_m)
    obs = build_policy_obs(
        q_arm_rad=q_pstart,
        qd_arm_rad_s=np.zeros(6, dtype=np.float64),
        ee_pos_m=ee_pstart_obs,
        ee_vel_m_s=np.zeros(3, dtype=np.float64),
        g2_gap_mm=G2_OPEN_GAP_M * 1000.0,
        g2_status=G2_STATUS_STOPPED,
        cube_xy_obs_m=cube_xy_obs,
        cube_top_z_obs_m=cube_top_z_obs,
        box_release_pos_m=box_rel,
        prev_action=np.zeros(4, dtype=np.float64),
        pad_center_below_link6_m=pad_center_below_link6_m,
        cube_size_m=box_spec.cube_size_m,
    )
    # Warmup + latency benchmark on CPU/GPU.
    _ = infer_action_deterministic(actor, obs, device=device)
    times_ms: list[float] = []
    act = np.zeros(4, dtype=np.float64)
    for _ in range(20):
        t0 = time.perf_counter()
        act = infer_action_deterministic(actor, obs, device=device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    dry_throttler = G2CommandThrottler(
        initial_gap_m=G2_OPEN_GAP_M,
        action_scale_gap_m=float(cfg["environment"].get("action_scale_gap_m", 0.008)) * float(speed_scale),
    )
    dry_target_gap_m = dry_throttler.peek_target_gap_m(float(act[3]))
    gr = guard.validate_step(
        action_xyz=act[:3],
        ee_setpoint_m=ee_pstart,
        ee_pos_m=ee_pstart,
        q_current_rad=q_pstart,
        q_cmd_prev_rad=q_pstart.copy(),
        dq_prev_rad=np.zeros(6, dtype=np.float64),
        aligned_yaw_deg=aligned_yaw,
        box_yaw_deg=box_yaw,
        block_descent=False,
        g2_gap_now_m=G2_OPEN_GAP_M,
        g2_gap_target_m=dry_target_gap_m,
    )
    return {
        "cube_valid": bool(det.valid),
        "cube_reason": str(det.reason),
        "cube_obs_mm": [round(cube_xy_obs[0] * 1000.0, 2), round(cube_xy_obs[1] * 1000.0, 2)],
        "aligned_yaw_deg": round(aligned_yaw, 2),
        "start_yaw_deg": round(start_yaw, 2),
        "box_yaw_deg": round(box_yaw, 2),
        "start_to_scan_min_dist_mm": round(check_start_scan.min_dist_mm, 2),
        "scan_open_g2_min_dist_mm": round(check_open_g2.min_dist_mm, 2),
        "scan_to_pstart_min_dist_mm": round(check_pstart.min_dist_mm, 2),
        "obs_dim": int(obs.shape[0]),
        "obs_min": round(float(obs.min()), 4),
        "obs_max": round(float(obs.max()), 4),
        "first_action": [round(float(v), 4) for v in act],
        "actor_infer_mean_ms": round(float(np.mean(times_ms)), 3),
        "actor_infer_max_ms": round(float(np.max(times_ms)), 3),
        "guard_accepted": gr.accepted,
        "guard_reason": gr.reason,
        "guard_target_pos_mm": [round(float(v) * 1000.0, 3) for v in gr.target_pos_m],
        "guard_min_dist_mm": round(gr.min_dist_mm, 2) if math.isfinite(gr.min_dist_mm) else None,
        "ctrl_dt_s": float(cfg["environment"].get("ctrl_dt", 0.04)),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--gripper", choices=SUPPORTED_GRIPPERS, default=DEFAULT_GRIPPER)
    parser.add_argument("--camera", choices=SUPPORTED_CAMERAS, default=DEFAULT_CAMERA)
    parser.add_argument("--camera-res", default=None, help="Camera resolution WxH (default: 848x480)")
    parser.add_argument(
        "--desk-z-mm",
        type=float,
        default=None,
        help="Override nominal tabletop Z in base frame (mm); defaults to camera preset or checkpoint config",
    )
    parser.add_argument("--mode", choices=("dry-run", "air-test", "live"), default="dry-run")
    parser.add_argument("--confirm-motion", action="store_true", help="Required for air-test and live")
    parser.add_argument("--apply-controller-params", action="store_true")
    parser.add_argument("--collision-sensitivity", type=int, default=RECOMMENDED_COLLISION_SENSITIVITY)
    parser.add_argument("--ip", default=DEFAULT_IP)
    parser.add_argument("--expected-sn", default=DEFAULT_EXPECTED_SN)
    parser.add_argument("--kinematics-yaml", type=Path, default=None)
    parser.add_argument("--camera-sn", default=DEFAULT_CAMERA_SN)
    parser.add_argument("--calib", type=Path, default=None)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--inter-trial-wait-s", type=float, default=0.0)
    parser.add_argument("--speed-scale", type=float, default=1.0)
    parser.add_argument("--gripper-speed-pct", type=float, default=None)
    parser.add_argument("--gripper-force-pct", type=float, default=None)
    parser.add_argument("--robotiq-gpo-open", type=int, default=None)
    parser.add_argument("--robotiq-gpo-closed", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--min-clearance-mm", type=float, default=DEFAULT_RL_MIN_CLEARANCE_MM)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "outputs/rl_live",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.mode in ("air-test", "live") and not args.confirm_motion:
        raise SystemExit(f"Refusing --mode {args.mode} without explicit --confirm-motion")
    if args.apply_controller_params:
        if args.mode == "dry-run":
            raise SystemExit("Refusing --apply-controller-params in read-only --mode dry-run")
        if not args.confirm_motion:
            raise SystemExit("Refusing --apply-controller-params without --confirm-motion")
        if not args.expected_sn:
            raise SystemExit("Refusing --apply-controller-params without --expected-sn")
    if not (0.1 <= float(args.speed_scale) <= 1.0):
        raise SystemExit("--speed-scale must be within [0.1, 1.0]")
    if not args.ip:
        raise SystemExit("--ip is required to connect to a real robot")
    if args.mode in ("air-test", "live") and not args.expected_sn:
        raise SystemExit("--expected-sn is required for air-test and live modes")
    if int(args.trials) < 1:
        raise SystemExit("--trials must be >= 1")
    if int(args.max_steps) < 1:
        raise SystemExit("--max-steps must be >= 1")
    if not math.isfinite(float(args.min_clearance_mm)) or float(args.min_clearance_mm) < 0.0:
        raise SystemExit("--min-clearance-mm must be finite and >= 0")
    if not math.isfinite(float(args.inter_trial_wait_s)) or float(args.inter_trial_wait_s) < 0.0:
        raise SystemExit("--inter-trial-wait-s must be finite and >= 0")
    if args.desk_z_mm is not None and not math.isfinite(float(args.desk_z_mm)):
        raise SystemExit("--desk-z-mm must be finite")

    grip_spec = get_gripper_spec(args.gripper)
    cam_spec = get_camera_spec(args.camera)
    cam_res = parse_camera_res(args.camera_res, camera=cam_spec.name)
    gripper_io = create_gripper_io(
        grip_spec.name,
        robotiq_gpo_open=args.robotiq_gpo_open,
        robotiq_gpo_closed=args.robotiq_gpo_closed,
    )
    gripper_base_speed_pct = (
        float(args.gripper_speed_pct) if args.gripper_speed_pct is not None else grip_spec.default_speed_percent
    )
    gripper_force_pct = (
        float(args.gripper_force_pct) if args.gripper_force_pct is not None else grip_spec.default_force_percent
    )
    gripper_servo_speed_pct = max(10.0, min(100.0, gripper_base_speed_pct * float(args.speed_scale)))

    air_offset_m = AIR_TEST_Z_OFFSET_M if args.mode == "air-test" else 0.0
    run_dir = args.out_dir / f"{args.mode}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)

    actor, cfg = load_actor_only(args.checkpoint, device=args.device)
    env_cfg = cfg["environment"]
    ctrl_dt = float(env_cfg.get("ctrl_dt", 0.04))
    if args.desk_z_mm is not None:
        z_desk_nominal = float(args.desk_z_mm) / 1000.0
    elif cam_spec.desk_z_nominal_m is not None:
        z_desk_nominal = float(cam_spec.desk_z_nominal_m)
    else:
        z_desk_nominal = float(env_cfg.get("z_desk_m", DEFAULT_DESK_Z_M))
    box_spec = BoxTaskSpec.from_packaging_yaml()
    urdf_path = compose_calibrated_urdf(
        args.expected_sn, kinematics_yaml=args.kinematics_yaml, gripper=grip_spec.name, camera=cam_spec.name
    )
    model_info = {
        "gripper": grip_spec.name,
        "camera": cam_spec.name,
        "camera_res": list(cam_res),
        "z_desk_nominal_mm": round(z_desk_nominal * 1000.0, 3),
        "urdf_path": str(urdf_path),
        "kinematics_calibrated": args.kinematics_yaml is not None,
        "kinematics_yaml": None if args.kinematics_yaml is None else str(Path(args.kinematics_yaml).resolve()),
    }
    drive_z = urdf_drive_joint_z_from_link6(urdf_path, gripper=grip_spec.name)
    pad_center_below_m, tip_below_cube_m = gripper_pad_heights_below_link6_m(
        box_spec.cube_size_m, drive_z_from_link6_m=drive_z, gripper=grip_spec.name
    )
    rim_z = box_spec.rim_z_m(z_desk_nominal)
    cube_tip_clearance_m = float(env_cfg.get("cube_tip_clearance_m", 0.005))
    z_flange_floor = z_desk_nominal + cube_tip_clearance_m + tip_below_cube_m
    z_release_flange = max(rim_z + box_spec.release_bottom_clearance_m + tip_below_cube_m + 0.005, 0.385)
    z_release_tip = z_release_flange - pad_center_below_m
    scan_policy_pos = tuple(float(v) for v in env_cfg.get("scan_flange_pos_m", [0.320, 0.000, 0.380]))
    policy_start_pos = (scan_policy_pos[0], scan_policy_pos[1], scan_policy_pos[2] + air_offset_m)
    ws_x = tuple(float(v) for v in env_cfg.get("workspace_x_m", [0.220, 0.540]))
    ws_y = tuple(float(v) for v in env_cfg.get("workspace_y_m", [-0.250, 0.350]))
    ws_z_max = float(env_cfg.get("workspace_z_max_m", 0.440))
    cfg_spawn_x = tuple(float(v) for v in env_cfg.get("spawn_x_range_m", SPAWN_X_RANGE_M))
    cfg_spawn_y = tuple(float(v) for v in env_cfg.get("spawn_y_range_m", SPAWN_Y_RANGE_M))
    spawn_x_range = (max(SPAWN_X_RANGE_M[0], cfg_spawn_x[0]), min(SPAWN_X_RANGE_M[1], cfg_spawn_x[1]))
    spawn_y_range = (max(SPAWN_Y_RANGE_M[0], cfg_spawn_y[0]), min(SPAWN_Y_RANGE_M[1], cfg_spawn_y[1]))

    t_link6_cam, loaded_calib = resolve_wrist_camera_extrinsic(
        urdf_path,
        args.calib,
        camera=cam_spec.name,
        expected_camera_sn=args.camera_sn,
        expected_robot_sn=args.expected_sn,
        require_robot_sn=(args.mode in ("air-test", "live")),
    )

    backend = build_collision_backend(
        urdf_path,
        z_desk_m=z_desk_nominal,
        box_spec=box_spec,
        include_box=True,
        gripper_drive_rad=grip_spec.gap_m_to_sim_drive(box_spec.cube_size_m),
        gripper=grip_spec.name,
    )
    guard = SafetyGuard(
        backend,
        ws_x_m=(ws_x[0], ws_x[1]),
        ws_y_m=(ws_y[0], ws_y[1]),
        z_flange_floor_m=z_flange_floor,
        ws_z_max_m=ws_z_max,
        air_test_offset_m=air_offset_m,
        action_scale_xyz_m=float(env_cfg.get("action_scale_xyz_m", 0.012)),
        speed_scale=float(args.speed_scale),
        setpoint_leash_m=float(env_cfg.get("setpoint_leash_m", 0.030)),
        spawn_y_max_m=float(spawn_y_range[1]),
        box_cy_m=box_spec.box_center_xy_m[1],
        min_clearance_m=float(args.min_clearance_mm) / 1000.0,
        gripper=grip_spec.name,
    )
    perceptor = TabletopCubePerceptor(
        CubePerceptionConfig(
            desk_z_prior_m=z_desk_nominal,
            spawn_x_range_m=spawn_x_range,
            spawn_y_range_m=spawn_y_range,
            red_sat_min=cam_spec.red_sat_min,
            ransac_thresh_m=cam_spec.ransac_thresh_m,
            min_depth_m=cam_spec.min_depth_m,
        )
    )

    from xarm.wrapper import XArmAPI

    arm = XArmAPI(args.ip, do_not_open=False, is_radian=True, baud_checkset=False)
    motion_session_active = False
    try:
        disable_modbus_baud_autocheck(arm)
        time.sleep(0.3)
        status_before = _check_arm_and_gripper_readonly(arm, args.expected_sn, gripper_io=gripper_io)
        q_cur = np.asarray(status_before["q_rad"], dtype=np.float64)
        print(f"[PRECHECK] SN={status_before['sn']} state={status_before['state']} err={status_before['error_code']}")
        print(
            f"[PRECHECK] gripper={grip_spec.name} urdf={urdf_path.name} "
            f"calibrated={model_info['kinematics_calibrated']} "
            f"gap={status_before['gripper_gap_mm']}mm status={status_before['gripper_status']} "
            f"activated={status_before['gripper_activated']} "
            f"ckpt={args.checkpoint.name} mode={args.mode} speed_scale={args.speed_scale}"
        )

        status_after_params: dict[str, Any] | None = None
        if args.apply_controller_params:
            motion_session_active = True
            tool_load_kg, tool_com_mm = combined_tool_payload(grip_spec.name, cam_spec.name)
            print(
                f"[PARAMS] Updating tcp_load -> {tool_load_kg} kg "
                f"{list(tool_com_mm)}, collision_sensitivity -> {args.collision_sensitivity}"
            )
            status_after_params = _apply_controller_params(
                arm,
                mass_kg=tool_load_kg,
                com_mm=tool_com_mm,
                col_sens=args.collision_sensitivity,
            )
            print(f"[PARAMS OK] {json.dumps(status_after_params)}")

        cam_ctx: Any = (
            OrbbecCamera(serial=args.camera_sn, color_res=cam_res, depth_res=cam_res, fps=30, ae_reference=1)
            if cam_spec.name == "gemini_305"
            else RealSenseCamera(serial=args.camera_sn, color_res=cam_res, depth_res=cam_res, fps=30)
        )
        with cam_ctx as cam:
            if cam_spec.name == "d435":
                verify_live_d435_calibration(cam, loaded_calib, expected_camera_sn=args.camera_sn)
            else:
                verify_live_camera_calibration(
                    cam, loaded_calib, camera=cam_spec.name, expected_camera_sn=args.camera_sn
                )
            if args.mode == "dry-run":
                js_code, js = arm.get_joint_states(is_radian=True, num=3)
                if int(js_code) != 0:
                    raise RuntimeError(f"get_joint_states failed: {js_code}")
                q_arm = np.asarray(js[0][:6], dtype=np.float64)
                ee_pos, ee_rot = backend.body_pose_in_base("link6", q_arm)
                t_base_l6 = np.eye(4, dtype=np.float64)
                t_base_l6[:3, :3] = ee_rot
                t_base_l6[:3, 3] = ee_pos
                det, rgb, depth_m, _ = perceptor.capture_and_detect(
                    cam, t_base_l6 @ t_link6_cam, warmup=cam_spec.scan_warmup_frames, samples=3
                )
                _save_frame(run_dir / "dry_run_frame.npz", rgb, depth_m, det)
                if det.valid:
                    z_desk_eff = reconcile_perceived_desk_z_m(
                        det,
                        z_desk_nominal_m=z_desk_nominal,
                        min_clearance_m=guard.min_clearance_m,
                    )
                    rim_z, z_flange_floor, z_release_flange, z_release_tip = sync_desk_height(
                        backend,
                        guard,
                        box_spec,
                        z_desk_m=z_desk_eff,
                        cube_tip_clearance_m=cube_tip_clearance_m,
                        pad_center_below_m=pad_center_below_m,
                        tip_below_cube_m=tip_below_cube_m,
                    )
                dry_report = _run_dry_run_check(
                    actor=actor,
                    cfg=cfg,
                    guard=guard,
                    backend=backend,
                    box_spec=box_spec,
                    policy_start_pos=policy_start_pos,
                    air_offset_m=air_offset_m,
                    pad_center_below_link6_m=pad_center_below_m,
                    z_release_tip_m=z_release_tip,
                    q_arm=q_arm,
                    g2_gap_mm=float(status_before["gripper_gap_mm"]),
                    g2_status=int(status_before["gripper_status"]),
                    det=det,
                    device=args.device,
                    speed_scale=float(args.speed_scale),
                    scan_flange_pos_m=cam_spec.scan_flange_pos_m,
                )
                summary = {
                    "mode": "dry-run",
                    "checkpoint": str(args.checkpoint.resolve()),
                    "model": model_info,
                    "status_before": status_before,
                    "dry_run": dry_report,
                }
                (run_dir / "summary.json").write_text(
                    json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                )
                print("[DRY_RUN]", json.dumps(dry_report, ensure_ascii=False))
                if not dry_report["cube_valid"]:
                    raise RuntimeError(f"dry-run cube perception failed: {dry_report['cube_reason']}")
                if not dry_report["guard_accepted"]:
                    raise RuntimeError(f"dry-run safety guard rejected first action: {dry_report['guard_reason']}")
                return

            # Motion modes (air-test / live): strictly requires --confirm-motion (checked above).
            motion_session_active = True
            prepare_arm_for_motion(arm, mode=MODE_POSITION)
            q_scan, pe_s, re_s = solve_ik_dls(backend, flange_target_matrix(cam_spec.scan_flange_pos_m, 0.0), q_cur)
            q_scan = validate_ik_solution(q_scan, pe_s, re_s, label="SCAN", max_pos_err_m=0.001, max_rot_err_deg=0.3)
            _movej_checked(arm, backend, q_scan, label="start->scan", g2_gap_m=None, gripper_io=gripper_io)
            if grip_spec.name != "gripper_g2":
                gripper_io.prepare_for_motion(
                    arm,
                    check_full_stroke_cb=lambda: check_gripper_gap_sweep_clearance(
                        backend,
                        q_scan,
                        0.0,
                        grip_spec.open_gap_m,
                        label="gripper_activate_full_stroke",
                        min_clearance_m=MIN_COLLISION_CLEARANCE_M,
                        gripper=grip_spec.name,
                    ),
                )
            try:
                _open_g2_checked(
                    arm,
                    backend,
                    target_pos_mm=grip_spec.policy_open_gap_mm,
                    speed_mm_s=G2_DEFAULT_SPEED_MM_S,
                    force=50,
                    min_clearance_m=MIN_COLLISION_CLEARANCE_M,
                    label="initial_g2_open",
                    gripper_io=gripper_io,
                    speed_percent=gripper_base_speed_pct,
                    force_percent=gripper_force_pct,
                )
            except RuntimeError as exc:
                grip_lbl = "G2" if grip_spec.name == "gripper_g2" else grip_spec.display_name
                raise RuntimeError(f"initial {grip_lbl} open failed: {exc}") from exc

            trial_results: list[dict[str, Any]] = []
            half_in_x = box_spec.box_outer_size_m[0] * 0.5 - box_spec.box_wall_thickness_m - 0.015
            half_in_y = box_spec.box_outer_size_m[1] * 0.5 - box_spec.box_wall_thickness_m - 0.015
            g2_servo_speed_mm_s = max(15, int(round(G2_DEFAULT_SPEED_MM_S * float(args.speed_scale))))
            throttler = G2CommandThrottler(
                initial_gap_m=grip_spec.policy_open_gap_m,
                action_scale_gap_m=float(env_cfg.get("action_scale_gap_m", 0.008)) * float(args.speed_scale),
                max_gap_m=grip_spec.policy_open_gap_m,
            )

            def _send_active_gripper_async(
                arm_obj: Any, pos_mm: int, *, speed_mm_s: int = G2_DEFAULT_SPEED_MM_S
            ) -> int:
                if grip_spec.name == "gripper_g2":
                    return _send_g2_async(
                        arm_obj, pos_mm, speed_mm_s=speed_mm_s, force_pct=int(round(gripper_force_pct))
                    )
                return gripper_io.send_gap_async(
                    arm_obj,
                    float(pos_mm),
                    speed_percent=gripper_servo_speed_pct,
                    force_percent=gripper_force_pct,
                )

            for trial_idx in range(1, int(args.trials) + 1):
                if trial_idx > 1 and float(args.inter_trial_wait_s) > 0.0:
                    _countdown_wait(
                        float(args.inter_trial_wait_s),
                        completed_trial=trial_idx - 1,
                        total_trials=int(args.trials),
                    )
                ee_s, rot_s = backend.body_pose_in_base("link6", q_scan)
                t_base_scan = np.eye(4, dtype=np.float64)
                t_base_scan[:3, :3] = rot_s
                t_base_scan[:3, 3] = ee_s
                t_base_cam = t_base_scan @ t_link6_cam
                if args.mode == "live":
                    det, rgb, depth_m = _wait_for_live_cube(
                        perceptor,
                        cam,
                        t_base_cam,
                        trial_num=trial_idx,
                        total_trials=int(args.trials),
                        spawn_x_range_m=spawn_x_range,
                        spawn_y_range_m=spawn_y_range,
                        initial_warmup=cam_spec.scan_warmup_frames if trial_idx == 1 else 3,
                    )
                else:
                    init_warmup = cam_spec.scan_warmup_frames if trial_idx == 1 else 4
                    det, rgb, depth_m, _ = perceptor.capture_and_detect(cam, t_base_cam, warmup=init_warmup, samples=3)
                _save_frame(run_dir / f"trial_{trial_idx:02d}_pre.npz", rgb, depth_m, det)
                if (
                    not det.valid
                    or det.cube_center_base_m is None
                    or det.cube_top_z_m is None
                    or det.cube_yaw_deg is None
                ):
                    raise RuntimeError(f"trial {trial_idx} invalid cube detection: {det.reason}")

                z_desk_eff = reconcile_perceived_desk_z_m(
                    det,
                    z_desk_nominal_m=z_desk_nominal,
                    min_clearance_m=guard.min_clearance_m,
                )
                rim_z, z_flange_floor, z_release_flange, z_release_tip = sync_desk_height(
                    backend,
                    guard,
                    box_spec,
                    z_desk_m=z_desk_eff,
                    cube_tip_clearance_m=cube_tip_clearance_m,
                    pad_center_below_m=pad_center_below_m,
                    tip_below_cube_m=tip_below_cube_m,
                )

                cx, cy, _ = (
                    float(det.cube_center_base_m[0]),
                    float(det.cube_center_base_m[1]),
                    float(det.cube_center_base_m[2]),
                )
                if not (spawn_x_range[0] <= cx <= spawn_x_range[1] and spawn_y_range[0] <= cy <= spawn_y_range[1]):
                    msg = f"cube XY ({cx * 1000:.1f}, {cy * 1000:.1f}) mm outside safe spawn zone"
                    if int(args.trials) <= 1:
                        raise RuntimeError(msg)
                    rec = {
                        "trial": trial_idx,
                        "mode": args.mode,
                        "status": "plan_rejected",
                        "aborted_reason": msg,
                        "cube_obs_mm": [round(cx * 1000.0, 2), round(cy * 1000.0, 2)],
                        "cube_yaw_deg": round(float(det.cube_yaw_deg), 2),
                        "steps": 0,
                        "motion_cycle_s": None,
                        "ever_over_box": False,
                        "spawn_zone_cleared": False,
                    }
                    trial_results.append(rec)
                    print("[TRIAL]", json.dumps(rec, ensure_ascii=False), flush=True)
                    (run_dir / "summary.json").write_text(
                        json.dumps(
                            {
                                "mode": args.mode,
                                "checkpoint": str(args.checkpoint),
                                "metrics": _summarize_rl_trials(trial_results),
                                "trials": trial_results,
                            },
                            indent=2,
                        )
                        + "\n",
                        encoding="utf-8",
                    )
                    continue
                cube_xy_obs = (cx, cy)
                cube_top_z_obs = float(det.cube_top_z_m)
                aligned_yaw, box_yaw = _compute_yaw_pair_deg(
                    cube_xy_obs, float(det.cube_yaw_deg), box_spec.box_center_xy_m
                )
                start_yaw = cable_safe_scheduled_yaw_deg(
                    (policy_start_pos[0], policy_start_pos[1]),
                    aligned_yaw,
                    box_yaw,
                    spawn_y_max_m=guard.spawn_y_max_m,
                    box_cy_m=guard.box_cy_m,
                    max_abs_j6_deg=45.0,
                )
                q_pstart, pe_p, re_p = solve_ik_dls(
                    backend, flange_target_matrix(policy_start_pos, start_yaw), q_scan, max_abs_j6_deg=52.0
                )
                q_pstart = validate_ik_solution(
                    q_pstart, pe_p, re_p, label="policy start", max_pos_err_m=0.001, max_rot_err_deg=0.3
                )
                _movej_checked(
                    arm,
                    backend,
                    q_pstart,
                    label="scan->policy_start",
                    g2_gap_m=grip_spec.policy_open_gap_m,
                    gripper_io=gripper_io,
                )
                prepare_arm_for_motion(arm, mode=MODE_SERVO)

                box_rel_pos = (box_spec.box_center_xy_m[0], box_spec.box_center_xy_m[1], z_release_tip)
                ee_sp, _ = backend.body_pose_in_base("link6", q_pstart)
                ee_prev = ee_sp.copy()
                ee_vel_lpf = np.zeros(3, dtype=np.float64)
                prev_act = np.zeros(4, dtype=np.float64)
                q_cmd_prev = q_pstart.copy()
                dq_cmd_prev = np.zeros(6, dtype=np.float64)
                sub_dt = ctrl_dt / 4.0
                t_prev_poll = time.perf_counter()
                next_tick_t: float | None = None
                throttler.reset(initial_gap_m=grip_spec.policy_open_gap_m, now_s=time.monotonic())

                ever_over_box = False
                carrying_cube = False
                held_over_box = False
                released_in_box = False
                release_completed = False
                press_protect_steps = 0
                max_abs_currents_a = np.zeros(6, dtype=np.float64)
                aborted_reason: str | None = None
                step_log_path = run_dir / f"trial_{trial_idx:02d}_steps.jsonl"
                t_trial0 = time.monotonic()
                n_steps_done = 0
                min_dist_trial_mm = math.inf
                g2_cmds_sent = 0
                caught_steps = 0
                last_caught_ee_mm: list[float] | None = None
                release_ee_mm: list[float] | None = None

                with step_log_path.open("w", encoding="utf-8") as step_fh:
                    for step_i in range(1, int(args.max_steps) + 1):
                        pre_t0 = time.perf_counter()
                        _assert_live_arm_healthy(arm)
                        js_code, js = arm.get_joint_states(is_radian=True, num=3)
                        if grip_spec.name == "gripper_g2":
                            g_code, g_mm_raw = arm.get_gripper_g2_position(check_baud=False)
                            gs_code, g_status_raw = arm.get_gripper_status()
                            if int(js_code) != 0 or int(g_code) != 0 or int(gs_code) != 0:
                                aborted_reason = f"poll_error_js{js_code}_g{g_code}_gs{gs_code}"
                                break
                            g_mm_f = float(g_mm_raw)
                            g_status = int(g_status_raw)
                            g_raw_reg: int | None = None
                            caught_hw = is_g2_caught_valid(g_status, g_mm_f)
                            obs_g2_status = (
                                G2_STATUS_CAUGHT
                                if caught_hw
                                else (G2_STATUS_STOPPED if (g_status & 0x03) == G2_STATUS_CAUGHT else g_status)
                            )
                        else:
                            poll_code, g_st = gripper_io.read_poll_step(arm)
                            if int(js_code) != 0 or int(poll_code) != 0 or g_st is None:
                                aborted_reason = f"poll_error_js{js_code}_g{poll_code}_gs{poll_code}"
                                break
                            g_mm_f = float(g_st.gap_mm)
                            g_status = int(g_st.raw_status)
                            g_raw_reg = g_st.raw_register
                            caught_hw = g_st.is_caught_valid(max_caught_gap_mm=G2_MAX_CAUGHT_GAP_MM)
                            obs_g2_status = g_st.to_policy_g2_status(max_caught_gap_mm=G2_MAX_CAUGHT_GAP_MM)
                        q_arm = np.asarray(js[0][:6], dtype=np.float64)
                        qd_arm = np.asarray(js[1][:6], dtype=np.float64)
                        efforts_nm = [float(v) for v in js[2][:6]]
                        currents_a = _read_currents_a(arm, efforts_nm)
                        max_abs_currents_a = np.maximum(
                            max_abs_currents_a, np.abs(np.asarray(currents_a, dtype=np.float64))
                        )
                        now_poll = time.perf_counter()
                        dt_actual = max(0.005, now_poll - t_prev_poll) if step_i > 1 else ctrl_dt
                        t_prev_poll = now_poll
                        ee_now, _ = backend.body_pose_in_base("link6", q_arm)
                        ee_vel_raw = (ee_now - ee_prev) / dt_actual
                        ee_vel_lpf = 0.5 * ee_vel_lpf + 0.5 * ee_vel_raw
                        ee_prev = ee_now.copy()

                        if caught_hw:
                            press_protect_steps += 1

                        ee_now_obs = ee_now - np.array([0.0, 0.0, air_offset_m], dtype=np.float64)
                        obs = build_policy_obs(
                            q_arm_rad=q_arm,
                            qd_arm_rad_s=qd_arm,
                            ee_pos_m=ee_now_obs,
                            ee_vel_m_s=ee_vel_lpf,
                            g2_gap_mm=min(grip_spec.policy_open_gap_mm, g_mm_f),
                            g2_status=obs_g2_status,
                            cube_xy_obs_m=cube_xy_obs,
                            cube_top_z_obs_m=cube_top_z_obs,
                            box_release_pos_m=box_rel_pos,
                            prev_action=prev_act,
                            pad_center_below_link6_m=pad_center_below_m,
                            cube_size_m=box_spec.cube_size_m,
                        )
                        act = infer_action_deterministic(actor, obs, device=args.device)
                        g2_target_gap_m = throttler.peek_target_gap_m(float(act[3]))
                        gr = guard.validate_step(
                            action_xyz=act[:3],
                            ee_setpoint_m=ee_sp,
                            ee_pos_m=ee_now,
                            q_current_rad=q_arm,
                            q_cmd_prev_rad=q_cmd_prev,
                            dq_prev_rad=dq_cmd_prev,
                            aligned_yaw_deg=aligned_yaw,
                            box_yaw_deg=box_yaw,
                            block_descent=caught_hw,
                            g2_gap_now_m=g_mm_f / 1000.0,
                            g2_gap_target_m=g2_target_gap_m,
                        )
                        pre_ms = (time.perf_counter() - pre_t0) * 1000.0
                        if not gr.accepted:
                            aborted_reason = f"guard_reject:{gr.reason}"
                            step_fh.write(json.dumps({"step": step_i, "accepted": False, "reason": gr.reason}) + "\n")
                            break

                        suppress_close_below = g_mm_f + G2_CAUGHT_SUPPRESS_MARGIN_MM if caught_hw else None
                        g2_sent_mm = throttler.step(
                            float(act[3]),
                            time.monotonic(),
                            suppress_close_below_mm=suppress_close_below,
                        )

                        # Strict 100 Hz (10 ms monotonic grid) servo_j pacing without burst catch-up on overrun.
                        next_tick_t, aborted_reason = _send_servo_substeps(
                            arm,
                            gr.q_substeps,
                            sub_dt=sub_dt,
                            next_tick_t=next_tick_t,
                            g2_sent_mm=g2_sent_mm,
                            g2_servo_speed_mm_s=g2_servo_speed_mm_s,
                            g2_sender_fn=_send_active_gripper_async,
                        )
                        if aborted_reason is not None:
                            break

                        dq_cmd_prev = gr.q_next - q_cmd_prev
                        q_cmd_prev = gr.q_next.copy()
                        ee_sp = gr.target_pos_m.copy()
                        prev_act = np.clip(act, -1.0, 1.0)
                        n_steps_done = step_i
                        if math.isfinite(gr.min_dist_mm):
                            min_dist_trial_mm = min(min_dist_trial_mm, float(gr.min_dist_mm))
                        if g2_sent_mm is not None:
                            g2_cmds_sent += 1

                        in_box_xy = (
                            abs(float(ee_now[0]) - box_spec.box_center_xy_m[0]) <= half_in_x
                            and abs(float(ee_now[1]) - box_spec.box_center_xy_m[1]) <= half_in_y
                        )
                        over_box_now = in_box_xy and float(ee_now[2]) - pad_center_below_m >= rim_z + air_offset_m
                        caught = caught_hw
                        ee_mm_rounded = [round(float(v) * 1000.0, 2) for v in ee_now]
                        if caught:
                            caught_steps += 1
                            last_caught_ee_mm = ee_mm_rounded
                            carrying_cube = True
                        elif not released_in_box and (
                            g_mm_f < G2_MIN_CARRY_GAP_MM or (not over_box_now and g_mm_f >= 35.0)
                        ):
                            carrying_cube = False
                            held_over_box = False
                            release_ee_mm = None
                        if over_box_now:
                            ever_over_box = True
                            if carrying_cube and (caught or G2_MIN_CARRY_GAP_MM <= g_mm_f <= 32.0):
                                held_over_box = True
                            if (
                                carrying_cube
                                and held_over_box
                                and not caught
                                and release_ee_mm is None
                                and g_mm_f >= 31.0
                            ):
                                release_ee_mm = ee_mm_rounded
                            if carrying_cube and held_over_box and not caught and g_mm_f >= 40.0:
                                released_in_box = True
                        if released_in_box and not caught and g_mm_f >= 55.0:
                            release_completed = True

                        step_rec: dict[str, Any] = {
                            "step": step_i,
                            "pre_ms": round(pre_ms, 2),
                            "ee_mm": ee_mm_rounded,
                            "g2_mm": int(round(g_mm_f)),
                            "gripper_gap_mm": round(g_mm_f, 2),
                            "g2_status": int(g_status),
                            "g2_sent_mm": g2_sent_mm,
                            "press_protect": caught_hw,
                            "currents_a": [round(v, 3) for v in currents_a],
                            "efforts_nm": [round(v, 3) for v in efforts_nm],
                            "min_dist_mm": round(gr.min_dist_mm, 2),
                            "act": [round(float(v), 3) for v in prev_act],
                        }
                        if g_raw_reg is not None:
                            step_rec["gpo_raw"] = g_raw_reg
                        step_fh.write(json.dumps(step_rec) + "\n")
                        if release_completed:
                            break

                motion_s = time.monotonic() - t_trial0
                grasp_detected = bool(caught_steps > 0)
                release_detected = bool(
                    ever_over_box
                    and held_over_box
                    and released_in_box
                    and release_ee_mm is not None
                    and release_completed
                )
                if aborted_reason is None and not release_completed:
                    if grip_spec.name == "gripper_g2":
                        end_g_code, end_g_mm = arm.get_gripper_g2_position(check_baud=False)
                        end_gs_code, end_g_status = arm.get_gripper_status()
                        aborted_reason = _classify_timeout_end(
                            args.mode,
                            end_g_code,
                            end_g_mm,
                            end_gs_code,
                            end_g_status,
                        )
                    else:
                        end_poll_code, end_st = gripper_io.read_poll_step(arm)
                        end_st_val: GripperStatus | None = end_st
                        aborted_reason = _classify_timeout_end(
                            args.mode,
                            end_poll_code,
                            0.0 if end_st_val is None else end_st_val.gap_mm,
                            end_poll_code,
                            0 if end_st_val is None else end_st_val.raw_status,
                            caught_override=(
                                None
                                if end_st_val is None
                                else end_st_val.is_caught_valid(max_caught_gap_mm=G2_MAX_CAUGHT_GAP_MM)
                            ),
                        )
                hardware_fault = aborted_reason is not None and aborted_reason.startswith(_HARDWARE_ABORT_PREFIXES)
                if aborted_reason is not None and not hardware_fault:
                    err_now = int(getattr(arm, "error_code", 0) or 0)
                    state_now = int(getattr(arm, "state", -1))
                    if err_now != 0 or state_now not in REPORT_READY_STATES:
                        hardware_fault = True
                        aborted_reason = f"{aborted_reason};arm_unhealthy_err{err_now}_state{state_now}"

                if aborted_reason is not None:
                    try:
                        arm.set_state(REPORT_STATE_STOPPING)
                    except Exception:
                        pass
                    post_clear_reason = (
                        "skipped_hardware_fault"
                        if hardware_fault
                        else (
                            "skipped_timeout_holding"
                            if aborted_reason.startswith("timeout_")
                            else "skipped_guard_reject"
                        )
                    )
                    rec = {
                        "trial": trial_idx,
                        "mode": args.mode,
                        "status": "hardware_fault" if hardware_fault else "aborted",
                        "aborted_reason": aborted_reason,
                        "cube_obs_mm": [round(cx * 1000.0, 2), round(cy * 1000.0, 2)],
                        "cube_yaw_deg": round(float(det.cube_yaw_deg), 2),
                        "steps": n_steps_done,
                        "motion_cycle_s": round(motion_s, 3),
                        "min_dist_mm": round(min_dist_trial_mm, 2) if math.isfinite(min_dist_trial_mm) else None,
                        "g2_cmds": g2_cmds_sent,
                        "caught_steps": caught_steps,
                        "press_protect_steps": press_protect_steps,
                        "grasp_detected": grasp_detected,
                        "release_detected": release_detected,
                        "max_abs_currents_a": [round(float(v), 3) for v in max_abs_currents_a],
                        "release_ee_mm": release_ee_mm if release_ee_mm is not None else last_caught_ee_mm,
                        "ever_over_box": ever_over_box,
                        "spawn_zone_cleared": False,
                        "post_clear_reason": post_clear_reason,
                    }
                    trial_results.append(rec)
                    print("[TRIAL]", json.dumps(rec, ensure_ascii=False), flush=True)
                    metrics = _summarize_rl_trials(trial_results)
                    (run_dir / "summary.json").write_text(
                        json.dumps(
                            {
                                "mode": args.mode,
                                "checkpoint": str(args.checkpoint),
                                "model": model_info,
                                "metrics": metrics,
                                "trials": trial_results,
                            },
                            indent=2,
                        )
                        + "\n",
                        encoding="utf-8",
                    )
                    raise RuntimeError(
                        f"trial {trial_idx} {'hardware fault' if hardware_fault else 'aborted'}: {aborted_reason}"
                    )

                if args.mode == "live":
                    print(
                        f"[POST {trial_idx}/{args.trials}] 正在回扫描位复检，请等待倒计时提示后再放置下一块红块...",
                        flush=True,
                    )
                prepare_arm_for_motion(arm, mode=MODE_POSITION)
                try:
                    confirmed_open_gap_m = _open_g2_checked(
                        arm,
                        backend,
                        target_pos_mm=grip_spec.policy_open_gap_mm,
                        speed_mm_s=G2_DEFAULT_SPEED_MM_S,
                        force=50,
                        min_clearance_m=guard.min_clearance_m,
                        label="post_trial_g2_open",
                        gripper_io=gripper_io,
                        speed_percent=gripper_base_speed_pct,
                        force_percent=gripper_force_pct,
                    )
                except RuntimeError as exc:
                    try:
                        arm.set_state(REPORT_STATE_STOPPING)
                    except Exception:
                        pass
                    grip_lbl = "G2" if grip_spec.name == "gripper_g2" else grip_spec.display_name
                    raise RuntimeError(f"post-trial {grip_lbl} open failed: {exc}") from exc
                _movej_checked(
                    arm,
                    backend,
                    q_scan,
                    min_clearance_m=guard.min_clearance_m,
                    label="policy_end->scan",
                    g2_gap_m=confirmed_open_gap_m,
                    gripper_io=gripper_io,
                )
                if args.mode == "live":
                    det_post, rgb_post, depth_post, _ = perceptor.capture_and_detect(
                        cam, t_base_cam, warmup=2, samples=3
                    )
                    _save_frame(run_dir / f"trial_{trial_idx:02d}_post.npz", rgb_post, depth_post, det_post)
                    cleared, clear_reason = is_spawn_zone_cleared(cube_xy_obs, det_post)
                else:
                    cleared = False
                    clear_reason = "not_applicable_non_live"
                rec = {
                    "trial": trial_idx,
                    "mode": args.mode,
                    "status": "completed" if release_completed else "timeout",
                    "aborted_reason": None,
                    "cube_obs_mm": [round(cx * 1000.0, 2), round(cy * 1000.0, 2)],
                    "cube_yaw_deg": round(float(det.cube_yaw_deg), 2),
                    "steps": n_steps_done,
                    "motion_cycle_s": round(motion_s, 3),
                    "min_dist_mm": round(min_dist_trial_mm, 2) if math.isfinite(min_dist_trial_mm) else None,
                    "g2_cmds": g2_cmds_sent,
                    "caught_steps": caught_steps,
                    "press_protect_steps": press_protect_steps,
                    "grasp_detected": grasp_detected,
                    "release_detected": release_detected,
                    "max_abs_currents_a": [round(float(v), 3) for v in max_abs_currents_a],
                    "release_ee_mm": release_ee_mm if release_ee_mm is not None else last_caught_ee_mm,
                    "ever_over_box": ever_over_box,
                    "spawn_zone_cleared": bool(cleared),
                    "post_clear_reason": clear_reason,
                }
                trial_results.append(rec)
                print("[TRIAL]", json.dumps(rec, ensure_ascii=False), flush=True)
                metrics = _summarize_rl_trials(trial_results)
                (run_dir / "summary.json").write_text(
                    json.dumps(
                        {
                            "mode": args.mode,
                            "checkpoint": str(args.checkpoint),
                            "model": model_info,
                            "metrics": metrics,
                            "trials": trial_results,
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            print("[SUMMARY]", json.dumps(_summarize_rl_trials(trial_results), ensure_ascii=False), flush=True)
    except BaseException:
        if motion_session_active:
            try:
                arm.set_state(REPORT_STATE_STOPPING)
            except Exception:
                pass
        raise
    finally:
        arm.disconnect()


if __name__ == "__main__":
    main()
