"""Offline unit and parity tests for rl_runner.py and rl/audit_policy.py."""

from __future__ import annotations

import ast
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from tensordict import TensorDict
from ufactory.grippers.g2 import gripper_g2_gap_m_to_sim_drive

from examples.rl.sim2real_pick_place.box_geometry import (
    DEFAULT_EXPECTED_SN,
    BoxTaskSpec,
    build_collision_backend,
    compose_calibrated_urdf,
    flange_target_matrix,
    solve_ik_dls,
)
from examples.rl.sim2real_pick_place.rl_runner import (
    G2CommandThrottler,
    SafetyGuard,
    _read_currents_a,
    _summarize_rl_trials,
    build_policy_obs,
    cable_safe_scheduled_yaw_deg,
    infer_action_deterministic,
    is_g2_caught_valid,
    is_spawn_zone_cleared,
    load_actor_only,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
ROOT = REPO_ROOT / "examples/rl/sim2real_pick_place"
CKPT_1200 = REPO_ROOT / "outputs/rl/model_1200.pt"


def test_runner_and_audit_no_examples_or_fault_clear_calls() -> None:
    targets = [ROOT / "rl_runner.py", ROOT / "rl/audit_policy.py"]
    violations: list[str] = []
    forbidden_attrs = {"clean_" + "error", "clean_" + "warn"}
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if (
                        alias.name == "dev"
                        or alias.name.startswith("dev.")
                        or alias.name == "genesis"
                        and path.name == "rl_runner.py"
                    ):
                        violations.append(f"{path.name}:{node.lineno}: import {alias.name}")
                    elif alias.name.startswith("examples") and not alias.name.startswith(
                        "examples.rl.sim2real_pick_place"
                    ):
                        violations.append(f"{path.name}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "dev" or mod.startswith("dev.") or mod.startswith("genesis") and path.name == "rl_runner.py":
                    violations.append(f"{path.name}:{node.lineno}: from {mod}")
                elif mod.startswith("examples") and not mod.startswith("examples.rl.sim2real_pick_place"):
                    violations.append(f"{path.name}:{node.lineno}: from {mod}")
            elif isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
                violations.append(f"{path.name}:{node.lineno}: forbidden attr {node.attr}")
    assert not violations, "Violations:\n" + "\n".join(violations)


def test_load_actor_only_matches_rsl_rl_runner() -> None:
    if not CKPT_1200.is_file():
        pytest.skip("model_1200.pt not present")
    from rsl_rl.models import MLPModel

    actor, cfg = load_actor_only(CKPT_1200, device="cpu")
    actor_cfg = dict(cfg["train"]["actor"])
    actor_cfg.pop("class_name")
    # Build a second independent reference instance directly from the saved state_dict.
    ref_td = TensorDict({"policy": torch.zeros(1, 33)}, batch_size=[1])
    ref_actor = MLPModel(ref_td, {"actor": ["policy"]}, "actor", output_dim=4, **actor_cfg)
    payload = torch.load(str(CKPT_1200), map_location="cpu", weights_only=False)
    ref_actor.load_state_dict(payload["actor_state_dict"], strict=True)
    ref_actor.eval()

    rng = np.random.default_rng(7)
    for _ in range(5):
        obs_np = rng.normal(0.0, 0.3, size=(33,)).astype(np.float32)
        got = infer_action_deterministic(actor, obs_np, device="cpu")
        with torch.inference_mode():
            exp = (
                ref_actor(
                    TensorDict({"policy": torch.from_numpy(obs_np[None, :])}, batch_size=[1]), stochastic_output=False
                )
                .numpy()
                .reshape(4)
            )
        assert np.allclose(got, exp, atol=1e-5)


def test_build_policy_obs_quantization_and_caught_bit() -> None:
    obs_free = build_policy_obs(
        q_arm_rad=np.zeros(6),
        qd_arm_rad_s=np.zeros(6),
        ee_pos_m=np.array([0.32, 0.0, 0.38]),
        ee_vel_m_s=np.zeros(3),
        g2_gap_mm=28.4,
        g2_status=0,
        cube_xy_obs_m=(0.35, -0.05),
        cube_top_z_obs_m=0.024,
        box_release_pos_m=(0.30, 0.30, 0.22),
        prev_action=np.array([0.1, -0.2, 0.3, -0.4]),
        pad_center_below_link6_m=0.1593,
    )
    assert obs_free.shape == (33,)
    assert abs(float(obs_free[18]) - 0.028) < 1e-6
    assert float(obs_free[19]) == 0.0

    obs_caught = build_policy_obs(
        q_arm_rad=np.zeros(6),
        qd_arm_rad_s=np.zeros(6),
        ee_pos_m=np.array([0.32, 0.0, 0.38]),
        ee_vel_m_s=np.zeros(3),
        g2_gap_mm=28.6,
        g2_status=0x02,
        cube_xy_obs_m=(0.35, -0.05),
        cube_top_z_obs_m=0.024,
        box_release_pos_m=(0.30, 0.30, 0.22),
        prev_action=np.zeros(4),
        pad_center_below_link6_m=0.1593,
    )
    assert abs(float(obs_caught[18]) - 0.029) < 1e-6
    assert float(obs_caught[19]) == 1.0


def test_cable_safe_scheduled_yaw_clamps_j6() -> None:
    for cube_y in (-0.21, -0.10, 0.0, 0.095):
        for aligned in (-75.0, -45.0, 0.0, 45.0, 75.0):
            for ee_y in (-0.21, -0.05, 0.095, 0.20, 0.30):
                yaw = cable_safe_scheduled_yaw_deg((0.35, ee_y), aligned, 15.0)
                j1 = math.degrees(math.atan2(ee_y, 0.35))
                j6 = (j1 - yaw + 180.0) % 360.0 - 180.0
                assert abs(j6) <= 45.0 + 1e-6, f"cube_y={cube_y} aligned={aligned} ee_y={ee_y} j6={j6}"


def test_g2_throttler_deadband_and_rate_limit() -> None:
    th = G2CommandThrottler(initial_gap_m=0.084, action_scale_gap_m=0.008, deadband_mm=2.0, min_interval_s=0.10)
    th.reset(initial_gap_m=0.084, now_s=0.0)
    # 1 mm change ignored
    assert th.step(-0.125, 0.05) is None
    # >=2 mm but before 100 ms ignored
    assert th.step(-1.0, 0.08) is None
    # After 100 ms emits command
    cmd = th.step(0.0, 0.11)
    assert cmd is not None and cmd <= 76
    # Immediately next tick throttled
    assert th.step(-1.0, 0.15) is None


def test_safety_guard_accept_and_reject() -> None:
    spec = BoxTaskSpec.from_packaging_yaml()
    urdf = compose_calibrated_urdf(DEFAULT_EXPECTED_SN)
    backend = build_collision_backend(
        urdf,
        z_desk_m=-0.0061,
        box_spec=spec,
        include_box=True,
        box_xy_margin_m=0.025,
        gripper_drive_rad=gripper_g2_gap_m_to_sim_drive(spec.cube_size_m),
    )
    guard = SafetyGuard(
        backend,
        ws_x_m=(0.22, 0.54),
        ws_y_m=(-0.25, 0.35),
        z_flange_floor_m=0.1782,
        ws_z_max_m=0.440,
        max_step_jump_rad=0.12,
    )
    q_seed = np.array([0.0, -0.35, -0.95, 0.0, 1.30, 0.0], dtype=np.float64)
    q_ok, _, _ = solve_ik_dls(backend, flange_target_matrix((0.32, 0.0, 0.38), 0.0), q_seed)
    ee_ok, _ = backend.body_pose_in_base("link6", q_ok)
    res_ok = guard.validate_step(
        action_xyz=np.array([0.2, 0.1, -0.2]),
        ee_setpoint_m=ee_ok,
        ee_pos_m=ee_ok,
        q_current_rad=q_ok,
        aligned_yaw_deg=0.0,
        box_yaw_deg=15.0,
    )
    assert res_ok.accepted, res_ok.reason

    # Reject pose embedded inside box_wall_ny
    res_col = guard.validate_step(
        action_xyz=np.zeros(3),
        ee_setpoint_m=np.array([0.30, 0.175, 0.25]),
        ee_pos_m=np.array([0.30, 0.175, 0.25]),
        q_current_rad=q_ok,
        aligned_yaw_deg=0.0,
        box_yaw_deg=15.0,
    )
    assert not res_col.accepted


def test_confirm_motion_required_for_live_and_air_test() -> None:
    for mode in ("air-test", "live"):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "rl_runner.py"), "--mode", mode],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0
        assert "--confirm-motion" in (proc.stdout + proc.stderr)
    # Also ensure resolved_config exists next to model_1200.pt if present.
    if CKPT_1200.is_file():
        cfg = yaml.safe_load((CKPT_1200.parent / "resolved_config.yaml").read_text(encoding="utf-8"))
        assert cfg["environment"]["num_obs"] == 33


def test_summarize_rl_trials_gate_and_metrics() -> None:
    passed = [
        {"status": "completed", "ever_over_box": True, "spawn_zone_cleared": True, "motion_cycle_s": 4.0, "steps": 100}
        for _ in range(19)
    ]
    failed = [
        {
            "status": "plan_rejected",
            "ever_over_box": False,
            "spawn_zone_cleared": False,
            "motion_cycle_s": None,
            "steps": 0,
        }
    ]
    summary = _summarize_rl_trials(passed + failed)
    assert summary["total_trials"] == 20
    assert summary["passed_trials"] == 19
    assert summary["success_rate"] == 0.95
    assert summary["mean_motion_cycle_s"] == 4.0
    assert summary["mean_steps"] == 95.0
    assert summary["gate_20_95"] is True
    assert _summarize_rl_trials(passed[:19])["gate_20_95"] is False


def test_g2_height_gate_block_descent_and_read_currents() -> None:
    from types import SimpleNamespace

    th = G2CommandThrottler(initial_gap_m=0.084, action_scale_gap_m=0.008, deadband_mm=2.0, min_interval_s=0.10)
    th.reset(initial_gap_m=0.084, now_s=0.0)
    for i in range(1, 10):
        th.step(-1.0, i * 0.04, min_gap_override_m=0.050)
    assert th.gap_cmd_m >= 0.050 - 1e-9
    # Once override is lifted (at grasp height), closing continues past 50 mm.
    th.step(-1.0, 0.50, min_gap_override_m=None)
    assert th.gap_cmd_m < 0.050

    spec = BoxTaskSpec.from_packaging_yaml()
    urdf = compose_calibrated_urdf(DEFAULT_EXPECTED_SN)
    backend = build_collision_backend(
        urdf,
        z_desk_m=-0.0061,
        box_spec=spec,
        include_box=True,
        box_xy_margin_m=0.025,
        gripper_drive_rad=gripper_g2_gap_m_to_sim_drive(spec.cube_size_m),
    )
    guard = SafetyGuard(
        backend,
        ws_x_m=(0.22, 0.54),
        ws_y_m=(-0.25, 0.35),
        z_flange_floor_m=0.1782,
        ws_z_max_m=0.440,
        max_step_jump_rad=0.12,
    )
    q_seed = np.array([0.0, -0.35, -0.95, 0.0, 1.30, 0.0], dtype=np.float64)
    q_ok, _, _ = solve_ik_dls(backend, flange_target_matrix((0.35, -0.05, 0.22), 0.0), q_seed)
    ee_ok, _ = backend.body_pose_in_base("link6", q_ok)
    res_lock = guard.validate_step(
        action_xyz=np.array([0.0, 0.0, -1.0]),
        ee_setpoint_m=ee_ok,
        ee_pos_m=ee_ok,
        q_current_rad=q_ok,
        aligned_yaw_deg=0.0,
        box_yaw_deg=15.0,
        block_descent=True,
    )
    assert res_lock.accepted, res_lock.reason
    assert float(res_lock.target_pos_m[2]) >= float(ee_ok[2]) - 1e-9

    assert _read_currents_a(SimpleNamespace(currents=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]), [9.0] * 6) == [
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
    ]
    assert _read_currents_a(SimpleNamespace(currents=None), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]) == [
        1.0,
        2.0,
        3.0,
        4.0,
        5.0,
        6.0,
    ]


def test_four_post_hardware_runner_fixes() -> None:
    from types import SimpleNamespace

    # Fix 1: default max_step_jump_rad == 0.15 accepts ~0.123 rad while rejecting > 0.15 rad.
    spec = BoxTaskSpec.from_packaging_yaml()
    urdf = compose_calibrated_urdf(DEFAULT_EXPECTED_SN)
    backend = build_collision_backend(
        urdf,
        z_desk_m=-0.0061,
        box_spec=spec,
        include_box=True,
        box_xy_margin_m=0.025,
        gripper_drive_rad=gripper_g2_gap_m_to_sim_drive(spec.cube_size_m),
    )
    guard = SafetyGuard(
        backend,
        ws_x_m=(0.22, 0.54),
        ws_y_m=(-0.25, 0.35),
        z_flange_floor_m=0.1782,
        ws_z_max_m=0.440,
    )
    assert guard.max_step_jump_rad == pytest.approx(0.15)
    q_seed = np.array([0.0, -0.35, -0.95, 0.0, 1.30, 0.0], dtype=np.float64)
    q_mid, _, _ = solve_ik_dls(backend, flange_target_matrix((0.276, -0.045, 0.224), 10.0), q_seed)
    ee_mid, _ = backend.body_pose_in_base("link6", q_mid)
    q_shifted = q_mid.copy()
    q_shifted[0] += 0.123
    res_123 = guard.validate_step(
        action_xyz=np.zeros(3),
        ee_setpoint_m=ee_mid,
        ee_pos_m=ee_mid,
        q_current_rad=q_shifted,
        aligned_yaw_deg=10.0,
        box_yaw_deg=15.0,
    )
    assert res_123.accepted, res_123.reason
    q_far = q_mid.copy()
    q_far[0] += 0.165
    res_165 = guard.validate_step(
        action_xyz=np.zeros(3),
        ee_setpoint_m=ee_mid,
        ee_pos_m=ee_mid,
        q_current_rad=q_far,
        aligned_yaw_deg=10.0,
        box_yaw_deg=15.0,
    )
    assert not res_165.accepted and res_165.reason.startswith("joint_jump_")

    # Fix 2: suppress mid-carry closing commands below current g2_mm while allowing opening commands.
    th = G2CommandThrottler(initial_gap_m=0.028, action_scale_gap_m=0.008, deadband_mm=2.0, min_interval_s=0.10)
    th.reset(initial_gap_m=0.028, now_s=0.0)
    assert th.step(-1.0, 0.20, suppress_close_below_mm=28.0) is None
    assert th.step(-1.0, 0.40, suppress_close_below_mm=28.0) is None
    th.gap_cmd_m = 0.028
    open_cmd = th.step(1.0, 0.60, suppress_close_below_mm=28.0)
    assert open_cmd is not None and open_cmd >= 30

    # Fix 3: reject spurious status=2 while jaws are still wide open (e.g. 62 mm).
    assert is_g2_caught_valid(2, 62.0) is False
    assert is_g2_caught_valid(2, 40.0) is True
    assert is_g2_caught_valid(2, 28.0) is True
    assert is_g2_caught_valid(1, 28.0) is False

    # Fix 4: spawn zone clearance distinguishes origin residual vs early placement elsewhere.
    pre_xy = (0.34, -0.05)
    assert is_spawn_zone_cleared(pre_xy, SimpleNamespace(valid=False, cube_center_base_m=None), ever_over_box=True) == (
        True,
        "empty",
    )
    assert is_spawn_zone_cleared(
        pre_xy, SimpleNamespace(valid=True, cube_center_base_m=(0.35, -0.04, 0.01)), ever_over_box=True
    ) == (False, "cube_still_at_origin")
    assert is_spawn_zone_cleared(
        pre_xy, SimpleNamespace(valid=True, cube_center_base_m=(0.30, -0.16, 0.01)), ever_over_box=True
    ) == (True, "origin_cleared_new_cube_elsewhere")
    assert is_spawn_zone_cleared(
        pre_xy, SimpleNamespace(valid=True, cube_center_base_m=(0.30, -0.16, 0.01)), ever_over_box=False
    ) == (False, "cube_remained_on_desk")
