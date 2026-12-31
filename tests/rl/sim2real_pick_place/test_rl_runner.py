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
    G2_CAUGHT_SUPPRESS_MARGIN_MM,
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
CKPT_1200 = (
    REPO_ROOT / "outputs/rl/sim2real_g2_model1200/model_1200.pt"
    if (REPO_ROOT / "outputs/rl/sim2real_g2_model1200/model_1200.pt").is_file()
    else REPO_ROOT / "outputs/rl/model_1200.pt"
)


def test_runner_and_audit_no_examples_or_fault_clear_calls() -> None:
    targets = [
        ROOT / "camera_spec.py",
        ROOT / "gripper_spec.py",
        ROOT / "rl_runner.py",
        ROOT / "deterministic_pick_place.py",
        ROOT / "box_geometry.py",
        ROOT / "rl/checkpoint.py",
        ROOT / "rl/evaluate.py",
        ROOT / "rl/audit_policy.py",
    ]
    violations: list[str] = []
    forbidden_attrs = {"clean_" + "error", "clean_" + "warn", "robotiq_" + "reset"}
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in {"scipy", "trimesh"} or alias.name.startswith(("scipy.", "trimesh.")):
                        violations.append(f"{path.name}:{node.lineno}: forbidden dependency import {alias.name}")
                    if (
                        alias.name == "dev"
                        or alias.name.startswith("dev.")
                        or alias.name == "genesis"
                        and path.name in {"rl_runner.py", "gripper_spec.py"}
                    ):
                        violations.append(f"{path.name}:{node.lineno}: import {alias.name}")
                    elif alias.name.startswith("examples") and not alias.name.startswith(
                        "examples.rl.sim2real_pick_place"
                    ):
                        violations.append(f"{path.name}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod in {"scipy", "trimesh"} or mod.startswith(("scipy.", "trimesh.")):
                    violations.append(f"{path.name}:{node.lineno}: forbidden dependency from-import {mod}")
                if (
                    mod == "dev"
                    or mod.startswith("dev.")
                    or mod.startswith("genesis")
                    and path.name in {"rl_runner.py", "gripper_spec.py"}
                ):
                    violations.append(f"{path.name}:{node.lineno}: from {mod}")
                elif mod.startswith("examples") and not mod.startswith("examples.rl.sim2real_pick_place"):
                    violations.append(f"{path.name}:{node.lineno}: from {mod}")
            elif isinstance(node, ast.Attribute) and node.attr in forbidden_attrs:
                violations.append(f"{path.name}:{node.lineno}: forbidden attr {node.attr}")
            elif isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "weights_only" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                        violations.append(f"{path.name}:{node.lineno}: forbidden weights_only=False")
                if (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "load"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "runner"
                ):
                    violations.append(f"{path.name}:{node.lineno}: forbidden runner.load() bypasses weights_only=True")
    assert not violations, "Violations:\n" + "\n".join(violations)


def test_load_actor_only_matches_rsl_rl_runner() -> None:
    if not CKPT_1200.is_file() or not CKPT_1200.with_suffix(".checkpoint_meta.json").is_file():
        pytest.skip("verified model_1200.pt with checkpoint metadata not present")
    from rsl_rl.models import MLPModel

    actor, cfg = load_actor_only(CKPT_1200, device="cpu")
    actor_cfg = dict(cfg["train"]["actor"])
    actor_cfg.pop("class_name")
    # Build a second independent reference instance directly from the saved state_dict.
    ref_td = TensorDict({"policy": torch.zeros(1, 33)}, batch_size=[1])
    ref_actor = MLPModel(ref_td, {"actor": ["policy"]}, "actor", output_dim=4, **actor_cfg)
    payload = torch.load(str(CKPT_1200), map_location="cpu", weights_only=True)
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
        ee_setpoint_m=np.array([0.30, 0.200, 0.25]),
        ee_pos_m=np.array([0.30, 0.200, 0.25]),
        q_current_rad=q_ok,
        aligned_yaw_deg=0.0,
        box_yaw_deg=15.0,
    )
    assert not res_col.accepted


def test_confirm_motion_required_for_live_and_air_test() -> None:
    import os

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(REPO_ROOT)
    for mode in ("air-test", "live"):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "rl_runner.py"), "--mode", mode],
            capture_output=True,
            text=True,
            env=env,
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
        {
            "mode": "live",
            "status": "completed",
            "ever_over_box": True,
            "grasp_detected": True,
            "release_detected": True,
            "spawn_zone_cleared": True,
            "motion_cycle_s": 4.0,
            "steps": 100,
        }
        for _ in range(19)
    ]
    failed = [
        {
            "mode": "live",
            "status": "plan_rejected",
            "ever_over_box": False,
            "grasp_detected": False,
            "release_detected": False,
            "spawn_zone_cleared": False,
            "motion_cycle_s": None,
            "steps": 0,
        }
    ]
    summary = _summarize_rl_trials(passed + failed)
    assert summary["total_trials"] == 20
    assert summary["live_trials"] == 20
    assert summary["passed_trials"] == 19
    assert summary["success_rate"] == 0.95
    assert summary["mean_motion_cycle_s"] == 4.0
    assert summary["mean_steps"] == 95.0
    assert summary["passed_20_95"] is True
    assert summary["in_box_verification"] == "proxy_only_manual_check_required"
    assert _summarize_rl_trials(passed[:19])["passed_20_95"] is False

    # air-test records must NEVER satisfy the live 20/95 gate.
    air_records = [{**r, "mode": "air-test"} for r in passed] + [{**passed[0], "mode": "air-test"}]
    air_summary = _summarize_rl_trials(air_records)
    assert air_summary["live_trials"] == 0
    assert air_summary["passed_trials"] == 0
    assert air_summary["passed_20_95"] is False

    # Empty-claw trials without grasp/release detection or with indeterminate clearance must fail.
    empty_claw = [
        {
            "mode": "live",
            "status": "completed",
            "ever_over_box": True,
            "grasp_detected": False,
            "release_detected": False,
            "spawn_zone_cleared": True,
            "motion_cycle_s": 1.0,
            "steps": 10,
        }
        for _ in range(20)
    ]
    empty_summary = _summarize_rl_trials(empty_claw)
    assert empty_summary["passed_trials"] == 0
    assert empty_summary["passed_20_95"] is False


def test_g2_height_gate_block_descent_and_read_currents() -> None:
    from types import SimpleNamespace

    th = G2CommandThrottler(initial_gap_m=0.084, action_scale_gap_m=0.008, deadband_mm=2.0, min_interval_s=0.10)
    th.reset(initial_gap_m=0.084, now_s=0.0)
    assert th.step(-1.0, 0.20) == 76
    assert th.step(-1.0, 0.35, suppress_close_below_mm=70.0) is None
    assert th.step(1.0, 0.50, suppress_close_below_mm=70.0) is None or th.gap_cmd_m >= 0.070

    spec = BoxTaskSpec.from_packaging_yaml()
    urdf = compose_calibrated_urdf(DEFAULT_EXPECTED_SN)
    backend = build_collision_backend(
        urdf,
        z_desk_m=-0.0061,
        box_spec=spec,
        include_box=True,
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

    # Fix 2: suppress closing/equal/within-margin commands while caught, allowing genuine release (> g_mm + 2 mm).
    th = G2CommandThrottler(initial_gap_m=0.028, action_scale_gap_m=0.008, deadband_mm=2.0, min_interval_s=0.10)
    th.reset(initial_gap_m=0.028, now_s=0.0)
    sup = 28.0 + G2_CAUGHT_SUPPRESS_MARGIN_MM
    assert th.step(-1.0, 0.20, suppress_close_below_mm=sup) is None
    assert th.step(-1.0, 0.40, suppress_close_below_mm=sup) is None
    th.gap_cmd_m = 0.026
    assert th.step(0.25, 0.60, suppress_close_below_mm=sup) is None  # 28 mm == g_mm suppressed
    assert th.step(0.25, 0.80, suppress_close_below_mm=sup) is None  # 30 mm == g_mm + 2 mm suppressed
    open_cmd = th.step(0.25, 1.00, suppress_close_below_mm=sup)  # 32 mm > 30 mm allowed
    assert open_cmd == 32

    # Fix 3: reject spurious status=2 while jaws are still wide open (e.g. 62 mm).
    assert is_g2_caught_valid(2, 62.0) is False
    assert is_g2_caught_valid(2, 40.0) is True
    assert is_g2_caught_valid(2, 28.0) is True
    assert is_g2_caught_valid(1, 28.0) is False

    # Fix 4: spawn zone clearance distinguishes confirmed empty, indeterminate failures, and residual cube.
    pre_xy = (0.34, -0.05)
    assert is_spawn_zone_cleared(
        pre_xy,
        SimpleNamespace(valid=False, reason="no red cube candidate found", cube_center_base_m=None),
    ) == (True, "empty")
    assert is_spawn_zone_cleared(
        pre_xy,
        SimpleNamespace(valid=False, reason="no red cube in spawn ROI", cube_center_base_m=None),
    ) == (True, "empty")
    assert is_spawn_zone_cleared(
        pre_xy,
        SimpleNamespace(valid=False, reason="insufficient valid cube depths: 3", cube_center_base_m=None),
    ) == (False, "indeterminate:insufficient valid cube depths: 3")
    assert is_spawn_zone_cleared(
        pre_xy, SimpleNamespace(valid=True, reason="ok", cube_center_base_m=(0.35, -0.04, 0.01))
    ) == (False, "cube_still_at_origin")
    assert is_spawn_zone_cleared(
        pre_xy, SimpleNamespace(valid=True, reason="ok", cube_center_base_m=(0.30, -0.16, 0.01))
    ) == (False, "cube_still_in_spawn_zone")


def _make_verified_dummy_checkpoint(tmp_path: Path) -> Path:
    from rsl_rl.models import MLPModel

    from examples.rl.sim2real_pick_place.rl.checkpoint import write_sim2real_checkpoint_meta

    tmp_path.mkdir(parents=True, exist_ok=True)
    cfg = {
        "environment": {
            "num_obs": 33,
            "num_actions": 4,
            "ctrl_dt": 0.04,
            "z_desk_m": -0.00625,
            "action_scale_xyz_m": 0.012,
            "action_scale_gap_m": 0.008,
            "setpoint_leash_m": 0.030,
        },
        "reward": {},
        "train": {
            "actor": {
                "class_name": "MLPModel",
                "hidden_dims": [16, 16],
                "activation": "elu",
                "obs_normalization": True,
                "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 0.5},
            }
        },
    }
    cfg_path = tmp_path / "resolved_config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    actor_cfg = dict(cfg["train"]["actor"])
    actor_cfg.pop("class_name")
    actor = MLPModel(
        TensorDict({"policy": torch.zeros(1, 33)}, batch_size=[1]),
        {"actor": ["policy"]},
        "actor",
        output_dim=4,
        **actor_cfg,
    )
    ckpt_path = tmp_path / "model_test.pt"
    torch.save({"actor_state_dict": actor.state_dict(), "iter": 1}, ckpt_path)
    write_sim2real_checkpoint_meta(ckpt_path, resolved_config_path=cfg_path)
    return ckpt_path


def test_load_actor_only_requires_meta_and_weights_only(tmp_path: Path, monkeypatch) -> None:
    ckpt_path = _make_verified_dummy_checkpoint(tmp_path)
    meta_path = ckpt_path.with_suffix(".checkpoint_meta.json")

    real_load = torch.load
    seen_kwargs: list[dict] = []

    def _recording_load(*args, **kwargs):
        seen_kwargs.append(dict(kwargs))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", _recording_load)
    actor, cfg = load_actor_only(ckpt_path, device="cpu")
    assert cfg["environment"]["num_obs"] == 33
    assert seen_kwargs == [{"map_location": "cpu", "weights_only": True}]
    out = infer_action_deterministic(actor, np.zeros(33, dtype=np.float32), device="cpu")
    assert out.shape == (4,)

    # Invalid metadata check must fail BEFORE torch.load is invoked.
    import json

    seen_kwargs.clear()
    original_meta = meta_path.read_text(encoding="utf-8")
    tampered_meta = json.loads(original_meta)
    tampered_meta["action_dim"] = 99
    meta_path.write_text(json.dumps(tampered_meta), encoding="utf-8")
    with pytest.raises(ValueError, match="action_dim"):
        load_actor_only(ckpt_path, device="cpu")
    assert seen_kwargs == []

    # Missing checkpoint metadata must be rejected by real-robot loader.
    meta_path.unlink()
    with pytest.raises(FileNotFoundError, match="missing checkpoint metadata"):
        load_actor_only(ckpt_path, device="cpu")
    assert seen_kwargs == []


@pytest.mark.parametrize("fault_kind", ["poll_joint_states", "servo_angle_j", "g2_cmd"])
def test_rl_runner_hardware_fault_halts_without_reenable_open_or_retreat(
    tmp_path: Path, monkeypatch, fault_kind: str
) -> None:
    import json
    import types

    import examples.rl.sim2real_pick_place.rl_runner as runner_mod
    from examples.rl.sim2real_pick_place.perception import CubeDetection

    ckpt_path = _make_verified_dummy_checkpoint(tmp_path / "ckpt")
    out_dir = tmp_path / "out"
    q_home = [0.0, -0.35, -0.95, 0.0, 1.30, 0.0]

    calls: list[tuple[str, object]] = []
    fault_triggered = False

    class _FakeInner:
        _baud_checkset = True
        gripper_is_support_status = True

    class _FakeArm:
        def __init__(self, ip: str, do_not_open: bool = False, is_radian: bool = True, baud_checkset: bool = True):
            calls.append(("init", {"ip": ip, "baud_checkset": baud_checkset}))
            assert baud_checkset is False
            self.axis = 6
            self.device_type = 6
            self.version = "2.5.0"
            self.state = 2
            self.mode = 0
            self.error_code = 0
            self.warn_code = 0
            self.tcp_offset = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            self.tcp_load = [0.874, [0.0, 0.0, 60.0]]
            self.collision_sensitivity = 2
            self.motor_enable_states = [1] * 6
            self.motor_brake_states = [1] * 6
            self.currents = [0.1] * 6
            self._arm = _FakeInner()
            self._q = list(q_home)
            self._in_servo_loop = False
            self.post_fault_actions: list[str] = []

        def set_baud_checkset_enable(self, enable: bool) -> int:
            calls.append(("set_baud_checkset_enable", enable))
            self._arm._baud_checkset = enable
            return 0

        def get_robot_sn(self):
            return 0, "TEST_SN_001"

        def get_gripper_err_code(self, *, check_baud: bool = True):
            assert check_baud is False
            return 0, 0

        def get_joint_states(self, is_radian: bool = True, num: int = 3):
            nonlocal fault_triggered
            if self._in_servo_loop and fault_kind == "poll_joint_states":
                fault_triggered = True
                return 3, [[0.0] * 7, [0.0] * 7, [0.0] * 7]
            return 0, [self._q + [0.0], [0.0] * 7, [0.0] * 7]

        def get_gripper_g2_position(self, *, check_baud: bool = True):
            assert check_baud is False
            return 0, 84

        def get_gripper_status(self):
            calls.append(("get_gripper_status", self._arm._baud_checkset))
            assert self._arm._baud_checkset is False
            return 0, 0

        def motion_enable(self, enable: bool = True) -> int:
            if fault_triggered:
                self.post_fault_actions.append("motion_enable")
            return 0

        def set_mode(self, mode: int) -> int:
            if fault_triggered:
                self.post_fault_actions.append(f"set_mode({mode})")
            self.mode = mode
            if mode == 1:
                self._in_servo_loop = True
            return 0

        def set_state(self, state: int) -> int:
            calls.append(("set_state", state))
            if fault_triggered and state == 0:
                self.post_fault_actions.append("set_state(0)")
            self.state = 2 if state == 0 else state
            return 0

        def get_state(self):
            return 0, self.state

        def set_servo_angle(self, angle, speed=0.5, is_radian=True, wait=True) -> int:
            if fault_triggered:
                self.post_fault_actions.append("set_servo_angle")
            self._q = [float(v) for v in angle[:6]]
            return 0

        def set_servo_angle_j(self, angles, is_radian=True) -> int:
            nonlocal fault_triggered
            if fault_kind == "servo_angle_j":
                fault_triggered = True
                return 9
            self._q = [float(v) for v in angles[:6]]
            return 0

        def set_gripper_g2_position(
            self, pos, speed=100, force=50, wait=False, timeout=5, wait_motion=False, check_baud=True
        ):
            _ = timeout
            nonlocal fault_triggered
            assert check_baud is False
            if self._in_servo_loop and fault_kind == "g2_cmd":
                fault_triggered = True
                return 23
            if fault_triggered:
                self.post_fault_actions.append(f"set_gripper_g2_position({pos})")
            return 0

        def disconnect(self) -> None:
            calls.append(("disconnect", None))

    arm_holder: list[_FakeArm] = []

    def _arm_factory(*args, **kwargs):
        inst = _FakeArm(*args, **kwargs)
        arm_holder.append(inst)
        return inst

    fake_xarm_pkg = types.ModuleType("xarm")
    fake_wrapper = types.ModuleType("xarm.wrapper")
    fake_wrapper.XArmAPI = _arm_factory  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "xarm", fake_xarm_pkg)
    monkeypatch.setitem(sys.modules, "xarm.wrapper", fake_wrapper)

    class _FakeCam:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(runner_mod, "RealSenseCamera", _FakeCam)
    monkeypatch.setattr(
        runner_mod, "prepare_arm_for_motion", lambda arm, mode=0: (arm.set_mode(mode), arm.set_state(0))
    )
    monkeypatch.setattr(runner_mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        runner_mod.TabletopCubePerceptor,
        "capture_and_detect",
        lambda self, cam, t, warmup=4, samples=3: (
            CubeDetection(
                valid=True,
                reason="ok",
                cube_center_base_m=(0.35, -0.05, 0.00875),
                cube_top_z_m=0.02375,
                cube_height_m=0.030,
                cube_yaw_deg=0.0,
                z_desk_m=-0.00625,
                desk_tilt_deg=0.0,
                desk_point_count=1000,
            ),
            np.zeros((2, 2, 3), dtype=np.uint8),
            np.zeros((2, 2), dtype=np.float32),
            None,
        ),
    )
    # Force a G2 command on step 1 for the g2_cmd fault test.
    if fault_kind == "g2_cmd":
        monkeypatch.setattr(
            runner_mod, "infer_action_deterministic", lambda actor, obs, device="cpu": np.array([0.0, 0.0, 0.0, -1.0])
        )
        monkeypatch.setattr(runner_mod.G2CommandThrottler, "step", lambda self, *a, **kw: 70)

    with pytest.raises(RuntimeError, match="hardware fault"):
        runner_mod.main(
            [
                "--checkpoint",
                str(ckpt_path),
                "--mode",
                "air-test",
                "--confirm-motion",
                "--ip",
                "192.0.2.10",
                "--expected-sn",
                "TEST_SN_001",
                "--out-dir",
                str(out_dir),
                "--max-steps",
                "3",
            ]
        )

    assert fault_triggered is True
    assert arm_holder[0].post_fault_actions == []
    assert ("set_state", 4) in calls
    summaries = list(out_dir.glob("*/summary.json"))
    assert len(summaries) == 1
    summary = json.loads(summaries[0].read_text(encoding="utf-8"))
    assert summary["trials"][0]["status"] == "hardware_fault"
    assert summary["model"]["kinematics_calibrated"] is False


def test_safety_guard_rejects_nan_ik_and_substep_collision(monkeypatch) -> None:
    from types import SimpleNamespace

    import examples.rl.sim2real_pick_place.rl_runner as runner_mod

    spec = BoxTaskSpec.from_packaging_yaml()
    urdf = compose_calibrated_urdf(DEFAULT_EXPECTED_SN)
    backend = build_collision_backend(
        urdf,
        z_desk_m=-0.0061,
        box_spec=spec,
        include_box=True,
        gripper_drive_rad=gripper_g2_gap_m_to_sim_drive(spec.cube_size_m),
    )
    guard = SafetyGuard(
        backend,
        ws_x_m=(0.22, 0.54),
        ws_y_m=(-0.25, 0.35),
        z_flange_floor_m=0.1782,
        ws_z_max_m=0.440,
    )
    q_seed = np.array([0.0, -0.35, -0.95, 0.0, 1.30, 0.0], dtype=np.float64)
    q_ok, _, _ = solve_ik_dls(backend, flange_target_matrix((0.32, 0.0, 0.38), 0.0), q_seed)
    ee_ok, _ = backend.body_pose_in_base("link6", q_ok)

    # NaN IK residual must fail closed.
    monkeypatch.setattr(runner_mod, "solve_ik_dls", lambda *a, **kw: (q_ok.copy(), float("nan"), 0.0))
    res_nan = guard.validate_step(
        action_xyz=np.zeros(3),
        ee_setpoint_m=ee_ok,
        ee_pos_m=ee_ok,
        q_current_rad=q_ok,
        aligned_yaw_deg=0.0,
        box_yaw_deg=15.0,
    )
    assert not res_nan.accepted and res_nan.reason.startswith("ik_residual_")

    # Intermediate interpolated substep collision must be rejected even if endpoint is clear.
    q_end = q_ok.copy()
    q_end[0] += 0.04
    monkeypatch.setattr(runner_mod, "solve_ik_dls", lambda *a, **kw: (q_end.copy(), 0.0, 0.0))
    check_calls = {"n": 0}

    class _SubstepStubBackend:
        def body_pose_in_base(self, _link: str, _q: np.ndarray):
            return np.array([0.32, 0.0, 0.38], dtype=np.float64), np.eye(3, dtype=np.float64)

        def check(self, _q: np.ndarray, *, stage: str):
            _ = stage
            check_calls["n"] += 1
            if check_calls["n"] == 2:
                return SimpleNamespace(
                    min_distance_m=-0.002, colliding=True, link_a="link6", link_b="box_wall_ny", environment=True
                )
            return SimpleNamespace(
                min_distance_m=0.050, colliding=False, link_a="link6", link_b="desk", environment=True
            )

    guard_stub = SafetyGuard(
        _SubstepStubBackend(),  # type: ignore[arg-type]
        ws_x_m=(0.22, 0.54),
        ws_y_m=(-0.25, 0.35),
        z_flange_floor_m=0.1782,
        ws_z_max_m=0.440,
    )
    res_sub = guard_stub.validate_step(
        action_xyz=np.zeros(3),
        ee_setpoint_m=ee_ok,
        ee_pos_m=ee_ok,
        q_current_rad=q_ok,
        aligned_yaw_deg=0.0,
        box_yaw_deg=15.0,
    )
    assert not res_sub.accepted and res_sub.reason.startswith("substep_2_clearance_")

    # Accepted step returns all 4 validated substeps.
    guard_ok = SafetyGuard(
        backend,
        ws_x_m=(0.22, 0.54),
        ws_y_m=(-0.25, 0.35),
        z_flange_floor_m=0.1782,
        ws_z_max_m=0.440,
    )
    res_ok = guard_ok.validate_step(
        action_xyz=np.zeros(3),
        ee_setpoint_m=ee_ok,
        ee_pos_m=ee_ok,
        q_current_rad=q_ok,
        aligned_yaw_deg=0.0,
        box_yaw_deg=15.0,
    )
    assert res_ok.accepted and len(res_ok.q_substeps) == 4


@pytest.mark.parametrize(
    "scenario",
    [
        "sn_mismatch",
        "init_g2_fail",
        "post_g2_fail",
        "guard_reject_multi_trial",
        "timeout_and_non_live_clear",
        "dry_run_guard_reject",
        "invalid_trials_zero",
    ],
)
def test_rl_runner_safety_and_exit_behaviors(tmp_path: Path, monkeypatch, scenario: str) -> None:
    import json
    import types

    import examples.rl.sim2real_pick_place.rl_runner as runner_mod
    from examples.rl.sim2real_pick_place.perception import CubeDetection

    ckpt_path = _make_verified_dummy_checkpoint(tmp_path / "ckpt")
    out_dir = tmp_path / "out"
    if scenario == "invalid_trials_zero":
        with pytest.raises(SystemExit, match="--trials must be >= 1"):
            runner_mod.main(
                [
                    "--checkpoint",
                    str(ckpt_path),
                    "--mode",
                    "dry-run",
                    "--ip",
                    "192.0.2.10",
                    "--trials",
                    "0",
                ]
            )
        return

    q_home = [0.0, -0.35, -0.95, 0.0, 1.30, 0.0]
    calls: list[tuple[str, object]] = []
    servo_calls = 0

    class _FakeInner:
        _baud_checkset = True
        gripper_is_support_status = True

    class _FakeArm:
        def __init__(self, *_a, **_kw):
            self.axis = 6
            self.device_type = 6
            self.version = "2.5.0"
            self.state = 2
            self.mode = 0
            self.error_code = 0
            self.warn_code = 0
            self.tcp_offset = [0.0] * 6
            self.tcp_load = [0.874, [0.0, 0.0, 60.0]]
            self.collision_sensitivity = 2
            self.currents = [0.1] * 6
            self._arm = _FakeInner()
            self._q = list(q_home)
            self._in_servo_loop = False
            self.post_reject_actions: list[str] = []
            self.guard_rejected = False

        def set_baud_checkset_enable(self, _v: bool) -> int:
            return 0

        def get_robot_sn(self):
            return 0, "WRONG_SN_999" if scenario == "sn_mismatch" else "TEST_SN_001"

        def get_gripper_err_code(self, *, check_baud: bool = True):
            return 0, 0

        def get_joint_states(self, is_radian: bool = True, num: int = 3):
            return 0, [self._q + [0.0], [0.0] * 7, [0.0] * 7]

        def get_gripper_g2_position(self, *, check_baud: bool = True):
            return 0, 84

        def get_gripper_status(self):
            return 0, 0

        def set_mode(self, mode: int) -> int:
            if self.guard_rejected:
                self.post_reject_actions.append(f"set_mode({mode})")
            self.mode = mode
            if mode == 1:
                self._in_servo_loop = True
            return 0

        def set_state(self, state: int) -> int:
            calls.append(("set_state", state))
            if self.guard_rejected and state == 0:
                self.post_reject_actions.append("set_state(0)")
            self.state = 2 if state == 0 else state
            return 0

        def get_state(self):
            return 0, self.state

        def set_servo_angle(self, angle, **_kw) -> int:
            if self.guard_rejected:
                self.post_reject_actions.append("set_servo_angle")
            self._q = [float(v) for v in angle[:6]]
            return 0

        def set_servo_angle_j(self, angles, **_kw) -> int:
            nonlocal servo_calls
            servo_calls += 1
            self._q = [float(v) for v in angles[:6]]
            return 0

        def set_gripper_g2_position(self, pos, **kw) -> int:
            calls.append(("g2", (pos, self._in_servo_loop, bool(kw.get("wait", False)))))
            if scenario == "init_g2_fail" and not self._in_servo_loop:
                return 23
            if scenario == "post_g2_fail" and self._in_servo_loop and self.mode == 0:
                return 23
            if self.guard_rejected:
                self.post_reject_actions.append(f"g2({pos})")
            return 0

        def disconnect(self) -> None:
            calls.append(("disconnect", None))

    arm_holder: list[_FakeArm] = []

    def _arm_factory(*args, **kwargs):
        inst = _FakeArm(*args, **kwargs)
        arm_holder.append(inst)
        return inst

    fake_xarm_pkg = types.ModuleType("xarm")
    fake_wrapper = types.ModuleType("xarm.wrapper")
    fake_wrapper.XArmAPI = _arm_factory  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "xarm", fake_xarm_pkg)
    monkeypatch.setitem(sys.modules, "xarm.wrapper", fake_wrapper)

    class _FakeCam:
        def __init__(self, *_a, **_kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    monkeypatch.setattr(runner_mod, "RealSenseCamera", _FakeCam)
    monkeypatch.setattr(
        runner_mod, "prepare_arm_for_motion", lambda arm, mode=0: (arm.set_mode(mode), arm.set_state(0))
    )
    monkeypatch.setattr(runner_mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        runner_mod.TabletopCubePerceptor,
        "capture_and_detect",
        lambda self, cam, t, warmup=4, samples=3: (
            CubeDetection(
                valid=True,
                reason="ok",
                cube_center_base_m=(0.35, -0.05, 0.00875),
                cube_top_z_m=0.02375,
                cube_height_m=0.030,
                cube_yaw_deg=0.0,
                z_desk_m=-0.00625,
                desk_tilt_deg=0.0,
                desk_point_count=1000,
            ),
            np.zeros((2, 2, 3), dtype=np.uint8),
            np.zeros((2, 2), dtype=np.float32),
            None,
        ),
    )

    if scenario == "sn_mismatch":
        with pytest.raises(RuntimeError, match="Expected SN TEST_SN_001"):
            runner_mod.main(
                [
                    "--checkpoint",
                    str(ckpt_path),
                    "--mode",
                    "air-test",
                    "--confirm-motion",
                    "--ip",
                    "192.0.2.10",
                    "--expected-sn",
                    "TEST_SN_001",
                    "--out-dir",
                    str(out_dir),
                ]
            )
        assert ("set_state", 4) not in calls
        return

    if scenario == "init_g2_fail":
        with pytest.raises(RuntimeError, match="initial G2 open failed"):
            runner_mod.main(
                [
                    "--checkpoint",
                    str(ckpt_path),
                    "--mode",
                    "air-test",
                    "--confirm-motion",
                    "--ip",
                    "192.0.2.10",
                    "--expected-sn",
                    "TEST_SN_001",
                    "--out-dir",
                    str(out_dir),
                    "--max-steps",
                    "2",
                ]
            )
        assert servo_calls == 0
        assert ("set_state", 4) in calls
        assert ("g2", (84.0, False, True)) in calls
        return

    if scenario == "post_g2_fail":
        with pytest.raises(RuntimeError, match="post-trial G2 open failed"):
            runner_mod.main(
                [
                    "--checkpoint",
                    str(ckpt_path),
                    "--mode",
                    "air-test",
                    "--confirm-motion",
                    "--ip",
                    "192.0.2.10",
                    "--expected-sn",
                    "TEST_SN_001",
                    "--out-dir",
                    str(out_dir),
                    "--max-steps",
                    "1",
                ]
            )
        assert ("g2", (84.0, True, True)) in calls
        assert ("set_state", 4) in calls
        return

    if scenario in ("guard_reject_multi_trial", "dry_run_guard_reject"):

        def _reject(*_a, **_kw):
            if arm_holder:
                arm_holder[0].guard_rejected = True
            return runner_mod.GuardResult(False, np.zeros(6), np.zeros(3), 0.0, -1.0, "a<->b", "forced_reject")

        monkeypatch.setattr(runner_mod.SafetyGuard, "validate_step", _reject)
        if scenario == "dry_run_guard_reject":
            with pytest.raises(RuntimeError, match="dry-run safety guard rejected"):
                runner_mod.main(
                    [
                        "--checkpoint",
                        str(ckpt_path),
                        "--mode",
                        "dry-run",
                        "--ip",
                        "192.0.2.10",
                        "--expected-sn",
                        "TEST_SN_001",
                        "--out-dir",
                        str(out_dir),
                    ]
                )
            assert ("set_state", 4) not in calls
            return

        with pytest.raises(RuntimeError, match="aborted: guard_reject:forced_reject"):
            runner_mod.main(
                [
                    "--checkpoint",
                    str(ckpt_path),
                    "--mode",
                    "air-test",
                    "--confirm-motion",
                    "--ip",
                    "192.0.2.10",
                    "--expected-sn",
                    "TEST_SN_001",
                    "--out-dir",
                    str(out_dir),
                    "--trials",
                    "2",
                    "--max-steps",
                    "3",
                ]
            )
        assert arm_holder[0].post_reject_actions == []
        assert ("set_state", 4) in calls
        summary = json.loads(next(out_dir.glob("*/summary.json")).read_text(encoding="utf-8"))
        assert len(summary["trials"]) == 1
        assert summary["trials"][0]["status"] == "aborted"
        return

    if scenario == "timeout_and_non_live_clear":
        monkeypatch.setattr(
            runner_mod, "infer_action_deterministic", lambda actor, obs, device="cpu": np.zeros(4, dtype=np.float64)
        )
        runner_mod.main(
            [
                "--checkpoint",
                str(ckpt_path),
                "--mode",
                "air-test",
                "--confirm-motion",
                "--ip",
                "192.0.2.10",
                "--expected-sn",
                "TEST_SN_001",
                "--out-dir",
                str(out_dir),
                "--max-steps",
                "2",
            ]
        )
        summary = json.loads(next(out_dir.glob("*/summary.json")).read_text(encoding="utf-8"))
        trial = summary["trials"][0]
        assert trial["status"] == "timeout"
        assert trial["spawn_zone_cleared"] is False
        assert trial["post_clear_reason"] == "not_applicable_non_live"
        assert summary["metrics"]["passed_20_95"] is False


def test_fixed_quota_collection_and_aligned_audit_snapshot() -> None:
    from examples.rl.sim2real_pick_place.rl.audit_policy import collect_audit_trajectories_fixed_quota
    from examples.rl.sim2real_pick_place.rl.evaluate import collect_episodes_fixed_quota

    class _BiasedVecEnv:
        def __init__(self) -> None:
            self.step_i = 0

        def reset(self):
            self.step_i = 0
            return {"policy": torch.zeros(2, 33)}, {}

        def step(self, _actions):
            self.step_i += 1
            # Env 0 finishes successfully at steps 1 and 2; Env 1 times out at step 3.
            # Unbiased fixed-quota (1 per env) must report 50% success (not 100%).
            step_state = {
                "q_arm": torch.full((2, 6), float(self.step_i)),
                "qd_arm": torch.zeros(2, 6),
                "ee_pos": torch.zeros(2, 3),
                "g2_gap_m": torch.full((2,), 0.030),
                "g2_cmd_m": torch.full((2,), 0.028),
                "caught": torch.ones(2),
            }
            # Simulate auto-reset mutating live attribute to 0.084 m.
            self.gap_cmd = torch.full((2,), 0.084)
            term = torch.zeros(2, dtype=torch.bool)
            trunc = torch.zeros(2, dtype=torch.bool)
            extras: dict = {"step_state": step_state}
            if self.step_i in (1, 2):
                term[0] = True
                extras["terminal"] = {
                    "env_ids": torch.tensor([0]),
                    "success": torch.tensor([1.0]),
                }
            elif self.step_i == 3:
                trunc[1] = True
                extras["terminal"] = {
                    "env_ids": torch.tensor([1]),
                    "success": torch.tensor([0.0]),
                }
            return {"policy": torch.zeros(2, 33)}, torch.zeros(2), term, trunc, extras

    recs, _ = collect_episodes_fixed_quota(_BiasedVecEnv(), lambda _obs: torch.zeros(2, 4), target_eps=2, num_envs=2)
    assert len(recs) == 2
    assert sorted(r["success"] for r in recs) == [0.0, 1.0]

    audit_recs, trajs = collect_audit_trajectories_fixed_quota(
        _BiasedVecEnv(), lambda _obs: torch.zeros(2, 4), target_eps=2, num_envs=2
    )
    assert len(audit_recs) == 2 and len(trajs) == 2
    assert sorted(r["success"] for r in audit_recs) == [0.0, 1.0]
    # All recorded g2_cmd_m must come from post-step/pre-reset snapshot (0.028), never reset 0.084.
    for tr in trajs:
        assert np.allclose(tr["g2_cmd_m"], 0.028)


def test_sim2real_checkpoint_config_override_binds_config_file(tmp_path: Path) -> None:
    from examples.rl.sim2real_pick_place.rl.checkpoint import validate_and_load_sim2real_checkpoint

    ckpt_path = _make_verified_dummy_checkpoint(tmp_path)
    alt_cfg = tmp_path / "alt_train_config.yaml"
    alt_cfg.write_text(
        (tmp_path / "resolved_config.yaml").read_text(encoding="utf-8") + "\n# modified\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="config_file"):
        validate_and_load_sim2real_checkpoint(ckpt_path, config_override=alt_cfg, require_meta=True)


def test_rl_runner_grasp_and_release_evidence_reject_stall_and_outside_open(tmp_path: Path, monkeypatch) -> None:
    import json
    import types

    import examples.rl.sim2real_pick_place.rl_runner as runner_mod
    from examples.rl.sim2real_pick_place.perception import CubeDetection

    ckpt_path = _make_verified_dummy_checkpoint(tmp_path / "ckpt")
    out_dir = tmp_path / "out"
    q_home = [0.0, -0.35, -0.95, 0.0, 1.30, 0.0]
    spec = BoxTaskSpec.from_packaging_yaml()
    urdf = compose_calibrated_urdf(DEFAULT_EXPECTED_SN)
    backend = build_collision_backend(
        urdf,
        z_desk_m=-0.00625,
        box_spec=spec,
        include_box=True,
        gripper_drive_rad=gripper_g2_gap_m_to_sim_drive(spec.cube_size_m),
    )
    q_over_box, _, _ = solve_ik_dls(backend, flange_target_matrix((0.30, 0.30, 0.42), 0.0), np.array(q_home))
    q_outside, _, _ = solve_ik_dls(backend, flange_target_matrix((0.35, -0.05, 0.22), 0.0), np.array(q_home))

    step_seq = {"i": 0}

    class _FakeInner:
        _baud_checkset = True
        gripper_is_support_status = True

    class _FakeArm:
        def __init__(self, *_a, **_kw):
            self.axis = 6
            self.device_type = 6
            self.version = "2.5.0"
            self.state = 2
            self.mode = 0
            self.error_code = 0
            self.warn_code = 0
            self.tcp_offset = [0.0] * 6
            self.tcp_load = [0.874, [0.0, 0.0, 60.0]]
            self.collision_sensitivity = 2
            self.currents = [0.1] * 6
            self._arm = _FakeInner()
            self._q = list(q_home)
            self._in_servo = False

        def set_baud_checkset_enable(self, _v: bool) -> int:
            return 0

        def get_robot_sn(self):
            return 0, "TEST_SN_001"

        def get_gripper_err_code(self, *, check_baud: bool = True):
            return 0, 0

        def get_joint_states(self, is_radian: bool = True, num: int = 3):
            if self._in_servo:
                # Step 1-2: over box (closed at 26 mm); step 3-8: outside box (open at 80 mm).
                q_ret = q_over_box.tolist() if step_seq["i"] < 2 else q_outside.tolist()
                return 0, [q_ret + [0.0], [0.0] * 7, [0.0] * 7]
            return 0, [self._q + [0.0], [0.0] * 7, [0.0] * 7]

        def get_gripper_g2_position(self, *, check_baud: bool = True):
            if not self._in_servo:
                return 0, 84
            # Closed stall gap near desk (26 mm) while over box -> then wide open (80 mm) once outside box.
            return 0, (26 if step_seq["i"] < 2 else 80)

        def get_gripper_status(self):
            # Never report G2_STATUS_CAUGHT (0x02): always stopped (0x00).
            return 0, 0

        def set_mode(self, mode: int) -> int:
            self.mode = mode
            self._in_servo = mode == 1
            return 0

        def set_state(self, state: int) -> int:
            self.state = 2 if state == 0 else state
            return 0

        def get_state(self):
            return 0, self.state

        def set_servo_angle(self, angle, **_kw) -> int:
            self._q = [float(v) for v in angle[:6]]
            return 0

        def set_servo_angle_j(self, angles, **_kw) -> int:
            step_seq["i"] += 1
            return 0

        def set_gripper_g2_position(self, pos, **_kw) -> int:
            return 0

        def disconnect(self) -> None:
            pass

    fake_xarm_pkg = types.ModuleType("xarm")
    fake_wrapper = types.ModuleType("xarm.wrapper")
    fake_wrapper.XArmAPI = _FakeArm  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "xarm", fake_xarm_pkg)
    monkeypatch.setitem(sys.modules, "xarm.wrapper", fake_wrapper)

    class _FakeCam:
        def __init__(self, *_a, **_kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    monkeypatch.setattr(runner_mod, "RealSenseCamera", _FakeCam)
    monkeypatch.setattr(
        runner_mod, "prepare_arm_for_motion", lambda arm, mode=0: (arm.set_mode(mode), arm.set_state(0))
    )
    monkeypatch.setattr(runner_mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        runner_mod.TabletopCubePerceptor,
        "capture_and_detect",
        lambda self, cam, t, warmup=4, samples=3: (
            CubeDetection(
                valid=True,
                reason="ok",
                cube_center_base_m=(0.35, -0.05, 0.00875),
                cube_top_z_m=0.02375,
                cube_height_m=0.030,
                cube_yaw_deg=0.0,
                z_desk_m=-0.00625,
                desk_tilt_deg=0.0,
                desk_point_count=1000,
            ),
            np.zeros((2, 2, 3), dtype=np.uint8),
            np.zeros((2, 2), dtype=np.float32),
            None,
        ),
    )
    monkeypatch.setattr(
        runner_mod.SafetyGuard,
        "validate_step",
        lambda self, **_kw: runner_mod.GuardResult(
            True, q_outside.copy(), np.array([0.35, -0.05, 0.22]), 0.0, 50.0, "a<->b", "ok", (q_outside.copy(),)
        ),
    )
    monkeypatch.setattr(
        runner_mod.G2CommandThrottler,
        "step",
        lambda self, *a, **kw: None,
    )
    runner_mod.main(
        [
            "--checkpoint",
            str(ckpt_path),
            "--mode",
            "air-test",
            "--confirm-motion",
            "--ip",
            "192.0.2.10",
            "--expected-sn",
            "TEST_SN_001",
            "--out-dir",
            str(out_dir),
            "--max-steps",
            "8",
        ]
    )
    summary = json.loads(next(out_dir.glob("*/summary.json")).read_text(encoding="utf-8"))
    trial = summary["trials"][0]
    assert trial["ever_over_box"] is True
    assert trial["grasp_detected"] is False
    assert trial["release_detected"] is False
    assert trial["status"] == "timeout"


def test_p1_1_physical_box_wall_and_dynamic_gripper_gap_guard() -> None:
    from examples.rl.sim2real_pick_place.rl_runner import _compute_yaw_pair_deg

    # Peek must be side-effect free and match step().
    th = G2CommandThrottler(initial_gap_m=0.084, action_scale_gap_m=0.008, deadband_mm=2.0, min_interval_s=0.10)
    th.reset(initial_gap_m=0.084, now_s=0.0)
    peeked = th.peek_target_gap_m(-1.0)
    assert peeked == pytest.approx(0.076)
    assert th.gap_cmd_m == pytest.approx(0.084)
    assert th.last_sent_mm == 84
    assert th.last_send_t == pytest.approx(0.0)
    assert th.step(-1.0, 0.20) == 76
    assert th.gap_cmd_m == pytest.approx(peeked)

    spec = BoxTaskSpec.from_packaging_yaml()
    urdf = compose_calibrated_urdf(DEFAULT_EXPECTED_SN)
    b_nom = build_collision_backend(
        urdf,
        z_desk_m=-0.0061,
        box_spec=spec,
        include_box=True,
        gripper_drive_rad=gripper_g2_gap_m_to_sim_drive(spec.cube_size_m),
    )

    def _run_descend(backend, start_mm, steps, cube_yaw, *, gap_now_m: float, gap_target_m: float):
        guard = SafetyGuard(
            backend,
            ws_x_m=(0.220, 0.540),
            ws_y_m=(-0.250, 0.350),
            z_flange_floor_m=0.18,
            ws_z_max_m=0.440,
        )
        p0 = np.asarray(start_mm, dtype=np.float64) / 1000.0
        aligned_yaw, box_yaw = _compute_yaw_pair_deg((0.350, 0.0), cube_yaw, spec.box_center_xy_m)
        q, _, _ = solve_ik_dls(backend, flange_target_matrix(p0, 45.0), np.zeros(6))
        sp = p0.copy()
        res = None
        for _ in range(steps):
            ee, _ = backend.body_pose_in_base("link6", q)
            res = guard.validate_step(
                action_xyz=np.array([0.0, 0.0, -1.0]),
                ee_setpoint_m=sp,
                ee_pos_m=ee,
                q_current_rad=q,
                aligned_yaw_deg=aligned_yaw,
                box_yaw_deg=box_yaw,
                block_descent=False,
                g2_gap_now_m=gap_now_m,
                g2_gap_target_m=gap_target_m,
            )
            if not res.accepted:
                return res
            q, sp = res.q_next, res.target_pos_m
        return res

    # Case 1: physical box wall rejects real penetration (-10.28 mm).
    res_c1_nom = _run_descend(b_nom, (300.0, 220.0, 339.0), 2, 17.561, gap_now_m=0.030, gap_target_m=0.030)
    assert res_c1_nom is not None and not res_c1_nom.accepted

    # Case 2: 30 mm closed passes (+11.46 mm), while wide-open 84 mm (now or target) rejects.
    # Note: gap 76 mm triggers even earlier at step 1 (8.76 mm < 10.0 mm), proving intermediate-gap sensitivity.
    res_c2_30 = _run_descend(b_nom, (300.0, 242.5, 339.0), 3, 12.622, gap_now_m=0.030, gap_target_m=0.030)
    assert res_c2_30 is not None and res_c2_30.accepted and res_c2_30.min_dist_mm == pytest.approx(11.46, abs=0.1)
    res_c2_tgt84 = _run_descend(b_nom, (300.0, 242.5, 339.0), 3, 12.622, gap_now_m=0.030, gap_target_m=0.084)
    assert res_c2_tgt84 is not None and not res_c2_tgt84.accepted and "gap84mm" in res_c2_tgt84.reason
    res_c2_now84 = _run_descend(b_nom, (300.0, 242.5, 339.0), 3, 12.622, gap_now_m=0.084, gap_target_m=0.076)
    assert (
        res_c2_now84 is not None
        and not res_c2_now84.accepted
        and ("gap84mm" in res_c2_now84.reason or "gap76mm" in res_c2_now84.reason)
    )
    # Direct end-pose check at 84 mm confirms true penetration (-6.96 mm) is caught.
    r_c2_end84 = b_nom.check(res_c2_30.q_next, stage="t", gripper_drive=gripper_g2_gap_m_to_sim_drive(0.084))
    assert r_c2_end84.colliding and r_c2_end84.min_distance_m * 1000.0 == pytest.approx(-6.96, abs=0.1)


@pytest.mark.parametrize(
    ("mode", "end_g_code", "end_g_mm", "end_gs_code", "end_g_status", "expect_abort", "expect_status"),
    [
        ("live", 0, 30, 0, 2, True, "aborted"),
        ("live", 0, 30, 0, 0, True, "aborted"),
        ("live", 23, 30, 0, 2, True, "hardware_fault"),
        ("live", 0, 84, 0, 0, False, "timeout"),
        ("air-test", 0, 15, 0, 0, False, "timeout"),
        ("air-test", 0, 30, 0, 2, True, "aborted"),
    ],
)
def test_p1_3_timeout_holding_halts_without_opening_or_retreating(
    monkeypatch,
    tmp_path: Path,
    mode: str,
    end_g_code: int,
    end_g_mm: int,
    end_gs_code: int,
    end_g_status: int,
    expect_abort: bool,
    expect_status: str,
) -> None:
    import json
    import sys
    import types

    import examples.rl.sim2real_pick_place.rl_runner as runner_mod
    from examples.rl.sim2real_pick_place.perception import CubeDetection

    ckpt_path = _make_verified_dummy_checkpoint(tmp_path / "ckpt")
    out_dir = tmp_path / f"out_{mode}_{end_g_code}_{end_g_mm}_{end_g_status}"

    spec = BoxTaskSpec.from_packaging_yaml()
    urdf = compose_calibrated_urdf(DEFAULT_EXPECTED_SN)
    backend = build_collision_backend(urdf, z_desk_m=-0.008, box_spec=spec, include_box=True)
    q_scan, _, _ = solve_ik_dls(backend, flange_target_matrix((0.32, 0.0, 0.38), 0.0), np.zeros(6))

    post_loop_actions: list[str] = []
    calls: list[tuple[str, object]] = []

    class _FakeArm:
        def __init__(self, *args, **kwargs):
            self.axis = 6
            self.device_type = 6
            self.version = "2.5.0"
            self.error_code = 0
            self.warn_code = 0
            self.state = 2
            self.mode = 0
            self.tcp_offset = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            self.tcp_load = [0.874, [0.0, 0.0, 60.0]]
            self.collision_sensitivity = 2
            self.motor_enable_states = [1] * 6
            self.motor_brake_states = [1] * 6
            self.currents = [0.1] * 6
            self._q = q_scan.tolist()
            self._g2_pos = 84
            self._g2_status = 0
            self._in_servo = False
            self._loop_done = False
            self._servo_steps = 0
            self._opened_after_loop = False
            self._arm = types.SimpleNamespace(_baud_checkset=False, gripper_is_support_status=True)

        def set_baud_checkset_enable(self, enable: bool) -> int:
            self._arm._baud_checkset = enable
            return 0

        def get_robot_sn(self):
            return 0, "TEST_SN_001"

        def get_gripper_err_code(self, *, check_baud: bool = True):
            return 0, 0

        def get_joint_states(self, is_radian: bool = True, num: int = 3):
            return 0, [self._q + [0.0], [0.0] * 7, [0.0] * 7]

        def get_gripper_g2_position(self, *, check_baud: bool = True):
            if self._opened_after_loop:
                return 0, self._g2_pos
            if self._loop_done:
                return end_g_code, end_g_mm
            if self._in_servo:
                return 0, end_g_mm
            return 0, self._g2_pos

        def get_gripper_status(self):
            if self._opened_after_loop:
                return 0, self._g2_status
            if self._loop_done:
                return end_gs_code, end_g_status
            if self._in_servo:
                return 0, end_g_status
            return 0, self._g2_status

        def set_mode(self, mode_val: int) -> int:
            if self._loop_done:
                post_loop_actions.append(f"set_mode({mode_val})")
            self.mode = mode_val
            if mode_val == 1:
                self._in_servo = True
                self._loop_done = False
                self._servo_steps = 0
                self._opened_after_loop = False
            else:
                self._in_servo = False
            return 0

        def set_state(self, state_val: int) -> int:
            calls.append(("set_state", state_val))
            if self._loop_done and state_val == 0:
                post_loop_actions.append("set_state(0)")
            self.state = 2 if state_val == 0 else state_val
            return 0

        def get_state(self):
            return 0, self.state

        def set_servo_angle(self, angle, speed=0.5, is_radian=True, wait=True) -> int:
            if self._loop_done:
                post_loop_actions.append("set_servo_angle")
            self._q = [float(v) for v in angle[:6]]
            return 0

        def set_servo_angle_j(self, angles, is_radian=True) -> int:
            self._q = [float(v) for v in angles[:6]]
            self._servo_steps += 1
            if self._servo_steps >= 1:
                self._loop_done = True
            return 0

        def set_gripper_g2_position(
            self, pos, speed=100, force=50, wait=False, timeout=5, wait_motion=False, check_baud=True
        ):
            _ = (speed, force, wait, timeout, wait_motion, check_baud)
            self._g2_pos = int(round(float(pos)))
            self._g2_status = 0
            if self._loop_done:
                self._opened_after_loop = True
                post_loop_actions.append(f"set_gripper_g2_position({pos})")
            return 0

        def disconnect(self) -> None:
            calls.append(("disconnect", None))

    fake_xarm_pkg = types.ModuleType("xarm")
    fake_wrapper = types.ModuleType("xarm.wrapper")
    fake_wrapper.XArmAPI = _FakeArm  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "xarm", fake_xarm_pkg)
    monkeypatch.setitem(sys.modules, "xarm.wrapper", fake_wrapper)

    class _FakeCam:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(runner_mod, "RealSenseCamera", _FakeCam)
    monkeypatch.setattr(runner_mod, "verify_live_d435_calibration", lambda *a, **kw: None)
    monkeypatch.setattr(
        runner_mod, "prepare_arm_for_motion", lambda arm, mode=0: (arm.set_mode(mode), arm.set_state(0))
    )
    monkeypatch.setattr(runner_mod.time, "sleep", lambda _s: None)
    det_ok = CubeDetection(
        valid=True,
        reason="ok",
        cube_center_base_m=(0.35, -0.05, 0.00875),
        cube_top_z_m=0.02375,
        cube_height_m=0.030,
        cube_yaw_deg=0.0,
        z_desk_m=-0.00625,
        desk_tilt_deg=0.0,
        desk_point_count=1000,
    )
    monkeypatch.setattr(
        runner_mod,
        "_wait_for_live_cube",
        lambda *a, **kw: (det_ok, np.zeros((2, 2, 3), dtype=np.uint8), np.zeros((2, 2), dtype=np.float32)),
    )
    monkeypatch.setattr(
        runner_mod.TabletopCubePerceptor,
        "capture_and_detect",
        lambda self, cam, t, warmup=4, samples=3: (
            det_ok,
            np.zeros((2, 2, 3), dtype=np.uint8),
            np.zeros((2, 2), dtype=np.float32),
            None,
        ),
    )
    monkeypatch.setattr(
        runner_mod.SafetyGuard,
        "validate_step",
        lambda self, **_kw: runner_mod.GuardResult(
            True, q_scan.copy(), np.array([0.32, 0.0, 0.38]), 0.0, 50.0, "a<->b", "ok", (q_scan.copy(),)
        ),
    )
    monkeypatch.setattr(runner_mod.G2CommandThrottler, "step", lambda self, *a, **kw: None)

    argv = [
        "--checkpoint",
        str(ckpt_path),
        "--mode",
        mode,
        "--confirm-motion",
        "--ip",
        "192.0.2.10",
        "--expected-sn",
        "TEST_SN_001",
        "--out-dir",
        str(out_dir),
        "--trials",
        "2",
        "--max-steps",
        "1",
    ]
    if expect_abort:
        with pytest.raises(RuntimeError):
            runner_mod.main(argv)
        assert post_loop_actions == []
        assert ("set_state", 4) in calls
    else:
        runner_mod.main(argv)
        assert "set_gripper_g2_position(84.0)" in post_loop_actions
        assert "set_servo_angle" in post_loop_actions

    summary = json.loads(next(out_dir.glob("*/summary.json")).read_text(encoding="utf-8"))
    assert summary["trials"][0]["status"] == expect_status
    if expect_abort:
        assert len(summary["trials"]) == 1
    else:
        assert len(summary["trials"]) == 2


@pytest.mark.parametrize(
    "scenario",
    ["empty_claw_flyover", "below_rim_release", "empty_closed_outside_box", "valid_in_box_release"],
)
def test_p1_4_release_requires_in_box_transition_above_rim(
    monkeypatch,
    tmp_path: Path,
    scenario: str,
) -> None:
    import json
    import sys
    import types

    import examples.rl.sim2real_pick_place.rl_runner as runner_mod
    from examples.rl.sim2real_pick_place.box_geometry import (
        _urdf_drive_joint_z_from_link6,
        g2_pad_heights_below_link6_m,
    )
    from examples.rl.sim2real_pick_place.perception import CubeDetection

    ckpt_path = _make_verified_dummy_checkpoint(tmp_path / "ckpt")
    out_dir = tmp_path / f"out_{scenario}"

    spec = BoxTaskSpec.from_packaging_yaml()
    urdf = compose_calibrated_urdf(DEFAULT_EXPECTED_SN)
    backend = build_collision_backend(urdf, z_desk_m=-0.008, box_spec=spec, include_box=True)
    pad_below, _ = g2_pad_heights_below_link6_m(
        spec.cube_size_m, drive_z_from_link6_m=_urdf_drive_joint_z_from_link6(urdf)
    )
    rim_z = spec.rim_z_m(-0.008)
    q_scan, _, _ = solve_ik_dls(backend, flange_target_matrix((0.32, 0.0, 0.38), 0.0), np.zeros(6))

    # Build step-by-step (ee_pos_m, g2_mm, g2_status) trajectories.
    if scenario == "empty_claw_flyover":
        # Repro from review_041_recheck P1-4: caught outside, opened at Y=80/120 mm, empty flyover at Y=224 mm.
        traj = [
            ((0.30, 0.02, 0.40), 28, 2),
            ((0.30, 0.04, 0.40), 28, 2),
            ((0.30, 0.08, 0.40), 55, 0),
            ((0.30, 0.12, 0.40), 80, 0),
            ((0.30, 0.224, 0.40), 80, 0),
            ((0.30, 0.224, 0.40), 80, 0),
            ((0.30, 0.224, 0.40), 80, 0),
            ((0.30, 0.224, 0.40), 80, 0),
            ((0.30, 0.224, 0.40), 80, 0),
        ]
    elif scenario == "below_rim_release":
        # Pad center sits 5 mm below rim_z (previously allowed by rim_z - 0.010).
        z_below_rim_flange = rim_z - 0.005 + pad_below
        traj = [
            ((0.30, 0.25, z_below_rim_flange), 28, 2),
            ((0.30, 0.25, z_below_rim_flange), 35, 1),
            ((0.30, 0.25, z_below_rim_flange), 45, 1),
            ((0.30, 0.25, z_below_rim_flange), 60, 0),
            ((0.30, 0.25, z_below_rim_flange), 84, 0),
        ]
    elif scenario == "empty_closed_outside_box":
        # Review #05: caught at Y=160 mm gap 28 mm, then empty-closed outside box down to 15 mm,
        # enters box at Y=220 mm empty-closed and opens to 55 mm -> must NOT count as released.
        traj = [
            ((0.30, 0.16, 0.42), 28, 2),
            ((0.30, 0.16, 0.42), 24, 0),
            ((0.30, 0.16, 0.42), 20, 0),
            ((0.30, 0.16, 0.42), 16, 0),
            ((0.30, 0.16, 0.42), 15, 0),
            ((0.30, 0.16, 0.42), 15, 0),
            ((0.30, 0.22, 0.42), 15, 0),
            ((0.30, 0.22, 0.42), 28, 1),
            ((0.30, 0.22, 0.42), 35, 1),
            ((0.30, 0.22, 0.42), 45, 1),
            ((0.30, 0.22, 0.42), 55, 0),
        ]
    else:
        # Carried into box above rim, opened past 40 mm in box, finished opening to 58 mm while retreating.
        traj = [
            ((0.30, 0.10, 0.42), 28, 2),
            ((0.30, 0.24, 0.42), 28, 2),
            ((0.30, 0.25, 0.42), 33, 1),
            ((0.30, 0.25, 0.42), 42, 1),
            ((0.30, 0.21, 0.42), 58, 1),
        ]

    step_idx = {"i": 0}

    class _FakeArm:
        def __init__(self, *args, **kwargs):
            self.axis = 6
            self.device_type = 6
            self.version = "2.5.0"
            self.error_code = 0
            self.warn_code = 0
            self.state = 2
            self.mode = 0
            self.tcp_offset = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            self.tcp_load = [0.874, [0.0, 0.0, 60.0]]
            self.collision_sensitivity = 2
            self.motor_enable_states = [1] * 6
            self.motor_brake_states = [1] * 6
            self.currents = [0.1] * 6
            self._q = q_scan.tolist()
            self._in_servo = False
            self._g2_pos = 84
            self._g2_status = 0
            self._arm = types.SimpleNamespace(_baud_checkset=False, gripper_is_support_status=True)

        def set_baud_checkset_enable(self, enable: bool) -> int:
            self._arm._baud_checkset = enable
            return 0

        def get_robot_sn(self):
            return 0, "TEST_SN_001"

        def get_gripper_err_code(self, *, check_baud: bool = True):
            return 0, 0

        def get_joint_states(self, is_radian: bool = True, num: int = 3):
            return 0, [self._q + [0.0], [0.0] * 7, [0.0] * 7]

        def get_gripper_g2_position(self, *, check_baud: bool = True):
            if self._in_servo:
                idx = min(step_idx["i"], len(traj) - 1)
                return 0, traj[idx][1]
            return 0, self._g2_pos

        def get_gripper_status(self):
            if self._in_servo:
                idx = min(step_idx["i"], len(traj) - 1)
                return 0, traj[idx][2]
            return 0, self._g2_status

        def set_mode(self, mode_val: int) -> int:
            self.mode = mode_val
            self._in_servo = mode_val == 1
            return 0

        def set_state(self, state_val: int) -> int:
            self.state = 2 if state_val == 0 else state_val
            return 0

        def get_state(self):
            return 0, self.state

        def set_servo_angle(self, angle, speed=0.5, is_radian=True, wait=True) -> int:
            self._q = [float(v) for v in angle[:6]]
            return 0

        def set_servo_angle_j(self, angles, is_radian=True) -> int:
            self._q = [float(v) for v in angles[:6]]
            return 0

        def set_gripper_g2_position(
            self, pos, speed=100, force=50, wait=False, timeout=5, wait_motion=False, check_baud=True
        ):
            _ = (speed, force, wait, timeout, wait_motion, check_baud)
            self._g2_pos = int(round(float(pos)))
            self._g2_status = 0
            return 0

        def disconnect(self) -> None:
            pass

    fake_xarm_pkg = types.ModuleType("xarm")
    fake_wrapper = types.ModuleType("xarm.wrapper")
    fake_wrapper.XArmAPI = _FakeArm  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "xarm", fake_xarm_pkg)
    monkeypatch.setitem(sys.modules, "xarm.wrapper", fake_wrapper)

    class _FakeCam:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(runner_mod, "RealSenseCamera", _FakeCam)
    monkeypatch.setattr(runner_mod, "verify_live_d435_calibration", lambda *a, **kw: None)
    monkeypatch.setattr(
        runner_mod, "prepare_arm_for_motion", lambda arm, mode=0: (arm.set_mode(mode), arm.set_state(0))
    )
    monkeypatch.setattr(runner_mod.time, "sleep", lambda _s: None)
    det_pre = CubeDetection(
        valid=True,
        reason="ok",
        cube_center_base_m=(0.35, -0.05, 0.00875),
        cube_top_z_m=0.02375,
        cube_height_m=0.030,
        cube_yaw_deg=0.0,
        z_desk_m=-0.00625,
        desk_tilt_deg=0.0,
        desk_point_count=1000,
    )
    det_post_empty = CubeDetection(valid=False, reason=next(iter(runner_mod.EMPTY_SPAWN_REASONS)))
    monkeypatch.setattr(
        runner_mod,
        "_wait_for_live_cube",
        lambda *a, **kw: (det_pre, np.zeros((2, 2, 3), dtype=np.uint8), np.zeros((2, 2), dtype=np.float32)),
    )
    monkeypatch.setattr(
        runner_mod.TabletopCubePerceptor,
        "capture_and_detect",
        lambda self, cam, t, warmup=4, samples=3: (
            det_post_empty,
            np.zeros((2, 2, 3), dtype=np.uint8),
            np.zeros((2, 2), dtype=np.float32),
            None,
        ),
    )

    orig_body_pose = runner_mod.MujocoCollisionBackend.body_pose_in_base

    def _patched_body_pose(self_b, link_name: str, q_val: np.ndarray):
        pos, rot = orig_body_pose(self_b, link_name, q_val)
        if link_name == "link6" and step_idx["i"] < len(traj):
            # Only override inside servo loop once fake guard advances step_idx.
            return np.asarray(traj[step_idx["i"]][0], dtype=np.float64), rot
        return pos, rot

    def _fake_validate(self_g, **_kw):
        idx = min(step_idx["i"], len(traj) - 1)
        pos = np.asarray(traj[idx][0], dtype=np.float64)
        step_idx["i"] += 1
        return runner_mod.GuardResult(True, q_scan.copy(), pos, 0.0, 50.0, "a<->b", "ok", (q_scan.copy(),))

    monkeypatch.setattr(runner_mod.SafetyGuard, "validate_step", _fake_validate)
    monkeypatch.setattr(runner_mod.G2CommandThrottler, "step", lambda self, *a, **kw: None)

    # Patch body_pose_in_base only during servo steps via arm mode check.
    in_servo_flag = {"on": False}
    orig_prep = runner_mod.prepare_arm_for_motion

    def _track_prep(arm, mode=0):
        in_servo_flag["on"] = mode == 1
        return orig_prep(arm, mode=mode)

    monkeypatch.setattr(runner_mod, "prepare_arm_for_motion", _track_prep)
    monkeypatch.setattr(
        runner_mod.MujocoCollisionBackend,
        "body_pose_in_base",
        lambda self_b, link, q: (
            _patched_body_pose(self_b, link, q)
            if (in_servo_flag["on"] and link == "link6")
            else orig_body_pose(self_b, link, q)
        ),
    )

    runner_mod.main(
        [
            "--checkpoint",
            str(ckpt_path),
            "--mode",
            "live",
            "--confirm-motion",
            "--ip",
            "192.0.2.10",
            "--expected-sn",
            "TEST_SN_001",
            "--out-dir",
            str(out_dir),
            "--max-steps",
            str(len(traj)),
        ]
    )
    summary = json.loads(next(out_dir.glob("*/summary.json")).read_text(encoding="utf-8"))
    trial = summary["trials"][0]
    if scenario == "valid_in_box_release":
        assert trial["status"] == "completed"
        assert trial["grasp_detected"] is True
        assert trial["release_detected"] is True
        assert summary["metrics"]["passed_trials"] == 1
    else:
        assert trial["status"] == "timeout"
        assert trial["release_detected"] is False
        assert summary["metrics"]["passed_trials"] == 0
        if scenario == "below_rim_release":
            assert trial["ever_over_box"] is False


@pytest.mark.parametrize("fail_at", ["scan", "policy_start"])
def test_p1_6_nan_ik_residual_rejected_before_motion(monkeypatch, tmp_path: Path, fail_at: str) -> None:
    import sys
    import types

    import examples.rl.sim2real_pick_place.deterministic_pick_place as det_mod
    import examples.rl.sim2real_pick_place.rl_runner as runner_mod
    from examples.rl.sim2real_pick_place.box_geometry import validate_ik_solution
    from examples.rl.sim2real_pick_place.perception import CubeDetection

    q_ok = np.zeros(6, dtype=np.float64)
    assert np.allclose(validate_ik_solution(q_ok, 0.0001, 0.05, label="ok"), q_ok)
    for bad_q, bad_pe, bad_re in [
        (q_ok, float("nan"), 0.0),
        (q_ok, 0.0, float("nan")),
        (q_ok, float("inf"), 0.0),
        (np.array([0.0, float("nan"), 0.0, 0.0, 0.0, 0.0]), 0.0, 0.0),
    ]:
        with pytest.raises(RuntimeError, match="IK failed"):
            validate_ik_solution(bad_q, bad_pe, bad_re, label="unit")

    ckpt_path = _make_verified_dummy_checkpoint(tmp_path / "ckpt")
    out_dir = tmp_path / f"out_{fail_at}"
    spec = BoxTaskSpec.from_packaging_yaml()
    urdf = compose_calibrated_urdf(DEFAULT_EXPECTED_SN)
    backend = build_collision_backend(urdf, z_desk_m=-0.008, box_spec=spec, include_box=True)
    q_scan, _, _ = solve_ik_dls(backend, flange_target_matrix((0.32, 0.0, 0.38), 0.0), np.zeros(6))

    # Deterministic planner must also reject NaN IK residual.
    det_ok = CubeDetection(
        valid=True,
        reason="ok",
        cube_center_base_m=(0.35, -0.05, 0.00875),
        cube_top_z_m=0.02375,
        cube_height_m=0.030,
        cube_yaw_deg=0.0,
        z_desk_m=-0.00625,
        desk_tilt_deg=0.0,
        desk_point_count=1000,
    )
    if fail_at == "scan":
        monkeypatch.setattr(det_mod, "solve_ik_dls", lambda *a, **kw: (q_scan.copy(), float("nan"), 0.0))
        with pytest.raises(RuntimeError, match="SCAN IK failed"):
            det_mod.plan_pick_place_trial(backend, urdf, spec, q_scan, det_ok)

    moves: list[str] = []
    modes: list[int] = []

    class _FakeArm:
        def __init__(self, *args, **kwargs):
            self.axis = 6
            self.device_type = 6
            self.version = "2.5.0"
            self.error_code = 0
            self.warn_code = 0
            self.state = 2
            self.mode = 0
            self.tcp_offset = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            self.tcp_load = [0.874, [0.0, 0.0, 60.0]]
            self.collision_sensitivity = 2
            self.motor_enable_states = [1] * 6
            self.motor_brake_states = [1] * 6
            self.currents = [0.1] * 6
            self._q = q_scan.tolist()
            self._arm = types.SimpleNamespace(_baud_checkset=False, gripper_is_support_status=True)

        def set_baud_checkset_enable(self, enable: bool) -> int:
            self._arm._baud_checkset = enable
            return 0

        def get_robot_sn(self):
            return 0, "TEST_SN_001"

        def get_gripper_err_code(self, *, check_baud: bool = True):
            return 0, 0

        def get_joint_states(self, is_radian: bool = True, num: int = 3):
            return 0, [self._q + [0.0], [0.0] * 7, [0.0] * 7]

        def get_gripper_g2_position(self, *, check_baud: bool = True):
            return 0, 84

        def get_gripper_status(self):
            return 0, 0

        def set_mode(self, mode_val: int) -> int:
            modes.append(mode_val)
            self.mode = mode_val
            return 0

        def set_state(self, state_val: int) -> int:
            self.state = 2 if state_val == 0 else state_val
            return 0

        def get_state(self):
            return 0, self.state

        def set_servo_angle(self, angle, speed=0.5, is_radian=True, wait=True) -> int:
            moves.append("movej")
            self._q = [float(v) for v in angle[:6]]
            return 0

        def set_gripper_g2_position(self, *args, **kwargs):
            return 0

        def disconnect(self) -> None:
            pass

    fake_xarm_pkg = types.ModuleType("xarm")
    fake_wrapper = types.ModuleType("xarm.wrapper")
    fake_wrapper.XArmAPI = _FakeArm  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "xarm", fake_xarm_pkg)
    monkeypatch.setitem(sys.modules, "xarm.wrapper", fake_wrapper)

    class _FakeCam:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(runner_mod, "RealSenseCamera", _FakeCam)
    monkeypatch.setattr(
        runner_mod, "prepare_arm_for_motion", lambda arm, mode=0: (arm.set_mode(mode), arm.set_state(0))
    )
    monkeypatch.setattr(runner_mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        runner_mod.TabletopCubePerceptor,
        "capture_and_detect",
        lambda self, cam, t, warmup=4, samples=3: (
            det_ok,
            np.zeros((2, 2, 3), dtype=np.uint8),
            np.zeros((2, 2), dtype=np.float32),
            None,
        ),
    )

    ik_calls = {"n": 0}

    def _nan_ik(*args, **kwargs):
        ik_calls["n"] += 1
        if (fail_at == "scan" and ik_calls["n"] == 1) or (fail_at == "policy_start" and ik_calls["n"] == 2):
            return q_scan.copy(), float("nan"), 0.0
        return q_scan.copy(), 0.0, 0.0

    monkeypatch.setattr(runner_mod, "solve_ik_dls", _nan_ik)

    with pytest.raises(RuntimeError, match="IK failed"):
        runner_mod.main(
            [
                "--checkpoint",
                str(ckpt_path),
                "--mode",
                "air-test",
                "--confirm-motion",
                "--ip",
                "192.0.2.10",
                "--expected-sn",
                "TEST_SN_001",
                "--out-dir",
                str(out_dir),
                "--max-steps",
                "2",
            ]
        )
    assert 1 not in modes
    assert len(moves) == (0 if fail_at == "scan" else 1)


def test_p1_7_unified_min_clearance_validates_nan_and_negative() -> None:
    from types import SimpleNamespace

    import examples.rl.sim2real_pick_place.rl_runner as runner_mod

    spec = BoxTaskSpec.from_packaging_yaml()
    urdf = compose_calibrated_urdf(DEFAULT_EXPECTED_SN)
    backend = build_collision_backend(urdf, z_desk_m=-0.008, box_spec=spec, include_box=True)

    # SafetyGuard must reject NaN, inf, and negative clearances.
    for bad in (float("nan"), float("inf"), float("-inf"), -0.001):
        with pytest.raises(ValueError, match="min_clearance_m"):
            SafetyGuard(
                backend,
                ws_x_m=(0.22, 0.54),
                ws_y_m=(-0.25, 0.35),
                z_flange_floor_m=0.176,
                ws_z_max_m=0.440,
                min_clearance_m=bad,
            )

    # CLI must reject NaN/inf/negative --min-clearance-mm and --inter-trial-wait-s before hardware connect.
    for flag, val in (
        ("--min-clearance-mm", "nan"),
        ("--min-clearance-mm", "-1"),
        ("--min-clearance-mm", "inf"),
        ("--inter-trial-wait-s", "nan"),
        ("--inter-trial-wait-s", "-0.5"),
    ):
        with pytest.raises(SystemExit):
            runner_mod.main(["--ip", "192.0.2.10", flag, val])

    # Default unified 3 mm clearance applies regardless of Z height (e.g., rejects 2.5 mm, accepts 3.5 mm).
    q_seed = np.array([0.0, -0.35, -0.95, 0.0, 1.30, 0.0], dtype=np.float64)
    q_ok, _, _ = solve_ik_dls(backend, flange_target_matrix((0.35, -0.04, 0.176), 0.0), q_seed)

    class _StubBackend:
        def __init__(self, dist_m: float):
            self._dist_m = dist_m
            self.mujoco = backend.mujoco
            self.model = backend.model
            self.data = backend.data
            self.full_q = backend.full_q

        def body_pose_in_base(self, link: str, q: np.ndarray):
            return backend.body_pose_in_base(link, q)

        def check(self, q: np.ndarray, *, stage: str, gripper_drive: float | None = None):
            _ = (q, stage, gripper_drive)
            return SimpleNamespace(
                min_distance_m=self._dist_m, colliding=False, link_a="left_finger", link_b="desk", environment=True
            )

    ee_low, _ = backend.body_pose_in_base("link6", q_ok)
    g_reject = SafetyGuard(
        _StubBackend(0.0025),  # type: ignore[arg-type]
        ws_x_m=(0.22, 0.54),
        ws_y_m=(-0.25, 0.35),
        z_flange_floor_m=0.176,
        ws_z_max_m=0.440,
    )
    assert g_reject.min_clearance_m == pytest.approx(0.003)
    res_rej = g_reject.validate_step(
        action_xyz=np.zeros(3),
        ee_setpoint_m=ee_low,
        ee_pos_m=ee_low,
        q_current_rad=q_ok,
        aligned_yaw_deg=0.0,
        box_yaw_deg=0.0,
    )
    assert not res_rej.accepted and "<3.0mm" in res_rej.reason

    g_accept = SafetyGuard(
        _StubBackend(0.0035),  # type: ignore[arg-type]
        ws_x_m=(0.22, 0.54),
        ws_y_m=(-0.25, 0.35),
        z_flange_floor_m=0.176,
        ws_z_max_m=0.440,
    )
    res_ok = g_accept.validate_step(
        action_xyz=np.zeros(3),
        ee_setpoint_m=ee_low,
        ee_pos_m=ee_low,
        q_current_rad=q_ok,
        aligned_yaw_deg=0.0,
        box_yaw_deg=0.0,
    )
    assert res_ok.accepted


def test_p2_3_dry_run_fails_closed_when_cube_detection_invalid(monkeypatch, tmp_path: Path) -> None:
    import json
    import sys
    import types

    import examples.rl.sim2real_pick_place.rl_runner as runner_mod
    from examples.rl.sim2real_pick_place.perception import CubeDetection

    ckpt_path = _make_verified_dummy_checkpoint(tmp_path / "ckpt")
    out_dir = tmp_path / "out_dry_invalid"
    spec = BoxTaskSpec.from_packaging_yaml()
    urdf = compose_calibrated_urdf(DEFAULT_EXPECTED_SN)
    backend = build_collision_backend(urdf, z_desk_m=-0.008, box_spec=spec, include_box=True)
    q_scan, _, _ = solve_ik_dls(backend, flange_target_matrix((0.32, 0.0, 0.38), 0.0), np.zeros(6))

    class _FakeArm:
        def __init__(self, *args, **kwargs):
            self.axis = 6
            self.device_type = 6
            self.version = "2.5.0"
            self.error_code = 0
            self.warn_code = 0
            self.state = 2
            self.mode = 0
            self.tcp_offset = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            self.tcp_load = [0.874, [0.0, 0.0, 60.0]]
            self.collision_sensitivity = 2
            self.motor_enable_states = [1] * 6
            self.motor_brake_states = [1] * 6
            self.currents = [0.1] * 6
            self._q = q_scan.tolist()
            self._arm = types.SimpleNamespace(_baud_checkset=False, gripper_is_support_status=True)

        def set_baud_checkset_enable(self, enable: bool) -> int:
            self._arm._baud_checkset = enable
            return 0

        def get_robot_sn(self):
            return 0, "TEST_SN_001"

        def get_gripper_err_code(self, *, check_baud: bool = True):
            return 0, 0

        def get_joint_states(self, is_radian: bool = True, num: int = 3):
            return 0, [self._q + [0.0], [0.0] * 7, [0.0] * 7]

        def get_gripper_g2_position(self, *, check_baud: bool = True):
            return 0, 84

        def get_gripper_status(self):
            return 0, 0

        def get_state(self):
            return 0, self.state

        def disconnect(self) -> None:
            pass

    fake_xarm_pkg = types.ModuleType("xarm")
    fake_wrapper = types.ModuleType("xarm.wrapper")
    fake_wrapper.XArmAPI = _FakeArm  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "xarm", fake_xarm_pkg)
    monkeypatch.setitem(sys.modules, "xarm.wrapper", fake_wrapper)

    class _FakeCam:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(runner_mod, "RealSenseCamera", _FakeCam)
    monkeypatch.setattr(runner_mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        runner_mod.TabletopCubePerceptor,
        "capture_and_detect",
        lambda self, cam, t, warmup=6, samples=3: (
            CubeDetection(valid=False, reason="insufficient valid cube depths: 0"),
            np.zeros((2, 2, 3), dtype=np.uint8),
            np.zeros((2, 2), dtype=np.float32),
            None,
        ),
    )

    with pytest.raises(RuntimeError, match="dry-run cube perception failed"):
        runner_mod.main(
            [
                "--checkpoint",
                str(ckpt_path),
                "--mode",
                "dry-run",
                "--ip",
                "192.0.2.10",
                "--expected-sn",
                "TEST_SN_001",
                "--out-dir",
                str(out_dir),
            ]
        )

    summary = json.loads(next(out_dir.glob("*/summary.json")).read_text(encoding="utf-8"))
    assert summary["dry_run"]["cube_valid"] is False
    assert "insufficient valid cube depths" in summary["dry_run"]["cube_reason"]
    assert summary["dry_run"]["guard_accepted"] is True


def test_p2_5_select_audit_subset_covers_fast_and_slow_episodes() -> None:
    from examples.rl.sim2real_pick_place.rl.audit_policy import select_audit_subset

    # Simulate 32 episodes ordered by completion time: 16 fast (60..75 steps) + 16 slow/timeout (76..200 steps).
    lengths = list(range(60, 76)) + list(range(76, 91)) + [200]
    trajs = [{"q_arm": np.zeros((n, 6), dtype=np.float32)} for n in lengths]

    sub = select_audit_subset(trajs, 16)
    sub_lengths = [int(t["q_arm"].shape[0]) for t in sub]
    assert len(sub) == 16
    assert len(set(sub_lengths)) == 16
    assert min(sub_lengths) == 60
    assert max(sub_lengths) == 200
    assert sum(1 for n in sub_lengths if n >= 76) == 8

    assert select_audit_subset(trajs, 0) == []
    assert [int(t["q_arm"].shape[0]) for t in select_audit_subset(trajs, 1)] == [200]
    assert len(select_audit_subset(trajs, 64)) == 32


def test_p2_6_spawn_zone_aligned_across_box_geometry_perception_and_train_config() -> None:
    import yaml

    from examples.rl.sim2real_pick_place.box_geometry import SPAWN_X_RANGE_M, SPAWN_Y_RANGE_M
    from examples.rl.sim2real_pick_place.perception import CubePerceptionConfig

    train_cfg = yaml.safe_load((ROOT / "rl/train_config.yaml").read_text(encoding="utf-8"))
    env_cfg = train_cfg["environment"]
    assert SPAWN_X_RANGE_M == tuple(float(v) for v in env_cfg["spawn_x_range_m"])
    assert SPAWN_Y_RANGE_M == tuple(float(v) for v in env_cfg["spawn_y_range_m"])
    p_cfg = CubePerceptionConfig()
    assert p_cfg.spawn_x_range_m == SPAWN_X_RANGE_M
    assert p_cfg.spawn_y_range_m == SPAWN_Y_RANGE_M


def test_safety_guard_broadphase_q_cmd_prev_continuity_and_accel_clamp() -> None:
    import time

    from examples.rl.sim2real_pick_place.rl_runner import G2_MAX_REACH_GAP_M

    spec = BoxTaskSpec.from_packaging_yaml()
    urdf = compose_calibrated_urdf(DEFAULT_EXPECTED_SN)
    backend = build_collision_backend(
        urdf,
        z_desk_m=-0.0061,
        box_spec=spec,
        include_box=True,
        gripper_drive_rad=gripper_g2_gap_m_to_sim_drive(0.030),
    )
    guard = SafetyGuard(
        backend,
        ws_x_m=(0.22, 0.54),
        ws_y_m=(-0.25, 0.35),
        z_flange_floor_m=0.1782,
        ws_z_max_m=0.440,
        speed_scale=1.0,
    )
    q_seed = np.array([0.0, -0.35, -0.95, 0.0, 1.30, 0.0], dtype=np.float64)
    q_p0, _, _ = solve_ik_dls(backend, flange_target_matrix((0.35, -0.05, 0.30), 0.0), q_seed)
    ee_p0, _ = backend.body_pose_in_base("link6", q_p0)

    # 1. Broad-phase validate_step must run well under 3 ms even across the 18 mm linkage peak.
    t0 = time.perf_counter()
    res1 = guard.validate_step(
        action_xyz=np.array([0.0, 0.0, -1.0]),
        ee_setpoint_m=ee_p0,
        ee_pos_m=ee_p0,
        q_current_rad=q_p0,
        q_cmd_prev_rad=q_p0,
        dq_prev_rad=np.zeros(6, dtype=np.float64),
        aligned_yaw_deg=0.0,
        box_yaw_deg=15.0,
        g2_gap_now_m=0.025,
        g2_gap_target_m=0.015,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert G2_MAX_REACH_GAP_M == pytest.approx(0.018)
    assert res1.accepted and len(res1.q_substeps) == 4
    assert elapsed_ms < 5.0, f"expected broad-phase validate_step < 5 ms, got {elapsed_ms:.2f} ms"

    # 2. Interpolating from q_cmd_prev must stay monotonic (zero pullback) even when q_arm lags behind.
    q_lag = q_p0.copy()
    dq1 = res1.q_next - q_p0
    res2 = guard.validate_step(
        action_xyz=np.array([0.0, 0.0, -1.0]),
        ee_setpoint_m=res1.target_pos_m,
        ee_pos_m=ee_p0,
        q_current_rad=q_lag,
        q_cmd_prev_rad=res1.q_next,
        dq_prev_rad=dq1,
        aligned_yaw_deg=0.0,
        box_yaw_deg=15.0,
        g2_gap_now_m=0.025,
        g2_gap_target_m=0.025,
    )
    assert res2.accepted
    # Substep 1 must move in the same direction as step 2 (no backward pullback toward q_lag).
    step2_dir = res2.q_next - res1.q_next
    sub1_dir = res2.q_substeps[0] - res1.q_next
    assert np.allclose(sub1_dir, 0.25 * step2_dir, atol=1e-9)

    # 3. Excessive tracking divergence between q_cmd_prev and q_arm must fail closed.
    q_far = res1.q_next.copy()
    q_far[1] += 0.35
    res_track = guard.validate_step(
        action_xyz=np.zeros(3),
        ee_setpoint_m=res1.target_pos_m,
        ee_pos_m=ee_p0,
        q_current_rad=q_lag,
        q_cmd_prev_rad=q_far,
        aligned_yaw_deg=0.0,
        box_yaw_deg=15.0,
    )
    assert not res_track.accepted and res_track.reason.startswith("tracking_err_")

    # 4. Abrupt full-speed reversal must be rate-limited by max_step_accel_rad and still collision-checked.
    dq_fast_down = np.array([0.0, 0.035, -0.035, 0.0, 0.0, 0.0], dtype=np.float64)
    res_rev = guard.validate_step(
        action_xyz=np.array([0.0, 0.0, 1.0]),
        ee_setpoint_m=res2.target_pos_m,
        ee_pos_m=res2.target_pos_m,
        q_current_rad=res2.q_next,
        q_cmd_prev_rad=res2.q_next,
        dq_prev_rad=dq_fast_down,
        aligned_yaw_deg=0.0,
        box_yaw_deg=15.0,
        g2_gap_now_m=0.027,
        g2_gap_target_m=0.027,
    )
    assert res_rev.accepted
    dq_rev = res_rev.q_next - res2.q_next
    assert float(np.max(np.abs(dq_rev - dq_fast_down))) <= guard.max_step_accel_rad + 1e-9
    fk_rev, _ = backend.body_pose_in_base("link6", res_rev.q_next)
    assert np.allclose(res_rev.target_pos_m, fk_rev, atol=1e-6)


def test_review_02_accel_clamp_and_substeps_enforce_cartesian_floor_and_workspace() -> None:
    spec = BoxTaskSpec.from_packaging_yaml()
    urdf = compose_calibrated_urdf(DEFAULT_EXPECTED_SN)
    backend = build_collision_backend(
        urdf,
        z_desk_m=-0.0061,
        box_spec=spec,
        include_box=True,
        gripper_drive_rad=gripper_g2_gap_m_to_sim_drive(0.030),
    )
    guard = SafetyGuard(
        backend,
        ws_x_m=(0.220, 0.540),
        ws_y_m=(-0.250, 0.350),
        z_flange_floor_m=0.1782,
        ws_z_max_m=0.440,
        speed_scale=1.0,
    )
    q_seed = np.array([0.0, -0.35, -0.95, 0.0, 1.30, 0.0], dtype=np.float64)

    # Counterexample A: 3 downward steps then block_descent=True with [1,0,0] must NEVER descend or exceed accel limit.
    q, _, _ = solve_ik_dls(backend, flange_target_matrix((0.350, 0.0, 0.230), 0.0), q_seed)
    sp, _ = backend.body_pose_in_base("link6", q)
    dq_prev = np.zeros(6, dtype=np.float64)
    for step_idx, (act_xyz, block_desc) in enumerate(
        [
            ([0.0, 0.0, -1.0], False),
            ([0.0, 0.0, -1.0], False),
            ([0.0, 0.0, -1.0], False),
            ([1.0, 0.0, 0.0], True),
        ]
    ):
        ee, _ = backend.body_pose_in_base("link6", q)
        res = guard.validate_step(
            action_xyz=np.asarray(act_xyz, dtype=np.float64),
            ee_setpoint_m=sp,
            ee_pos_m=ee,
            q_current_rad=q,
            q_cmd_prev_rad=q,
            dq_prev_rad=dq_prev,
            aligned_yaw_deg=0.0,
            box_yaw_deg=45.0,
            block_descent=block_desc,
            g2_gap_now_m=0.030,
            g2_gap_target_m=0.030,
        )
        if step_idx < 3:
            assert res.accepted, res.reason
            dq_prev = res.q_next - q
            q = res.q_next.copy()
            sp = res.target_pos_m.copy()
        else:
            if res.accepted:
                assert float(res.target_pos_m[2]) >= float(ee[2]) - 1e-4
                assert (
                    float(np.max(np.abs((res.q_next - q) - dq_prev))) <= float(guard.max_step_accel_rad or 0.0) + 1e-9
                )
            else:
                assert "z_below_floor" in res.reason

    # Counterexample B: 5x [1,0,0] from X=500 mm must NEVER overshoot ws_x upper bound 540 mm
    # (predictive braking keeps sequential steps inside bounds, while injecting high unbraked
    # momentum right at the boundary must still fail closed with ws_x_out).
    q_x, _, _ = solve_ik_dls(backend, flange_target_matrix((0.500, 0.0, 0.230), 0.0), q_seed)
    sp_x, _ = backend.body_pose_in_base("link6", q_x)
    dq_x = np.zeros(6, dtype=np.float64)
    for _ in range(5):
        ee_x, _ = backend.body_pose_in_base("link6", q_x)
        res_x = guard.validate_step(
            action_xyz=np.array([1.0, 0.0, 0.0]),
            ee_setpoint_m=sp_x,
            ee_pos_m=ee_x,
            q_current_rad=q_x,
            q_cmd_prev_rad=q_x,
            dq_prev_rad=dq_x,
            aligned_yaw_deg=0.0,
            box_yaw_deg=45.0,
            g2_gap_now_m=0.030,
            g2_gap_target_m=0.030,
        )
        assert res_x.accepted, res_x.reason
        assert float(np.max(np.abs((res_x.q_next - q_x) - dq_x))) <= float(guard.max_step_accel_rad or 0.0) + 1e-9
        for q_sub in res_x.q_substeps:
            fk_s, _ = backend.body_pose_in_base("link6", q_sub)
            assert float(fk_s[0]) <= 0.540 + 1e-3
        dq_x = res_x.q_next - q_x
        q_x = res_x.q_next.copy()
        sp_x = res_x.target_pos_m.copy()

    # Injecting excessive outward momentum at the ws_x=540 mm boundary must still reject fail-closed.
    q_wall, _, _ = solve_ik_dls(backend, flange_target_matrix((0.539, 0.0, 0.230), 0.0), q_seed)
    q_past, _, _ = solve_ik_dls(backend, flange_target_matrix((0.560, 0.0, 0.230), 0.0), q_wall)
    fk_wall, _ = backend.body_pose_in_base("link6", q_wall)
    res_wall = guard.validate_step(
        action_xyz=np.array([1.0, 0.0, 0.0]),
        ee_setpoint_m=fk_wall,
        ee_pos_m=fk_wall,
        q_current_rad=q_wall,
        q_cmd_prev_rad=q_wall,
        dq_prev_rad=q_past - q_wall,
        aligned_yaw_deg=0.0,
        box_yaw_deg=45.0,
        g2_gap_now_m=0.030,
        g2_gap_target_m=0.030,
    )
    assert not res_wall.accepted and "ws_x_out" in res_wall.reason

    # Counterexample D (real-robot regression): full-speed descent at speed_scale 0.6 and 1.0
    # into z_flange_floor_m must smoothly brake onto the floor with zero overshoot and zero reject.
    for ss_val, z0_val in ((0.6, 0.221), (1.0, 0.223)):
        guard_ss = SafetyGuard(
            backend,
            ws_x_m=(0.220, 0.540),
            ws_y_m=(-0.250, 0.350),
            z_flange_floor_m=0.17852,
            ws_z_max_m=0.440,
            speed_scale=ss_val,
        )
        q_d, _, _ = solve_ik_dls(backend, flange_target_matrix((0.312, -0.098, z0_val), -27.7), q_seed)
        sp_d, _ = backend.body_pose_in_base("link6", q_d)
        dq_d = np.zeros(6, dtype=np.float64)
        for _ in range(10):
            ee_d, _ = backend.body_pose_in_base("link6", q_d)
            res_d = guard_ss.validate_step(
                action_xyz=np.array([0.05, -0.05, -1.0]),
                ee_setpoint_m=sp_d,
                ee_pos_m=ee_d,
                q_current_rad=q_d,
                q_cmd_prev_rad=q_d,
                dq_prev_rad=dq_d,
                aligned_yaw_deg=-27.7,
                box_yaw_deg=38.0,
                g2_gap_now_m=0.060,
                g2_gap_target_m=0.040,
            )
            assert res_d.accepted, f"speed_scale={ss_val}: {res_d.reason}"
            assert (
                float(np.max(np.abs((res_d.q_next - q_d) - dq_d))) <= float(guard_ss.max_step_accel_rad or 0.0) + 1e-9
            )
            for q_sub in res_d.q_substeps:
                fk_s, _ = backend.body_pose_in_base("link6", q_sub)
                assert float(fk_s[2]) >= 0.17852 - 1e-4
            dq_d = res_d.q_next - q_d
            q_d = res_d.q_next.copy()
            sp_d = res_d.target_pos_m.copy()
        assert float(sp_d[2]) <= 0.180, f"did not reach floor cleanly: {sp_d[2]}"

    # Counterexample C (real-robot regression): horizontal carry along z=440mm ceiling with
    # block_descent=True and +0.09mm measured tracking drift must NOT ratchet above ws_z_max_m.
    from examples.rl.sim2real_pick_place.rl_runner import cable_safe_scheduled_yaw_deg

    yaw_ceil = cable_safe_scheduled_yaw_deg(
        (0.233, 0.180),
        -26.0,
        38.0,
        spawn_y_max_m=guard.spawn_y_max_m,
        box_cy_m=guard.box_cy_m,
        max_abs_j6_deg=45.0,
    )
    q_ceil, _, _ = solve_ik_dls(backend, flange_target_matrix((0.233, 0.180, 0.440), yaw_ceil), q_seed)
    sp_ceil, _ = backend.body_pose_in_base("link6", q_ceil)
    dq_ceil = np.zeros(6, dtype=np.float64)
    for _ in range(5):
        fk_ceil, _ = backend.body_pose_in_base("link6", q_ceil)
        ee_drifted = fk_ceil + np.array([0.0, 0.0, 0.00009], dtype=np.float64)
        res_ceil = guard.validate_step(
            action_xyz=np.array([0.15, 1.0, 1.0]),
            ee_setpoint_m=sp_ceil,
            ee_pos_m=ee_drifted,
            q_current_rad=q_ceil,
            q_cmd_prev_rad=q_ceil,
            dq_prev_rad=dq_ceil,
            aligned_yaw_deg=-26.0,
            box_yaw_deg=38.0,
            block_descent=True,
            g2_gap_now_m=0.028,
            g2_gap_target_m=0.028,
        )
        assert res_ceil.accepted, res_ceil.reason
        assert float(res_ceil.target_pos_m[2]) <= 0.440 + 1e-3
        dq_ceil = res_ceil.q_next - q_ceil
        q_ceil = res_ceil.q_next.copy()
        sp_ceil = res_ceil.target_pos_m.copy()


def test_review_03_perceived_desk_height_reconciles_and_blocks_penetration() -> None:
    from ufactory.cameras import CameraIntrinsics

    from examples.rl.sim2real_pick_place.box_geometry import (
        _urdf_drive_joint_z_from_link6,
        g2_pad_heights_below_link6_m,
    )
    from examples.rl.sim2real_pick_place.perception import CubePerceptionConfig, TabletopCubePerceptor
    from examples.rl.sim2real_pick_place.rl_runner import reconcile_perceived_desk_z_m, sync_desk_height

    # Synthetic 848x480 downward RGB-D where real desk is at -0.1 mm (+6 mm above nominal -6.1 mm).
    intr = CameraIntrinsics(width=848, height=480, fx=400.0, fy=400.0, cx=423.5, cy=239.5)
    t_base_cam = np.eye(4, dtype=np.float64)
    t_base_cam[:3, :3] = np.diag([1.0, -1.0, -1.0])
    t_base_cam[:3, 3] = [0.350, 0.0, 0.400]
    rgb = np.zeros((480, 848, 3), dtype=np.uint8)
    rgb[:, :] = (30, 150, 110)
    depth = np.full((480, 848), 0.4001, dtype=np.float32)  # desk z = 0.400 - 0.4001 = -0.0001 m (-0.1 mm)
    rgb[224:256, 408:440] = (240, 25, 20)
    depth[224:256, 408:440] = 0.3701  # cube top z = +29.9 mm -> height 30.0 mm

    det = TabletopCubePerceptor(CubePerceptionConfig(desk_z_prior_m=-0.0061)).detect_single(
        rgb, depth, intr, t_base_cam, rectify=False
    )
    assert det.valid and det.z_desk_m is not None
    assert det.z_desk_m == pytest.approx(-0.0001, abs=5e-4)

    # Deviation of +6 mm exceeds 3 mm clearance budget -> reconcile must fail closed before motion.
    with pytest.raises(RuntimeError, match="differs from nominal"):
        reconcile_perceived_desk_z_m(det, z_desk_nominal_m=-0.0061, min_clearance_m=0.003)

    # Synchronizing backend & guard to the perceived desk height also rejects descending to 178.177 mm.
    spec = BoxTaskSpec.from_packaging_yaml()
    urdf = compose_calibrated_urdf(DEFAULT_EXPECTED_SN)
    backend = build_collision_backend(
        urdf,
        z_desk_m=-0.0061,
        box_spec=spec,
        include_box=True,
        gripper_drive_rad=gripper_g2_gap_m_to_sim_drive(0.030),
    )
    pad_ctr, tip_below = g2_pad_heights_below_link6_m(
        spec.cube_size_m, drive_z_from_link6_m=_urdf_drive_joint_z_from_link6(urdf)
    )
    guard = SafetyGuard(
        backend,
        ws_x_m=(0.220, 0.540),
        ws_y_m=(-0.250, 0.350),
        z_flange_floor_m=-0.0061 + 0.005 + tip_below,
        ws_z_max_m=0.440,
    )
    sync_desk_height(
        backend,
        guard,
        spec,
        z_desk_m=float(det.z_desk_m),
        cube_tip_clearance_m=0.005,
        pad_center_below_m=pad_ctr,
        tip_below_cube_m=tip_below,
    )
    q_seed = np.array([0.0, -0.35, -0.95, 0.0, 1.30, 0.0], dtype=np.float64)
    q_hi, _, _ = solve_ik_dls(backend, flange_target_matrix((0.350, 0.0, 0.198177), 0.0), q_seed)
    q_cur, _, _ = solve_ik_dls(backend, flange_target_matrix((0.350, 0.0, 0.188177), 0.0), q_hi)
    ee_cur, _ = backend.body_pose_in_base("link6", q_cur)
    res_desc = guard.validate_step(
        action_xyz=np.array([0.0, 0.0, -1.0]),
        ee_setpoint_m=ee_cur,
        ee_pos_m=ee_cur,
        q_current_rad=q_cur,
        q_cmd_prev_rad=q_cur,
        dq_prev_rad=q_cur - q_hi,
        aligned_yaw_deg=0.0,
        box_yaw_deg=0.0,
        g2_gap_now_m=0.030,
        g2_gap_target_m=0.030,
    )
    # Syncing desk height raises floor by +6 mm and moves desk obstacle up by +6 mm:
    # either the step is rejected or clamped above the raised floor with >=3 mm real clearance.
    if res_desc.accepted:
        assert float(res_desc.target_pos_m[2]) >= float(det.z_desk_m) + 0.005 + tip_below - 1e-4
        assert float(res_desc.min_dist_mm) >= 3.0
    q_old_pen, _, _ = solve_ik_dls(backend, flange_target_matrix((0.350, 0.0, 0.178177), 0.0), q_cur)
    assert backend.check(q_old_pen, stage="desk_check").min_distance_m * 1000.0 == pytest.approx(-1.0, abs=0.1)


def test_review_04_checked_g2_open_and_movej_reject_box_wall_hits_without_sdk_motion() -> None:
    from examples.rl.sim2real_pick_place.rl_runner import _movej_checked, _open_g2_checked

    spec = BoxTaskSpec.from_packaging_yaml()
    urdf = compose_calibrated_urdf(DEFAULT_EXPECTED_SN)
    backend = build_collision_backend(
        urdf,
        z_desk_m=-0.0061,
        box_spec=spec,
        include_box=True,
        gripper_drive_rad=gripper_g2_gap_m_to_sim_drive(0.030),
    )
    q_seed = np.array([0.0, -0.35, -0.95, 0.0, 1.30, 0.0], dtype=np.float64)
    q_open_hit, _, _ = solve_ik_dls(backend, flange_target_matrix((0.300, 0.150, 0.303), 0.0), q_seed)
    q_ret_start, _, _ = solve_ik_dls(backend, flange_target_matrix((0.350, 0.265, 0.309), -10.0), q_seed)
    q_scan, _, _ = solve_ik_dls(backend, flange_target_matrix((0.320, 0.0, 0.420), 0.0), q_seed)

    class _RecordingArm:
        def __init__(self, q: np.ndarray, g2_mm: float) -> None:
            self._q = q.tolist()
            self._g2_mm = g2_mm
            self.motion_calls: list[str] = []

        def get_joint_states(self, is_radian: bool = True, num: int = 3):
            return 0, [self._q + [0.0], [0.0] * 7, [0.0] * 7]

        def get_gripper_g2_position(self, *, check_baud: bool = True):
            return 0, self._g2_mm

        def set_gripper_g2_position(self, *args, **kwargs) -> int:
            self.motion_calls.append("g2")
            return 0

        def set_servo_angle(self, *args, **kwargs) -> int:
            self.motion_calls.append("movej")
            return 0

    # Counterexample A: opening from 55 -> 84 mm at (300, 150, 303) penetrates box wall -> reject with 0 SDK calls.
    arm_a = _RecordingArm(q_open_hit, 55.0)
    with pytest.raises(RuntimeError, match="failed collision check"):
        _open_g2_checked(arm_a, backend, target_pos_mm=84.0, min_clearance_m=0.003, label="open_hit")
    assert arm_a.motion_calls == []

    # Counterexample B: MoveJ return at 84 mm hits box wall at step 1/25 (even though 30 mm clears) -> 0 SDK calls.
    arm_b = _RecordingArm(q_ret_start, 84.0)
    with pytest.raises(RuntimeError, match="failed collision check"):
        _movej_checked(arm_b, backend, q_scan, min_clearance_m=0.003, label="return_hit", g2_gap_m=0.084)
    assert arm_b.motion_calls == []


def test_review_12_black_and_zero_depth_frames_are_indeterminate_not_empty() -> None:
    from ufactory.cameras import CameraIntrinsics

    from examples.rl.sim2real_pick_place.perception import CubePerceptionConfig, TabletopCubePerceptor

    intr = CameraIntrinsics(width=848, height=480, fx=400.0, fy=400.0, cx=423.5, cy=239.5)
    t_base_cam = np.eye(4, dtype=np.float64)
    t_base_cam[:3, :3] = np.diag([1.0, -1.0, -1.0])
    t_base_cam[:3, 3] = [0.350, 0.0, 0.400]
    perceptor = TabletopCubePerceptor(CubePerceptionConfig(desk_z_prior_m=-0.0061))

    # All-black RGB + all-zero depth
    det_black = perceptor.detect_single(
        np.zeros((480, 848, 3), dtype=np.uint8),
        np.zeros((480, 848), dtype=np.float32),
        intr,
        t_base_cam,
        rectify=False,
    )
    assert not det_black.valid
    cleared, reason = is_spawn_zone_cleared((0.35, 0.0), det_black)
    assert cleared is False and reason.startswith("indeterminate:")

    # Lit green RGB + all-zero depth
    rgb_green = np.zeros((480, 848, 3), dtype=np.uint8)
    rgb_green[:, :] = (30, 150, 110)
    det_zero_d = perceptor.detect_single(
        rgb_green,
        np.zeros((480, 848), dtype=np.float32),
        intr,
        t_base_cam,
        rectify=False,
    )
    assert not det_zero_d.valid
    cleared_d, reason_d = is_spawn_zone_cleared((0.35, 0.0), det_zero_d)
    assert cleared_d is False and reason_d.startswith("indeterminate:")


def test_review_13_servo_substeps_reschedule_without_burst_after_g2_overrun() -> None:
    from examples.rl.sim2real_pick_place.rl_runner import _send_servo_substeps

    now_s = [0.0]
    send_times_ms: list[float] = []

    def _clock() -> float:
        return now_s[0]

    def _sleep_until(deadline: float) -> None:
        if deadline > now_s[0]:
            now_s[0] = deadline

    class _Arm:
        def set_servo_angle_j(self, angles, is_radian: bool = True) -> int:
            _ = (angles, is_radian)
            send_times_ms.append(round(now_s[0] * 1000.0, 3))
            return 0

    def _slow_g2(_arm, _pos_mm: int, *, speed_mm_s: int) -> int:
        _ = speed_mm_s
        now_s[0] += 0.025  # 25 ms RS485 call after sub 1
        return 0

    substeps = tuple(np.zeros(6, dtype=np.float64) for _ in range(4))
    next_t, err = _send_servo_substeps(
        _Arm(),
        substeps,
        sub_dt=0.010,
        next_tick_t=0.0,
        g2_sent_mm=40,
        g2_servo_speed_mm_s=100,
        clock_fn=_clock,
        sleep_until_fn=_sleep_until,
        g2_sender_fn=_slow_g2,
    )
    assert err is None and next_t is not None
    assert send_times_ms == [0.0, 25.0, 35.0, 45.0]
    for a, b in zip(send_times_ms, send_times_ms[1:], strict=False):
        assert b - a >= 10.0 - 1e-6


def test_review_14_dry_run_matches_live_first_step_target_and_checks_start_to_scan(tmp_path: Path) -> None:
    from examples.rl.sim2real_pick_place.box_geometry import (
        SCAN_FLANGE_POS_M,
        _urdf_drive_joint_z_from_link6,
        g2_pad_heights_below_link6_m,
    )
    from examples.rl.sim2real_pick_place.perception import CubeDetection
    from examples.rl.sim2real_pick_place.rl_runner import _compute_yaw_pair_deg, _run_dry_run_check

    ckpt_path = _make_verified_dummy_checkpoint(tmp_path / "ckpt")
    actor, cfg = load_actor_only(ckpt_path, device="cpu")
    spec = BoxTaskSpec.from_packaging_yaml()
    urdf = compose_calibrated_urdf(DEFAULT_EXPECTED_SN)
    backend = build_collision_backend(
        urdf,
        z_desk_m=-0.0061,
        box_spec=spec,
        include_box=True,
        gripper_drive_rad=gripper_g2_gap_m_to_sim_drive(0.030),
    )
    pad_ctr, tip_below = g2_pad_heights_below_link6_m(
        spec.cube_size_m, drive_z_from_link6_m=_urdf_drive_joint_z_from_link6(urdf)
    )
    z_floor = -0.0061 + 0.005 + tip_below
    rim_z = spec.rim_z_m(-0.0061)
    z_rel_flange = max(rim_z + spec.release_bottom_clearance_m + tip_below + 0.005, 0.385)
    z_rel_tip = z_rel_flange - pad_ctr
    guard = SafetyGuard(
        backend,
        ws_x_m=(0.220, 0.540),
        ws_y_m=(-0.250, 0.350),
        z_flange_floor_m=z_floor,
        ws_z_max_m=0.440,
        speed_scale=1.0,
    )
    q_seed = np.array([0.0, -0.35, -0.95, 0.0, 1.30, 0.0], dtype=np.float64)
    # Start from a non-scan pose so start->scan is genuinely exercised.
    q_non_scan, _, _ = solve_ik_dls(backend, flange_target_matrix((0.350, -0.080, 0.360), 0.0), q_seed)
    det = CubeDetection(
        valid=True,
        reason="ok",
        cube_center_base_m=(0.350, 0.0, 0.0089),
        cube_top_z_m=0.0239,
        cube_height_m=0.030,
        cube_yaw_deg=0.0,
        z_desk_m=-0.0061,
        desk_tilt_deg=0.0,
        desk_point_count=1000,
    )
    policy_start_pos = (0.320, 0.0, 0.380)
    dry = _run_dry_run_check(
        actor=actor,
        cfg=cfg,
        guard=guard,
        backend=backend,
        box_spec=spec,
        policy_start_pos=policy_start_pos,
        air_offset_m=0.0,
        pad_center_below_link6_m=pad_ctr,
        z_release_tip_m=z_rel_tip,
        q_arm=q_non_scan,
        g2_gap_mm=40.0,
        g2_status=0,
        det=det,
        device="cpu",
        speed_scale=1.0,
    )
    assert "start_to_scan_min_dist_mm" in dry and "scan_open_g2_min_dist_mm" in dry
    assert dry["guard_accepted"] is True

    # Reproduce exact live step 1 from q_scan -> q_pstart at 84 mm open gap and compare targets.
    q_scan, _, _ = solve_ik_dls(backend, flange_target_matrix(SCAN_FLANGE_POS_M, 0.0), q_non_scan)
    aligned_yaw, box_yaw = _compute_yaw_pair_deg((0.350, 0.0), 0.0, spec.box_center_xy_m)
    start_yaw = cable_safe_scheduled_yaw_deg(
        (policy_start_pos[0], policy_start_pos[1]),
        aligned_yaw,
        box_yaw,
        spawn_y_max_m=guard.spawn_y_max_m,
        box_cy_m=guard.box_cy_m,
        max_abs_j6_deg=45.0,
    )
    q_pstart, _, _ = solve_ik_dls(
        backend, flange_target_matrix(policy_start_pos, start_yaw), q_scan, max_abs_j6_deg=52.0
    )
    ee_pstart, _ = backend.body_pose_in_base("link6", q_pstart)
    act = np.asarray(dry["first_action"], dtype=np.float64)
    th = G2CommandThrottler(initial_gap_m=0.084, action_scale_gap_m=0.008)
    live_gr = guard.validate_step(
        action_xyz=act[:3],
        ee_setpoint_m=ee_pstart,
        ee_pos_m=ee_pstart,
        q_current_rad=q_pstart,
        q_cmd_prev_rad=q_pstart.copy(),
        dq_prev_rad=np.zeros(6, dtype=np.float64),
        aligned_yaw_deg=aligned_yaw,
        box_yaw_deg=box_yaw,
        block_descent=False,
        g2_gap_now_m=0.084,
        g2_gap_target_m=th.peek_target_gap_m(float(act[3])),
    )
    assert live_gr.accepted
    np.testing.assert_allclose(dry["guard_target_pos_mm"], live_gr.target_pos_m * 1000.0, atol=1e-2)


def test_review_15_audit_policy_uses_shared_18mm_peak_gap_matching_guard() -> None:
    from examples.rl.sim2real_pick_place.box_geometry import sample_g2_clearance_gaps_m
    from examples.rl.sim2real_pick_place.rl.audit_policy import _audit_mujoco_trajectories

    assert 0.018 in sample_g2_clearance_gaps_m(0.025, 0.015)

    spec = BoxTaskSpec.from_packaging_yaml()
    urdf = compose_calibrated_urdf(DEFAULT_EXPECTED_SN)
    backend = build_collision_backend(
        urdf,
        z_desk_m=-0.0061,
        box_spec=spec,
        include_box=True,
        gripper_drive_rad=gripper_g2_gap_m_to_sim_drive(0.030),
    )
    q_seed = np.array([0.0, -0.35, -0.95, 0.0, 1.30, 0.0], dtype=np.float64)
    q_touch, _, _ = solve_ik_dls(backend, flange_target_matrix((0.350, 0.0, 0.173496), 0.0), q_seed)
    ee_touch, _ = backend.body_pose_in_base("link6", q_touch)

    audit = _audit_mujoco_trajectories(
        [
            {
                "q_arm": q_touch[None, :].astype(np.float32),
                "ee_pos": ee_touch[None, :].astype(np.float32),
                "g2_gap_m": np.array([[0.025]], dtype=np.float32),
                "g2_cmd_m": np.array([[0.015]], dtype=np.float32),
            }
        ],
        z_desk_m=-0.0061,
        z_flange_floor_m=0.1782,
    )
    assert audit["collision_episodes"] == 1
    assert audit["near_desk_min_dist_mm"] is not None and audit["near_desk_min_dist_mm"] < 0.0


def test_robotiq_2f_85_hardware_io_retries_activation_and_blocking_move(monkeypatch) -> None:
    import examples.rl.sim2real_pick_place.gripper_spec as gp

    monkeypatch.setattr(gp.time, "sleep", lambda _s: None)
    io = gp.Robotiq2F85HardwareIO()

    # 1. Idle transient gFLT=0x09 clears on second read; gSTA=0 stays allowed in readonly mode.
    reads = [
        {"gOBJ": 0, "gSTA": 0, "gGTO": 0, "gACT": 1, "gFLT": 9, "gPR": 0, "gPO": 3, "gCU": 0},
        {"gOBJ": 0, "gSTA": 0, "gGTO": 0, "gACT": 1, "gFLT": 0, "gPR": 0, "gPO": 3, "gCU": 0},
    ]

    class _StubArm:
        def __init__(self, seq: list[dict[str, int]]) -> None:
            self._seq = list(seq)
            self._idx = 0
            self.robotiq_status: dict[str, int] = {}
            self.activated_calls = 0
            self.sent_cmds: list[tuple[int, int, int]] = []

        def robotiq_get_status(self, number_of_registers: int = 3, check_baud: bool = True):
            assert number_of_registers == 3 and check_baud is False
            self.robotiq_status = dict(self._seq[min(self._idx, len(self._seq) - 1)])
            self._idx += 1
            return 0, []

        def robotiq_set_activate(self, wait: bool = True, check_baud: bool = True):
            assert wait is True and check_baud is False
            self.activated_calls += 1
            self._seq = [{"gOBJ": 3, "gSTA": 3, "gGTO": 0, "gACT": 1, "gFLT": 0, "gPR": 0, "gPO": 3, "gCU": 0}]
            self._idx = 0
            return 0, []

        def robotiq_set_position(
            self,
            pos: int,
            speed: int = 255,
            force: int = 255,
            wait: bool = True,
            wait_motion: bool = True,
            auto_enable: bool = True,
        ):
            assert wait is False and wait_motion is False and auto_enable is False
            self.sent_cmds.append((int(pos), int(speed), int(force)))
            return 0, []

    arm_idle = _StubArm(reads)
    st = io.read_status_readonly(arm_idle)
    assert st.activated is False
    assert st.fault == 0
    assert st.raw_register == 3
    assert st.gap_mm == pytest.approx(84.0, abs=0.05)

    # 2. Persistent non-0x09 fault raises immediately.
    arm_fault = _StubArm([{"gOBJ": 0, "gSTA": 3, "gFLT": 0x0E, "gPR": 0, "gPO": 3}])
    with pytest.raises(RuntimeError, match="gFLT=14"):
        io.read_status_readonly(arm_fault)

    # 3. Activation requires clearance check callback; failing check aborts before calling robotiq_set_activate.
    arm_unact = _StubArm([{"gOBJ": 0, "gSTA": 0, "gFLT": 0, "gPR": 0, "gPO": 3}])
    with pytest.raises(RuntimeError, match="clearance check blocked"):
        io.prepare_for_motion(
            arm_unact, check_full_stroke_cb=lambda: (_ for _ in ()).throw(RuntimeError("clearance check blocked"))
        )
    assert arm_unact.activated_calls == 0

    check_ran: list[bool] = []
    io.prepare_for_motion(arm_unact, check_full_stroke_cb=lambda: check_ran.append(True))
    assert check_ran == [True]
    assert arm_unact.activated_calls == 1

    # 4. Blocking move ignores stale gPR/gOBJ until gPR echoes target_reg and gPO stabilizes,
    #    and clears transient gFLT=0x09 after >1 s idle.
    t_now = {"v": 0.0}

    def _tick_clock() -> float:
        t_now["v"] += 0.1
        return t_now["v"]

    monkeypatch.setattr(gp.time, "perf_counter", _tick_clock)
    target_reg = io.gap_mm_to_register(22.0)  # 189
    arm_move = _StubArm(
        [
            {"gOBJ": 3, "gSTA": 3, "gFLT": 0x09, "gPR": 0, "gPO": 3},  # transient >1 s idle warning
            {"gOBJ": 3, "gSTA": 3, "gFLT": 0, "gPR": 0, "gPO": 3},  # stale echo from previous open!
            {"gOBJ": 0, "gSTA": 3, "gFLT": 0, "gPR": target_reg, "gPO": 120},
            {"gOBJ": 2, "gSTA": 3, "gFLT": 0, "gPR": target_reg, "gPO": 165},
            {"gOBJ": 2, "gSTA": 3, "gFLT": 0, "gPR": target_reg, "gPO": 165},
            {"gOBJ": 2, "gSTA": 3, "gFLT": 0, "gPR": target_reg, "gPO": 165},
        ]
    )
    res = io.move_gap_blocking(arm_move, pos_mm=22.0, speed_percent=50.0, force_percent=15.0)
    assert res["object_caught"] is True
    assert res["final_gpo"] == 165
    assert res["final_mm"] == pytest.approx(30.0, abs=0.1)

    # 5. read_poll_step clears transient gFLT=0x09 on re-read, but halts on persistent gFLT=0x09 or major fault.
    arm_poll_transient = _StubArm(
        [
            {"gOBJ": 3, "gSTA": 3, "gFLT": 0x09, "gPR": 3, "gPO": 3},
            {"gOBJ": 3, "gSTA": 3, "gFLT": 0, "gPR": 3, "gPO": 3},
        ]
    )
    code_ok, st_ok = io.read_poll_step(arm_poll_transient)
    assert code_ok == 0 and st_ok is not None and st_ok.fault == 0 and st_ok.raw_register == 3

    arm_poll_stuck = _StubArm([{"gOBJ": 3, "gSTA": 3, "gFLT": 0x09, "gPR": 3, "gPO": 3}])
    code_stuck, st_stuck = io.read_poll_step(arm_poll_stuck)
    assert code_stuck == -109 and st_stuck is None


def test_rl_runner_robotiq_2f_85_guard_and_fault_halt(tmp_path: Path, monkeypatch) -> None:
    import json
    import types

    import examples.rl.sim2real_pick_place.gripper_spec as gp
    import examples.rl.sim2real_pick_place.rl_runner as runner_mod
    from examples.rl.sim2real_pick_place.perception import CubeDetection

    ckpt_path = _make_verified_dummy_checkpoint(tmp_path / "ckpt")
    out_dir = tmp_path / "out_rq"
    q_home = [0.0, -0.35, -0.95, 0.0, 1.30, 0.0]
    calls: list[tuple[str, object]] = []
    fault_triggered = False

    class _FakeRobotiqArm:
        def __init__(self, *_a, **_kw) -> None:
            self.axis = 6
            self.device_type = 6
            self.version = "2.8.2"
            self.state = 2
            self.mode = 0
            self.error_code = 0
            self.warn_code = 0
            self.tcp_offset = [0.0, 0.0, 174.0, 0.0, 0.0, 0.0]
            self.tcp_load = [1.162, [5.6, -0.1, 53.1]]
            self.collision_sensitivity = 3
            self.currents = [0.1] * 6
            self._q = list(q_home)
            self._in_servo = False
            self.robotiq_status = {"gOBJ": 3, "gSTA": 0, "gGTO": 0, "gACT": 1, "gFLT": 0, "gPR": 0, "gPO": 3, "gCU": 0}
            self.post_fault_actions: list[str] = []

        def set_baud_checkset_enable(self, _v: bool) -> int:
            return 0

        def get_robot_sn(self):
            return 0, "TEST_SN_RQ1"

        def get_joint_states(self, is_radian: bool = True, num: int = 3):
            return 0, [self._q + [0.0], [0.0] * 7, [0.0] * 7]

        def robotiq_get_status(self, number_of_registers: int = 3, check_baud: bool = True):
            nonlocal fault_triggered
            assert number_of_registers == 3 and check_baud is False
            if self._in_servo:
                fault_triggered = True
                return 23, []
            return 0, []

        def robotiq_set_activate(self, wait: bool = True, check_baud: bool = True):
            calls.append(("robotiq_set_activate", (wait, check_baud)))
            self.robotiq_status["gSTA"] = 3
            return 0, []

        def robotiq_set_position(self, pos: int, **_kw):
            if fault_triggered:
                self.post_fault_actions.append(f"robotiq_set_position({pos})")
            self.robotiq_status["gPR"] = int(pos)
            self.robotiq_status["gPO"] = int(pos)
            self.robotiq_status["gOBJ"] = 3
            return 0, []

        def set_mode(self, mode: int) -> int:
            self.mode = mode
            if mode == 1:
                self._in_servo = True
            return 0

        def set_state(self, state: int) -> int:
            calls.append(("set_state", state))
            self.state = 2 if state == 0 else state
            return 0

        def get_state(self):
            return 0, self.state

        def set_servo_angle(self, angle, **_kw) -> int:
            if fault_triggered:
                self.post_fault_actions.append("set_servo_angle")
            self._q = [float(v) for v in angle[:6]]
            return 0

        def set_servo_angle_j(self, angles, **_kw) -> int:
            self._q = [float(v) for v in angles[:6]]
            return 0

        def disconnect(self) -> None:
            calls.append(("disconnect", None))

    arm_holder: list[_FakeRobotiqArm] = []

    def _factory(*a, **kw):
        inst = _FakeRobotiqArm(*a, **kw)
        arm_holder.append(inst)
        return inst

    fake_xarm_pkg = types.ModuleType("xarm")
    fake_wrapper = types.ModuleType("xarm.wrapper")
    fake_wrapper.XArmAPI = _factory  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "xarm", fake_xarm_pkg)
    monkeypatch.setitem(sys.modules, "xarm.wrapper", fake_wrapper)

    class _FakeCam:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(runner_mod, "RealSenseCamera", _FakeCam)
    monkeypatch.setattr(
        runner_mod, "prepare_arm_for_motion", lambda arm, mode=0: (arm.set_mode(mode), arm.set_state(0))
    )
    monkeypatch.setattr(runner_mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(gp.time, "sleep", lambda _s: None)
    monkeypatch.setattr(gp.Robotiq2F85HardwareIO, "MIN_MOVE_S", 0.0)
    monkeypatch.setattr(
        runner_mod.TabletopCubePerceptor,
        "capture_and_detect",
        lambda self, cam, t, warmup=4, samples=3: (
            CubeDetection(
                valid=True,
                reason="ok",
                cube_center_base_m=(0.35, -0.05, 0.00875),
                cube_top_z_m=0.02375,
                cube_height_m=0.030,
                cube_yaw_deg=0.0,
                z_desk_m=-0.00625,
                desk_tilt_deg=0.0,
                desk_point_count=1000,
            ),
            np.zeros((2, 2, 3), dtype=np.uint8),
            np.zeros((2, 2), dtype=np.float32),
            None,
        ),
    )

    with pytest.raises(RuntimeError, match="hardware fault"):
        runner_mod.main(
            [
                "--checkpoint",
                str(ckpt_path),
                "--gripper",
                "robotiq_2f_85",
                "--mode",
                "air-test",
                "--confirm-motion",
                "--ip",
                "192.0.2.10",
                "--expected-sn",
                "TEST_SN_RQ1",
                "--out-dir",
                str(out_dir),
                "--max-steps",
                "3",
            ]
        )

    assert ("robotiq_set_activate", (True, False)) in calls
    assert ("set_state", 4) in calls
    assert arm_holder[0].post_fault_actions == []
    summaries = list(out_dir.glob("*/summary.json"))
    assert len(summaries) == 1
    summary = json.loads(summaries[0].read_text(encoding="utf-8"))
    assert summary["model"]["gripper"] == "robotiq_2f_85"
    assert summary["trials"][0]["status"] == "hardware_fault"


def test_rl_runner_gemini_305_dry_run_with_mocked_orbbec(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    import sys
    import types

    from ufactory.robots.assembly import AssemblyError

    import examples.rl.sim2real_pick_place.rl_runner as runner_mod
    from examples.rl.sim2real_pick_place.perception import CubeDetection

    try:
        compose_calibrated_urdf(DEFAULT_EXPECTED_SN, gripper="robotiq_2f_85", camera="gemini_305")
    except AssemblyError as exc:
        if "excluded from PyPI wheel" in str(exc):
            pytest.skip(str(exc))
        raise

    ckpt_path = tmp_path / "dummy.pt"
    ckpt_path.write_bytes(b"dummy")
    dummy_cfg = {
        "environment": {
            "z_desk_m": -0.00625,
            "ctrl_dt": 0.04,
            "cube_tip_clearance_m": 0.005,
            "action_scale_xyz_m": 0.012,
            "action_scale_gap_m": 0.008,
            "setpoint_leash_m": 0.030,
            "scan_flange_pos_m": [0.320, 0.000, 0.380],
            "workspace_x_m": [0.220, 0.540],
            "workspace_y_m": [-0.250, 0.350],
            "workspace_z_max_m": 0.440,
            "spawn_x_range_m": [0.275, 0.505],
            "spawn_y_range_m": [-0.210, 0.095],
        }
    }
    monkeypatch.setattr(runner_mod, "load_actor_only", lambda *_a, **_kw: (object(), dummy_cfg))
    monkeypatch.setattr(runner_mod, "infer_action_deterministic", lambda *_a, **_kw: np.zeros(4, dtype=np.float64))

    q_scan = [-0.007, -0.553, -0.449, 0.003, 1.002, -0.003]

    class _FakeArm:
        def __init__(self, *_a, **_kw) -> None:
            self.axis = 6
            self.device_type = 6
            self.version = "2.8.2"
            self.state = 2
            self.mode = 0
            self.error_code = 0
            self.warn_code = 0
            self.tcp_offset = [0.0, 0.0, 174.0, 0.0, 0.0, 0.0]
            self.tcp_load = [1.155, [5.6, -0.1, 53.1]]
            self.collision_sensitivity = 3
            self.robotiq_status = {"gOBJ": 3, "gSTA": 3, "gGTO": 0, "gACT": 1, "gFLT": 0, "gPR": 0, "gPO": 3, "gCU": 0}

        def set_baud_checkset_enable(self, _v: bool) -> int:
            return 0

        def get_robot_sn(self):
            return 0, "TEST_SN_OB1"

        def get_joint_states(self, is_radian: bool = True, num: int = 3):
            return 0, [q_scan + [0.0], [0.0] * 7, [0.0] * 7]

        def robotiq_get_status(self, number_of_registers: int = 3, check_baud: bool = True):
            return 0, []

        def get_state(self):
            return 0, self.state

        def disconnect(self) -> None:
            return None

    fake_xarm_pkg = types.ModuleType("xarm")
    fake_wrapper = types.ModuleType("xarm.wrapper")
    fake_wrapper.XArmAPI = _FakeArm  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "xarm", fake_xarm_pkg)
    monkeypatch.setitem(sys.modules, "xarm.wrapper", fake_wrapper)

    captured_cam_kw: dict[str, object] = {}

    class _FakeOrbbecCam:
        def __init__(self, *a, **kw):
            captured_cam_kw.update(kw)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get_calibration(self):
            return types.SimpleNamespace(camera_model="gemini_305", camera_sn="TEST_CAM_305")

    monkeypatch.setattr(runner_mod, "OrbbecCamera", _FakeOrbbecCam)
    monkeypatch.setattr(runner_mod.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        runner_mod.TabletopCubePerceptor,
        "capture_and_detect",
        lambda self, cam, t, warmup=6, samples=3: (
            CubeDetection(
                valid=True,
                reason="ok",
                cube_center_base_m=(0.35, -0.05, 0.00569),
                cube_top_z_m=0.02069,
                cube_height_m=0.030,
                cube_yaw_deg=0.0,
                z_desk_m=-0.00931,
                desk_tilt_deg=0.2,
                desk_point_count=1000,
            ),
            np.zeros((2, 2, 3), dtype=np.uint8),
            np.zeros((2, 2), dtype=np.float32),
            None,
        ),
    )

    out_dir = tmp_path / "ob_dry_run"
    runner_mod.main(
        [
            "--checkpoint",
            str(ckpt_path),
            "--camera",
            "gemini_305",
            "--gripper",
            "robotiq_2f_85",
            "--mode",
            "dry-run",
            "--ip",
            "192.0.2.10",
            "--expected-sn",
            "TEST_SN_OB1",
            "--camera-sn",
            "TEST_CAM_305",
            "--out-dir",
            str(out_dir),
        ]
    )

    assert captured_cam_kw["color_res"] == (848, 480)
    assert captured_cam_kw["depth_res"] == (848, 480)
    assert captured_cam_kw["ae_reference"] == 1
    summaries = list(out_dir.glob("*/summary.json"))
    assert len(summaries) == 1
    summary = json.loads(summaries[0].read_text(encoding="utf-8"))
    assert summary["model"]["camera"] == "gemini_305"
    assert summary["model"]["camera_res"] == [848, 480]
    assert summary["model"]["z_desk_nominal_mm"] == pytest.approx(-8.0)
    assert summary["dry_run"]["cube_valid"] is True
    assert summary["dry_run"]["guard_accepted"] is True

    # Explicit --desk-z-mm override: matching value succeeds, out-of-range fails closed.
    out_dir_ok = tmp_path / "ob_dry_run_override_ok"
    runner_mod.main(
        [
            "--checkpoint",
            str(ckpt_path),
            "--camera",
            "gemini_305",
            "--gripper",
            "robotiq_2f_85",
            "--desk-z-mm",
            "-9.0",
            "--mode",
            "dry-run",
            "--ip",
            "192.0.2.10",
            "--expected-sn",
            "TEST_SN_OB1",
            "--camera-sn",
            "TEST_CAM_305",
            "--out-dir",
            str(out_dir_ok),
        ]
    )
    ok_summary = json.loads(next(out_dir_ok.glob("*/summary.json")).read_text(encoding="utf-8"))
    assert ok_summary["model"]["z_desk_nominal_mm"] == pytest.approx(-9.0)
    assert ok_summary["dry_run"]["guard_accepted"] is True

    with pytest.raises(RuntimeError, match="differs from nominal"):
        runner_mod.main(
            [
                "--checkpoint",
                str(ckpt_path),
                "--camera",
                "gemini_305",
                "--gripper",
                "robotiq_2f_85",
                "--desk-z-mm",
                "-6.1",
                "--mode",
                "dry-run",
                "--ip",
                "192.0.2.10",
                "--expected-sn",
                "TEST_SN_OB1",
                "--camera-sn",
                "TEST_CAM_305",
                "--out-dir",
                str(tmp_path / "ob_dry_run_override_fail"),
            ]
        )
