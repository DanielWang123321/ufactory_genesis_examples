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
    targets = [
        ROOT / "rl_runner.py",
        ROOT / "deterministic_pick_place.py",
        ROOT / "box_geometry.py",
        ROOT / "rl/checkpoint.py",
        ROOT / "rl/evaluate.py",
        ROOT / "rl/audit_policy.py",
    ]
    violations: list[str] = []
    forbidden_attrs = {"clean_" + "error", "clean_" + "warn"}
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "scipy" or alias.name.startswith("scipy."):
                        violations.append(f"{path.name}:{node.lineno}: forbidden scipy import {alias.name}")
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
                if mod == "scipy" or mod.startswith("scipy."):
                    violations.append(f"{path.name}:{node.lineno}: forbidden scipy from-import {mod}")
                if mod == "dev" or mod.startswith("dev.") or mod.startswith("genesis") and path.name == "rl_runner.py":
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
    if not CKPT_1200.is_file() or not CKPT_1200.with_suffix(".checkpoint_manifest.json").is_file():
        pytest.skip("verified model_1200.pt with manifest not present")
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
            "grasp_evidenced": True,
            "release_evidenced": True,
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
            "grasp_evidenced": False,
            "release_evidenced": False,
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
    assert summary["gate_20_95"] is True
    assert summary["in_box_verification"] == "proxy_only_manual_check_required"
    assert _summarize_rl_trials(passed[:19])["gate_20_95"] is False

    # air-test records must NEVER satisfy the live 20/95 gate.
    air_records = [{**r, "mode": "air-test"} for r in passed] + [{**passed[0], "mode": "air-test"}]
    air_summary = _summarize_rl_trials(air_records)
    assert air_summary["live_trials"] == 0
    assert air_summary["passed_trials"] == 0
    assert air_summary["gate_20_95"] is False

    # Empty-claw trials without grasp/release evidence or with indeterminate clearance must fail.
    empty_claw = [
        {
            "mode": "live",
            "status": "completed",
            "ever_over_box": True,
            "grasp_evidenced": False,
            "release_evidenced": False,
            "spawn_zone_cleared": True,
            "motion_cycle_s": 1.0,
            "steps": 10,
        }
        for _ in range(20)
    ]
    empty_summary = _summarize_rl_trials(empty_claw)
    assert empty_summary["passed_trials"] == 0
    assert empty_summary["gate_20_95"] is False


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

    # Fix 4: spawn zone clearance distinguishes confirmed empty, indeterminate failures, and residual cube.
    pre_xy = (0.34, -0.05)
    assert is_spawn_zone_cleared(
        pre_xy,
        SimpleNamespace(valid=False, reason="no red cube candidate found", cube_center_base_m=None),
        ever_over_box=True,
    ) == (True, "empty")
    assert is_spawn_zone_cleared(
        pre_xy,
        SimpleNamespace(valid=False, reason="no red cube in spawn ROI", cube_center_base_m=None),
        ever_over_box=True,
    ) == (True, "empty")
    assert is_spawn_zone_cleared(
        pre_xy,
        SimpleNamespace(valid=False, reason="insufficient valid cube depths: 3", cube_center_base_m=None),
        ever_over_box=True,
    ) == (False, "indeterminate:insufficient valid cube depths: 3")
    assert is_spawn_zone_cleared(
        pre_xy, SimpleNamespace(valid=True, reason="ok", cube_center_base_m=(0.35, -0.04, 0.01)), ever_over_box=True
    ) == (False, "cube_still_at_origin")
    assert is_spawn_zone_cleared(
        pre_xy, SimpleNamespace(valid=True, reason="ok", cube_center_base_m=(0.30, -0.16, 0.01)), ever_over_box=True
    ) == (False, "cube_still_in_spawn_zone")
    assert is_spawn_zone_cleared(
        pre_xy, SimpleNamespace(valid=True, reason="ok", cube_center_base_m=(0.30, -0.16, 0.01)), ever_over_box=False
    ) == (False, "cube_still_in_spawn_zone")


def _make_verified_dummy_checkpoint(tmp_path: Path) -> Path:
    from rsl_rl.models import MLPModel

    from examples.rl.sim2real_pick_place.rl.checkpoint import write_sim2real_checkpoint_manifest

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
    write_sim2real_checkpoint_manifest(ckpt_path, resolved_config_path=cfg_path)
    return ckpt_path


def test_load_actor_only_requires_manifest_and_weights_only(tmp_path: Path, monkeypatch) -> None:
    ckpt_path = _make_verified_dummy_checkpoint(tmp_path)
    manifest_path = ckpt_path.with_suffix(".checkpoint_manifest.json")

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

    # Tampered checkpoint must fail BEFORE torch.load is invoked.
    seen_kwargs.clear()
    with ckpt_path.open("ab") as fh:
        fh.write(b"tamper")
    with pytest.raises(ValueError, match="checkpoint_sha256"):
        load_actor_only(ckpt_path, device="cpu")
    assert seen_kwargs == []

    # Missing manifest must be rejected by real-robot loader.
    manifest_path.unlink()
    with pytest.raises(FileNotFoundError, match="missing checkpoint manifest"):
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

        def get_gripper_status(self, *, check_baud: bool = True):
            calls.append(("inner.get_gripper_status", check_baud))
            assert check_baud is False
            return 0, 0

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

        def set_gripper_g2_position(self, pos, speed=100, force=50, wait=False, wait_motion=False, check_baud=True):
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

        def get_gripper_status(self, *, check_baud: bool = True):
            return 0, 0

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

        def set_gripper_g2_position(self, pos, **_kw) -> int:
            calls.append(("g2", (pos, self._in_servo_loop)))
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
        assert summary["metrics"]["gate_20_95"] is False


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


def test_sim2real_checkpoint_recipe_override_binds_manifest_sha256(tmp_path: Path) -> None:
    from examples.rl.sim2real_pick_place.rl.checkpoint import validate_and_load_sim2real_checkpoint

    ckpt_path = _make_verified_dummy_checkpoint(tmp_path)
    alt_cfg = tmp_path / "alt_recipe.yaml"
    alt_cfg.write_text(
        (tmp_path / "resolved_config.yaml").read_text(encoding="utf-8") + "\n# modified\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="config_file|config_sha256"):
        validate_and_load_sim2real_checkpoint(ckpt_path, recipe_override=alt_cfg, require_manifest=True)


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
        box_xy_margin_m=0.025,
        gripper_drive_rad=gripper_g2_gap_m_to_sim_drive(spec.cube_size_m),
    )
    q_over_box, _, _ = solve_ik_dls(backend, flange_target_matrix((0.30, 0.30, 0.42), 0.0), np.array(q_home))
    q_outside, _, _ = solve_ik_dls(backend, flange_target_matrix((0.35, -0.05, 0.22), 0.0), np.array(q_home))

    step_seq = {"i": 0}

    class _FakeInner:
        _baud_checkset = True
        gripper_is_support_status = True

        def get_gripper_status(self, *, check_baud: bool = True):
            # Never report G2_STATUS_CAUGHT (0x02): always stopped (0x00).
            return 0, 0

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
    assert trial["grasp_evidenced"] is False
    assert trial["release_evidenced"] is False
    assert trial["status"] == "timeout"
