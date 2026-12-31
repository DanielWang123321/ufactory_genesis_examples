"""Minimal CPU unit tests for Stage A perception, box geometry, yaw symmetry, and planning."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from ufactory.cameras import CameraIntrinsics

from examples.rl.sim2real_pick_place.box_geometry import (
    DEFAULT_DESK_Z_M,
    DEFAULT_EXPECTED_SN,
    BoxTaskSpec,
    adaptive_arch_blend_radius_m,
    build_collision_backend,
    choose_symmetric_yaw_deg,
    compose_calibrated_urdf,
    compute_pick_place_heights_m,
    flange_to_controller_tcp_mm_rad,
    g2_pad_heights_below_link6_m,
)
from examples.rl.sim2real_pick_place.deterministic_pick_place import (
    _countdown_wait,
    _summarize_trials,
    _wait_for_live_cube,
    build_arg_parser,
    plan_pick_place_trial,
)
from examples.rl.sim2real_pick_place.perception import (
    CubeDetection,
    CubePerceptionConfig,
    TabletopCubePerceptor,
    replay_directory,
)

REPLAY_DIR = Path("dev/cameras/fov_alignment/results/live_xarm6_d435")


def test_box_spec_matches_packaging() -> None:
    spec = BoxTaskSpec.from_packaging_yaml()
    assert spec.cube_size_m == pytest.approx(0.030)
    assert spec.cube_mass_kg == pytest.approx(0.017)
    assert spec.box_outer_size_m == pytest.approx((0.300, 0.200, 0.150))
    assert spec.box_center_xy_m == pytest.approx((0.300, 0.300))
    assert spec.release_bottom_clearance_m == pytest.approx(0.050)
    obs = spec.build_obstacles(DEFAULT_DESK_Z_M, include_box=True)
    assert len(obs) == 6
    obs_map = {o.name: o for o in obs}
    assert set(obs_map) == {
        "desk",
        "box_floor",
        "box_wall_ny",
        "box_wall_py",
        "box_wall_nx",
        "box_wall_px",
    }
    nom_ny = obs_map["box_wall_ny"]
    assert nom_ny.center_m[1] - nom_ny.size_m[1] / 2.0 == pytest.approx(0.200)
    assert nom_ny.center_m[1] + nom_ny.size_m[1] / 2.0 == pytest.approx(0.203)
    assert obs_map["box_floor"].size_m[0] == pytest.approx(0.300)
    assert obs_map["box_floor"].size_m[1] == pytest.approx(0.200)


def test_symmetric_yaw_guarantees_small_wrist_twist() -> None:
    for cube_yaw in (-44.0, -20.0, 0.0, 12.5, 44.0, 82.0, -82.6):
        for xy in ((0.30, 0.00), (0.45, -0.18), (0.30, 0.30), (0.40, 0.22)):
            aligned = choose_symmetric_yaw_deg(cube_yaw, xy)
            j1_deg = math.degrees(math.atan2(xy[1], xy[0]))
            assert abs(j1_deg - aligned) <= 45.0 + 1e-9
            assert ((aligned - cube_yaw + 45.0) % 90.0 - 45.0) == pytest.approx(0.0, abs=1e-9)


def test_g2_pad_heights_include_camera_stand() -> None:
    ctr_30, tip_30 = g2_pad_heights_below_link6_m(0.030)
    assert 0.158 < ctr_30 < 0.161
    assert 0.178 < tip_30 < 0.181


def test_offline_16_frame_replay_and_trial_trajectory_check(tmp_path: Path) -> None:
    if not (REPLAY_DIR / "capture_meta.json").is_file():
        pytest.skip("live replay captures missing")
    summary = replay_directory(REPLAY_DIR, tmp_path)
    assert summary["total_frames"] == 16
    assert summary["valid_frames"] == 16
    assert 29.0 <= summary["cube_height_mean_mm"] <= 31.0
    assert summary["cube_3d_std_norm_mm"] <= 2.5

    spec = BoxTaskSpec.from_packaging_yaml()
    urdf = compose_calibrated_urdf(DEFAULT_EXPECTED_SN)
    backend = build_collision_backend(urdf, z_desk_m=DEFAULT_DESK_Z_M, box_spec=spec, include_box=True)
    q_start = np.array([-0.006981, -0.553269, -0.44855, 0.003491, 1.001819, -0.003491], dtype=np.float64)
    det = CubeDetection(
        valid=True,
        reason="ok",
        cube_center_base_m=(0.379, -0.035, DEFAULT_DESK_Z_M + 0.015),
        cube_top_z_m=DEFAULT_DESK_Z_M + 0.030,
        cube_height_m=0.030,
        cube_yaw_deg=7.4,
        z_desk_m=DEFAULT_DESK_Z_M,
    )
    heights = compute_pick_place_heights_m(urdf, spec, DEFAULT_DESK_Z_M, cube_top_z_m=det.cube_top_z_m or 0.024)
    assert heights["z_release_m"] > heights["z_rim_m"] + 0.200
    assert heights["z_pregrasp_m"] - heights["z_grasp_m"] < 0.075
    assert heights["z_transit_m"] == pytest.approx(heights["z_release_m"])
    plan = plan_pick_place_trial(backend, urdf, spec, q_start, det)
    assert len(plan.segment_checks) == 8
    assert [p.label for p in plan.segment_checks] == [
        "start->scan",
        "scan->pregrasp",
        "pregrasp->grasp",
        "grasp->lift",
        "blend@lift",
        "lift->release",
        "lift->scan",
        "release->scan",
    ]
    for item in plan.segment_checks:
        floor_mm = 4.0 if item.label in ("pregrasp->grasp", "grasp->lift") else 10.0
        assert item.min_dist_mm >= floor_mm, f"{item.label}: {item.min_dist_mm} < {floor_mm}"
    assert abs(math.degrees(float(plan.q_pregrasp[5]))) <= 46.0
    assert abs(math.degrees(float(plan.q_release[5] - plan.q_lift[5]))) < 2.0

    # Large cube yaw exceeding the ±35 deg carry bound still keeps |J6| <= 36 deg over the box.
    det_large_yaw = CubeDetection(
        valid=True,
        reason="ok",
        cube_center_base_m=(0.379, -0.099, DEFAULT_DESK_Z_M + 0.015),
        cube_top_z_m=DEFAULT_DESK_Z_M + 0.030,
        cube_height_m=0.030,
        cube_yaw_deg=-42.0,
        z_desk_m=DEFAULT_DESK_Z_M,
    )
    plan_large = plan_pick_place_trial(backend, urdf, spec, q_start, det_large_yaw)
    assert abs(math.degrees(float(plan_large.q_release[5]))) <= 36.0


def test_flange_to_controller_tcp_conversion() -> None:
    tcp = flange_to_controller_tcp_mm_rad((0.30, 0.0, 0.32156), 30.0, [0.0, 0.0, 172.0, 0.0, 0.0, 0.0])
    assert tcp[0] == pytest.approx(300.0, abs=1e-4)
    assert tcp[1] == pytest.approx(0.0, abs=1e-4)
    assert tcp[2] == pytest.approx(149.56, abs=1e-3)
    assert abs(math.degrees(float(tcp[3]))) == pytest.approx(180.0, abs=1e-4)
    assert math.degrees(float(tcp[5])) == pytest.approx(30.0, abs=1e-4)


def test_perception_ignores_larger_red_blob_outside_spawn_roi() -> None:
    # Camera looking straight down from (0.35, 0.10, 0.50) in base frame:
    # X_cam = -Y_base, Y_cam = -X_base, Z_cam = -Z_base
    t_base_cam = np.array(
        [
            [0.0, -1.0, 0.0, 0.35],
            [-1.0, 0.0, 0.0, 0.10],
            [0.0, 0.0, -1.0, 0.50],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    intr = CameraIntrinsics(
        width=848, height=480, fx=600.0, fy=600.0, cx=423.5, cy=239.5, distortion_model="pinhole", coeffs=()
    )
    z_desk = -0.006
    cam_to_desk = 0.50 - z_desk
    rgb = np.zeros((480, 848, 3), dtype=np.uint8)
    rgb[:, :] = (30, 140, 110)  # Green ESD mat
    depth = np.full((480, 848), cam_to_desk, dtype=np.float32)

    def paint_box(
        x_base_m: float, y_base_m: float, half_size_m: float, height_m: float, color: tuple[int, int, int]
    ) -> None:
        ys_b = np.linspace(y_base_m - half_size_m, y_base_m + half_size_m, 2)
        xs_b = np.linspace(x_base_m - half_size_m, x_base_m + half_size_m, 2)
        z_cam = 0.50 - (z_desk + height_m)
        us = (-(ys_b - 0.10)) / z_cam * intr.fx + intr.cx
        vs = (-(xs_b - 0.35)) / z_cam * intr.fy + intr.cy
        u0, u1 = int(max(0, round(us.min()))), int(min(847, round(us.max())))
        v0, v1 = int(max(0, round(vs.min()))), int(min(479, round(vs.max())))
        rgb[v0 : v1 + 1, u0 : u1 + 1] = color
        depth[v0 : v1 + 1, u0 : u1 + 1] = z_cam

    # Larger orange/red distraction inside the cardboard box (Y = 0.25 m > 0.145 m ROI)
    paint_box(0.35, 0.25, 0.045, 0.14, (255, 80, 10))
    # True 30 mm red cube inside spawn zone at (0.35, -0.02)
    paint_box(0.35, -0.02, 0.015, 0.030, (240, 30, 20))

    det = TabletopCubePerceptor(CubePerceptionConfig(desk_z_prior_m=z_desk)).detect_single(
        rgb, depth, intr, t_base_cam, rectify=False
    )
    assert det.valid, det.reason
    assert det.cube_center_base_m is not None
    assert det.cube_center_base_m[0] == pytest.approx(0.35, abs=0.005)
    assert det.cube_center_base_m[1] == pytest.approx(-0.02, abs=0.005)
    assert det.cube_height_m == pytest.approx(0.030, abs=0.003)


def test_plan_rejects_cube_near_box_front_wall() -> None:
    spec = BoxTaskSpec.from_packaging_yaml()
    assert adaptive_arch_blend_radius_m(-0.120, spec) == pytest.approx(0.100, abs=1e-6)
    assert adaptive_arch_blend_radius_m(0.095, spec) == pytest.approx(0.05775, abs=1e-6)

    urdf = compose_calibrated_urdf(DEFAULT_EXPECTED_SN)
    backend = build_collision_backend(urdf, z_desk_m=DEFAULT_DESK_Z_M, box_spec=spec, include_box=True)
    q_start = np.array([-0.006981, -0.553269, -0.44855, 0.003491, 1.001819, -0.003491], dtype=np.float64)

    # Edge of tightened safe spawn zone (Y = +95 mm) passes against nominal box wall with adaptive R = 57.75 mm.
    det_edge = CubeDetection(
        valid=True,
        reason="ok",
        cube_center_base_m=(0.300, 0.095, DEFAULT_DESK_Z_M + 0.015),
        cube_top_z_m=DEFAULT_DESK_Z_M + 0.030,
        cube_height_m=0.030,
        cube_yaw_deg=15.0,
        z_desk_m=DEFAULT_DESK_Z_M,
    )
    plan_edge = plan_pick_place_trial(backend, urdf, spec, q_start, det_edge)
    assert len(plan_edge.segment_checks) == 8
    assert plan_edge.blend_radius_m == pytest.approx(0.05775, abs=1e-6)

    # Y = +120 mm stays rejected by safe spawn zone keep-in check.
    det_too_close = CubeDetection(
        valid=True,
        reason="ok",
        cube_center_base_m=(0.300, 0.120, DEFAULT_DESK_Z_M + 0.015),
        cube_top_z_m=DEFAULT_DESK_Z_M + 0.030,
        cube_height_m=0.030,
        cube_yaw_deg=15.0,
        z_desk_m=DEFAULT_DESK_Z_M,
    )
    with pytest.raises(RuntimeError, match="outside safe spawn zone"):
        plan_pick_place_trial(backend, urdf, spec, q_start, det_too_close)


def test_inter_trial_wait_cli_and_summary() -> None:
    import time

    args = build_arg_parser().parse_args(
        ["--mode", "live", "--confirm-motion", "--trials", "20", "--inter-trial-wait-s", "10"]
    )
    assert args.trials == 20
    assert args.inter_trial_wait_s == pytest.approx(10.0)
    t0 = time.monotonic()
    _countdown_wait(0.05, completed_trial=1, total_trials=20)
    assert time.monotonic() - t0 >= 0.045
    metrics = _summarize_trials(
        [{"status": "completed", "spawn_zone_cleared": True, "motion_cycle_s": 8.0, "duration_s": 8.2}] * 19
        + [{"status": "detect_failed"}]
    )
    assert metrics["passed_trials"] == 19
    assert metrics["total_trials"] == 20
    assert metrics["success_rate"] == pytest.approx(0.95)
    assert metrics["gate_passed"] is True


def test_wait_for_live_cube_polls_until_valid_and_confirms(capsys) -> None:
    dummy_rgb = np.zeros((2, 2, 3), dtype=np.uint8)
    dummy_depth = np.zeros((2, 2), dtype=np.float32)
    miss = CubeDetection(valid=False, reason="no red cube candidate found")
    oob = CubeDetection(valid=True, reason="ok", cube_center_base_m=(0.438, -0.2103, 0.01))
    hit = CubeDetection(valid=True, reason="ok", cube_center_base_m=(0.35, 0.0, 0.01))
    seq = [miss, oob, hit, hit]

    class _StubPerceptor:
        def __init__(self) -> None:
            self.calls: list[tuple[int, int]] = []

        def capture_and_detect(
            self, _cam: object, _t: np.ndarray, *, warmup: int = 8, samples: int = 5
        ) -> tuple[CubeDetection, np.ndarray, np.ndarray, None]:
            self.calls.append((warmup, samples))
            return seq[len(self.calls) - 1], dummy_rgb, dummy_depth, None

    stub = _StubPerceptor()
    det, _, _ = _wait_for_live_cube(
        stub,
        None,
        np.eye(4, dtype=np.float64),
        trial_num=10,
        total_trials=20,
        spawn_x_range_m=(0.275, 0.505),
        spawn_y_range_m=(-0.210, 0.095),
        poll_interval_s=0.01,
        prompt_interval_s=0.0,
        settle_after_wait_s=0.02,
    )
    assert det.valid is True
    assert det.cube_center_base_m == hit.cube_center_base_m
    assert stub.calls == [(3, 3), (1, 3), (1, 3), (2, 3)]
    out = capsys.readouterr().out
    assert "[WAITING 10/20]" in out
    assert "超出安全抓区" in out


def test_deterministic_cli_rejects_dry_run_param_writes_and_missing_sn() -> None:
    from examples.rl.sim2real_pick_place.deterministic_pick_place import validate_cli_args

    # dry-run + --apply-controller-params + --confirm-motion must be rejected before connection.
    args_dry = build_arg_parser().parse_args(
        ["--mode", "dry-run", "--apply-controller-params", "--confirm-motion", "--ip", "192.0.2.10"]
    )
    with pytest.raises(SystemExit, match="dry-run"):
        validate_cli_args(args_dry)

    # --apply-controller-params without --expected-sn must also be rejected.
    args_no_sn = build_arg_parser().parse_args(
        ["--mode", "live", "--apply-controller-params", "--confirm-motion", "--ip", "192.0.2.10"]
    )
    with pytest.raises(SystemExit, match="--expected-sn"):
        validate_cli_args(args_no_sn)


def test_readonly_check_disables_baud_autocheck_and_fails_on_g2_status_error() -> None:
    from types import SimpleNamespace

    from examples.rl.sim2real_pick_place.deterministic_pick_place import _check_arm_and_g2_readonly

    baud_flags: list[bool] = []
    status_calls: list[int] = []

    class _Inner:
        _baud_checkset = True
        gripper_is_support_status = True

    def _get_status() -> tuple[int, int]:
        status_calls.append(1)
        return (0, 0) if len(status_calls) == 1 else (23, 0)

    arm = SimpleNamespace(
        axis=6,
        device_type=6,
        version="2.5.0",
        state=2,
        mode=0,
        error_code=0,
        warn_code=0,
        tcp_offset=[0.0] * 6,
        tcp_load=[0.874, [0.0, 0.0, 60.0]],
        collision_sensitivity=2,
        _arm=_Inner(),
        set_baud_checkset_enable=lambda enabled: baud_flags.append(bool(enabled)),
        get_robot_sn=lambda: (0, "TEST_SN_001"),
        get_gripper_err_code=lambda *, check_baud=True: (assert_false(check_baud), 0)[1:] or (0, 0),
        get_joint_states=lambda is_radian=True, num=3: (0, [[0.0] * 7, [0.0] * 7, [0.0] * 7]),
        get_gripper_g2_position=lambda *, check_baud=True: (assert_false(check_baud), 84)[1:] or (0, 84),
        get_gripper_status=_get_status,
    )

    def assert_false(val: bool) -> int:
        assert val is False
        return 0

    arm.get_gripper_err_code = lambda *, check_baud=True: (assert_false(check_baud), 0)
    arm.get_gripper_g2_position = lambda *, check_baud=True: (assert_false(check_baud), 84)

    ok = _check_arm_and_g2_readonly(arm, "TEST_SN_001")
    assert ok["g2_status"] == 0
    assert baud_flags == [False]
    assert len(status_calls) == 1

    with pytest.raises(RuntimeError, match="get_gripper_status failed"):
        _check_arm_and_g2_readonly(arm, "TEST_SN_001")


def test_compose_calibrated_urdf_rejects_missing_yaml_and_missing_sn(tmp_path: Path) -> None:
    missing_yaml = tmp_path / "missing_kinematics.yaml"
    with pytest.raises(FileNotFoundError, match="kinematics calibration YAML not found"):
        compose_calibrated_urdf("TEST_SN_001", kinematics_yaml=missing_yaml)

    existing_yaml = tmp_path / "kinematics.yaml"
    existing_yaml.write_text("dummy: true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected_sn"):
        compose_calibrated_urdf(None, kinematics_yaml=existing_yaml)


def test_box_geometry_trajectory_check_delegates_nan_and_jump_rejection(monkeypatch) -> None:
    from types import SimpleNamespace

    import examples.rl.sim2real_pick_place.box_geometry as bg

    class _DummyBackend:
        def body_pose_in_base(self, _link: str, _q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return np.array([0.3, 0.0, 0.3], dtype=np.float64), np.eye(3, dtype=np.float64)

        def check(self, _q: np.ndarray, *, stage: str) -> SimpleNamespace:
            _ = stage
            return SimpleNamespace(min_distance_m=0.05, colliding=False, link_a="a", link_b="b", environment=False)

    monkeypatch.setattr(bg, "solve_ik_dls", lambda *a, **kw: (np.zeros(6), float("nan"), float("nan")))
    with pytest.raises(RuntimeError, match="IK failed"):
        bg.check_cartesian_segment_clearance(
            _DummyBackend(),  # type: ignore[arg-type]
            (0.3, 0.0, 0.3),
            0.0,
            (0.35, 0.0, 0.3),
            0.0,
            np.zeros(6),
            label="nan_seg",
            samples=2,
        )

    seq = [0.0, math.pi, 0.0]
    idx = {"i": 0}

    def _flip_ik(*_a, **_kw):
        q = np.zeros(6, dtype=np.float64)
        q[0] = seq[idx["i"]]
        idx["i"] += 1
        return q, 0.0, 0.0

    monkeypatch.setattr(bg, "solve_ik_dls", _flip_ik)
    with pytest.raises(RuntimeError, match=r"jump 180\.00 deg"):
        bg.check_blended_corner_clearance(
            _DummyBackend(),  # type: ignore[arg-type]
            (0.3, 0.0, 0.2),
            (0.3, 0.0, 0.3),
            (0.3, 0.1, 0.3),
            0.0,
            0.0,
            0.0,
            np.zeros(6),
            radius_m=0.03,
            label="flip_corner",
            samples=2,
        )


def test_blend_radius_clamped_and_oversized_explicit_rejected() -> None:
    spec = BoxTaskSpec.from_packaging_yaml()
    urdf = compose_calibrated_urdf(DEFAULT_EXPECTED_SN)
    backend = build_collision_backend(urdf, z_desk_m=DEFAULT_DESK_Z_M, box_spec=spec, include_box=True)
    q_start = np.array([-0.006981, -0.553269, -0.44855, 0.003491, 1.001819, -0.003491], dtype=np.float64)
    det = CubeDetection(
        valid=True,
        reason="ok",
        cube_center_base_m=(0.379, -0.035, DEFAULT_DESK_Z_M + 0.015),
        cube_top_z_m=DEFAULT_DESK_Z_M + 0.030,
        cube_height_m=0.030,
        cube_yaw_deg=7.4,
        z_desk_m=DEFAULT_DESK_Z_M,
    )
    plan = plan_pick_place_trial(backend, urdf, spec, q_start, det)
    max_r = 0.45 * min(
        float(np.linalg.norm(np.array(plan.pos_lift) - np.array(plan.pos_grasp))),
        float(np.linalg.norm(np.array(plan.pos_release) - np.array(plan.pos_lift))),
    )
    assert plan.blend_radius_m == pytest.approx(max_r, abs=1e-9)
    assert plan.blend_radius_m < 0.100

    with pytest.raises(RuntimeError, match="exceeds 45% segment limit"):
        plan_pick_place_trial(backend, urdf, spec, q_start, det, blend_radius_m=0.100)


def test_deterministic_g2_feedback_timeout_and_cli_trials_validation(monkeypatch) -> None:
    from types import SimpleNamespace

    from examples.rl.sim2real_pick_place.deterministic_pick_place import _move_g2, validate_cli_args

    args_zero = build_arg_parser().parse_args(
        ["--mode", "live", "--confirm-motion", "--ip", "192.0.2.10", "--expected-sn", "TEST_SN_001", "--trials", "0"]
    )
    with pytest.raises(SystemExit, match="--trials must be >= 1"):
        validate_cli_args(args_zero)

    seen_calls: list[dict[str, object]] = []

    def _make_arm(*, cmd_code: int = 0, sc: int = 0, status: int = 0, gc: int = 0, pos: int = 84):
        def _set_pos(**kw):
            seen_calls.append(dict(kw))
            return cmd_code

        return SimpleNamespace(
            _arm=SimpleNamespace(get_gripper_status=lambda check_baud=False: (sc, status)),
            set_baud_checkset_enable=lambda _v: 0,
            set_gripper_g2_position=_set_pos,
            get_gripper_g2_position=lambda check_baud=False: (gc, pos),
            get_gripper_status=lambda: (sc, status),
        )

    # 1. SDK command / wait failure raises immediately.
    with pytest.raises(RuntimeError, match="set_gripper_g2_position\\(84.0\\) failed"):
        _move_g2(_make_arm(cmd_code=3), pos_mm=84.0, speed_mm_s=112, force=30, timeout_s=0.5)
    assert seen_calls[-1]["wait"] is True
    assert seen_calls[-1]["wait_motion"] is False
    assert seen_calls[-1]["check_baud"] is False

    # 2. Final position read failure (e.g. gc=23) raises rather than returning stale data.
    with pytest.raises(RuntimeError, match="G2 feedback failed"):
        _move_g2(_make_arm(sc=0, status=2, gc=23, pos=30), pos_mm=22.0, speed_mm_s=112, force=50)

    # 3. Open/positioning move with require_reached=True rejects stuck/caught jaw (29 mm, CAUGHT).
    with pytest.raises(RuntimeError, match="G2 did not reach target"):
        _move_g2(
            _make_arm(sc=0, status=2, gc=0, pos=29),
            pos_mm=84.0,
            speed_mm_s=112,
            force=30,
            require_reached=True,
        )

    # 4. Valid open (STOPPED, 83 mm) and valid grasp (CAUGHT, 30 mm) succeed.
    res_open = _move_g2(
        _make_arm(sc=0, status=0, gc=0, pos=83),
        pos_mm=84.0,
        speed_mm_s=112,
        force=30,
        require_reached=True,
    )
    assert res_open["final_mm"] == 83 and res_open["object_caught"] is False

    res_close = _move_g2(
        _make_arm(sc=0, status=2, gc=0, pos=30),
        pos_mm=22.0,
        speed_mm_s=112,
        force=50,
    )
    assert res_close["final_mm"] == 30 and res_close["object_caught"] is True


def test_deterministic_sn_mismatch_and_dry_run_detect_fail_closed(tmp_path: Path, monkeypatch) -> None:
    import json
    import sys
    import types

    import examples.rl.sim2real_pick_place.deterministic_pick_place as det_mod

    calls: list[tuple[str, object]] = []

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
            self._arm = _FakeInner()
            self._sn = "WRONG_SN_999"

        def set_baud_checkset_enable(self, _v: bool) -> int:
            return 0

        def get_robot_sn(self):
            return 0, self._sn

        def get_gripper_err_code(self, *, check_baud: bool = True):
            return 0, 0

        def get_joint_states(self, is_radian: bool = True, num: int = 3):
            return 0, [[0.0, -0.35, -0.95, 0.0, 1.30, 0.0, 0.0], [0.0] * 7, [0.0] * 7]

        def get_gripper_g2_position(self, *, check_baud: bool = True):
            return 0, 84

        def get_gripper_status(self):
            return 0, 0

        def set_state(self, state: int) -> int:
            calls.append(("set_state", state))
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
    monkeypatch.setattr(det_mod.time, "sleep", lambda _s: None)

    args_live = build_arg_parser().parse_args(
        [
            "--mode",
            "live",
            "--confirm-motion",
            "--ip",
            "192.0.2.10",
            "--expected-sn",
            "TEST_SN_001",
            "--out-dir",
            str(tmp_path / "sn_mismatch"),
        ]
    )
    with pytest.raises(RuntimeError, match="Expected SN TEST_SN_001"):
        det_mod.run(args_live)
    assert ("set_state", 4) not in calls
    assert ("disconnect", None) in calls

    # dry-run with failed detection must write summary.json and exit with RuntimeError (without set_state(4)).
    calls.clear()

    def _arm_ok(*args, **kwargs):
        inst = _FakeArm(*args, **kwargs)
        inst._sn = "TEST_SN_001"
        return inst

    fake_wrapper.XArmAPI = _arm_ok  # type: ignore[attr-defined]

    class _FakeCam:
        def __init__(self, *_a, **_kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def read_frame(self, align_to_color: bool = True):
            return None

    monkeypatch.setattr(det_mod, "RealSenseCamera", _FakeCam)
    monkeypatch.setattr(
        det_mod.TabletopCubePerceptor,
        "capture_and_detect",
        lambda self, cam, t, warmup=3, samples=3: (
            CubeDetection(valid=False, reason="no red cube candidate found"),
            np.zeros((2, 2, 3), dtype=np.uint8),
            np.zeros((2, 2), dtype=np.float32),
            None,
        ),
    )
    dry_out = tmp_path / "dry_fail"
    args_dry = build_arg_parser().parse_args(
        [
            "--mode",
            "dry-run",
            "--ip",
            "192.0.2.10",
            "--expected-sn",
            "TEST_SN_001",
            "--out-dir",
            str(dry_out),
        ]
    )
    with pytest.raises(RuntimeError, match="dry-run cube detection failed"):
        det_mod.run(args_dry)
    assert ("set_state", 4) not in calls
    summaries = list(dry_out.glob("*/summary.json"))
    assert len(summaries) == 1
    assert json.loads(summaries[0].read_text(encoding="utf-8"))["trials"][0]["status"] == "detect_failed"


def test_resolve_d435_color_extrinsic_and_live_verification(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from ufactory.cameras import CameraCalibration, compute_flange_to_optical_cv, save_camera_calibration

    from examples.rl.sim2real_pick_place.box_geometry import (
        resolve_d435_color_extrinsic,
        verify_live_d435_calibration,
    )

    urdf = compose_calibrated_urdf(DEFAULT_EXPECTED_SN)
    nom_c = compute_flange_to_optical_cv(urdf, "link6", "d435", stream="color")
    nom_d = compute_flange_to_optical_cv(urdf, "link6", "d435", stream="depth")
    # Point-transform semantics: P_depth = T_color_to_depth @ P_color  =>  T_c2d = inv(T_flange_depth) @ T_flange_color.
    t_c2d = np.linalg.inv(nom_d) @ nom_c
    calib = CameraCalibration(
        format_version=1,
        camera_model="d435",
        camera_sn="CAM_SN_001",
        robot_sn="TEST_SN_001",
        reference_stream="depth",
        sensor_extrinsics={"color_to_depth": t_c2d},
        t_flange_optical_cv=nom_d,
    )
    calib_path = save_camera_calibration(tmp_path / "d435_depth_ref.yaml", calib)
    t_resolved, loaded = resolve_d435_color_extrinsic(
        urdf,
        calib_path,
        expected_camera_sn="CAM_SN_001",
        expected_robot_sn="TEST_SN_001",
        require_robot_sn=True,
    )
    assert loaded is not None
    np.testing.assert_allclose(t_resolved, nom_c, atol=1e-9)

    # Reverse factory key (depth_to_color) must yield the exact same color extrinsic.
    t_d2c = np.linalg.inv(nom_c) @ nom_d
    calib_rev_path = save_camera_calibration(
        tmp_path / "d435_depth_ref_rev.yaml",
        CameraCalibration(
            format_version=1,
            camera_model="d435",
            camera_sn="CAM_SN_001",
            robot_sn="TEST_SN_001",
            reference_stream="depth",
            sensor_extrinsics={"depth_to_color": t_d2c},
            t_flange_optical_cv=nom_d,
        ),
    )
    t_resolved_rev, _ = resolve_d435_color_extrinsic(
        urdf,
        calib_rev_path,
        expected_camera_sn="CAM_SN_001",
        expected_robot_sn="TEST_SN_001",
        require_robot_sn=True,
    )
    np.testing.assert_allclose(t_resolved_rev, nom_c, atol=1e-9)

    with pytest.raises(ValueError, match="camera serial"):
        resolve_d435_color_extrinsic(urdf, calib_path, expected_camera_sn="OTHER_CAM")
    with pytest.raises(ValueError, match="robot SN"):
        resolve_d435_color_extrinsic(urdf, calib_path, expected_robot_sn="OTHER_ROBOT")

    no_rsn_path = save_camera_calibration(
        tmp_path / "d435_no_rsn.yaml",
        CameraCalibration(
            format_version=1,
            camera_model="d435",
            camera_sn="CAM_SN_001",
            robot_sn=None,
            reference_stream="color",
            t_flange_optical_cv=nom_c,
        ),
    )
    with pytest.raises(ValueError, match="missing required robot_sn"):
        resolve_d435_color_extrinsic(urdf, no_rsn_path, expected_robot_sn="TEST_SN_001", require_robot_sn=True)

    # Live camera profile mismatch must fail closed.
    bad_model_cam = SimpleNamespace(
        get_calibration=lambda: SimpleNamespace(camera_model="d405", camera_sn="CAM_SN_001")
    )
    with pytest.raises(RuntimeError, match="Expected live D435"):
        verify_live_d435_calibration(bad_model_cam, loaded)

    bad_sn_cam = SimpleNamespace(get_calibration=lambda: SimpleNamespace(camera_model="d435", camera_sn="WRONG_CAM"))
    with pytest.raises(RuntimeError, match="does not match calibration serial"):
        verify_live_d435_calibration(bad_sn_cam, loaded)


def test_robotiq_2f_85_geometry_matches_mujoco_mesh_and_plans_trajectory_check() -> None:
    import mujoco
    from ufactory.cameras import compute_link_to_frame_transform

    from examples.rl.sim2real_pick_place.box_geometry import (
        gripper_pad_heights_below_link6_m,
        sample_gripper_clearance_gaps_m,
        urdf_drive_joint_z_from_link6,
    )
    from examples.rl.sim2real_pick_place.gripper_spec import get_gripper_spec

    grip = get_gripper_spec("robotiq_2f_85")
    spec = BoxTaskSpec.from_packaging_yaml()
    urdf_g2 = compose_calibrated_urdf(DEFAULT_EXPECTED_SN, gripper="gripper_g2")
    urdf_rq = compose_calibrated_urdf(DEFAULT_EXPECTED_SN, gripper="robotiq_2f_85")

    # D435 optical frame transform must stay identical between G2 and Robotiq 2F-85.
    t_g2 = compute_link_to_frame_transform(urdf_g2, "link6", "d435_color_optical_frame")
    t_rq = compute_link_to_frame_transform(urdf_rq, "link6", "d435_color_optical_frame")
    np.testing.assert_allclose(t_rq, t_g2, atol=1e-9)

    # Verify analytic pad tip Z matches actual MuJoCo collision mesh vertices (< 0.05 mm).
    drive_z = urdf_drive_joint_z_from_link6(urdf_rq, gripper="robotiq_2f_85")
    pad_ctr_30, pad_tip_30 = gripper_pad_heights_below_link6_m(
        0.030, drive_z_from_link6_m=drive_z, gripper="robotiq_2f_85"
    )
    assert 0.156 < pad_ctr_30 < 0.158
    assert 0.175 < pad_tip_30 < 0.177

    backend = build_collision_backend(
        urdf_rq,
        z_desk_m=DEFAULT_DESK_Z_M,
        box_spec=spec,
        include_box=True,
        gripper_drive_rad=grip.gap_m_to_sim_drive(0.030),
        gripper="robotiq_2f_85",
    )
    q0 = np.zeros(6, dtype=np.float64)
    backend.check(q0, stage="probe", gripper_drive=grip.gap_m_to_sim_drive(0.030))
    m, data = backend.model, backend.data
    l6_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "link6")
    l6_pos = data.xpos[l6_id]
    l6_rot = data.xmat[l6_id].reshape(3, 3)
    lf_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "robotiq_2f_85_left_finger")
    max_z = -math.inf
    for gid in range(m.ngeom):
        if m.geom_bodyid[gid] != lf_id or m.geom_type[gid] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = m.geom_dataid[gid]
        v0, vn = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        vw = m.mesh_vert[v0 : v0 + vn] @ data.geom_xmat[gid].reshape(3, 3).T + data.geom_xpos[gid]
        vl6 = (vw - l6_pos) @ l6_rot
        max_z = max(max_z, float(vl6[:, 2].max()))
    assert abs(max_z - pad_tip_30) < 5e-5

    # Max-reach peak (10.71 mm) is injected across [0.005, 0.030].
    gaps = sample_gripper_clearance_gaps_m(0.005, 0.030, gripper="robotiq_2f_85")
    assert any(abs(g - grip.max_reach_gap_m) < 1e-6 for g in gaps)

    # Full 8-segment Stage A trajectory check passes on Robotiq 2F-85.
    q_start = np.array([-0.007, -0.553, -0.449, 0.003, 1.002, -0.003], dtype=np.float64)
    det = CubeDetection(
        valid=True,
        reason="ok",
        cube_center_base_m=(0.379, -0.035, DEFAULT_DESK_Z_M + 0.015),
        cube_top_z_m=DEFAULT_DESK_Z_M + 0.030,
        cube_height_m=0.030,
        cube_yaw_deg=12.0,
        z_desk_m=DEFAULT_DESK_Z_M,
    )
    plan = plan_pick_place_trial(backend, urdf_rq, spec, q_start, det, gripper="robotiq_2f_85")
    assert len(plan.segment_checks) == 8
    for item in plan.segment_checks:
        floor_mm = 4.0 if item.label in ("pregrasp->grasp", "grasp->lift") else 10.0
        assert item.min_dist_mm >= floor_mm, f"{item.label}: {item.min_dist_mm} < {floor_mm}"


def test_camera_spec_payload_and_gemini_305_extrinsics() -> None:
    from types import SimpleNamespace

    from ufactory.robots.assembly import AssemblyError

    from examples.rl.sim2real_pick_place.box_geometry import (
        combined_tool_payload,
        resolve_wrist_camera_extrinsic,
        verify_live_camera_calibration,
    )
    from examples.rl.sim2real_pick_place.camera_spec import (
        get_camera_spec,
        parse_camera_res,
    )

    d435_spec = get_camera_spec("d435i")
    g305_spec = get_camera_spec("orbbec_gemini_305")
    assert d435_spec.name == "d435"
    assert d435_spec.scan_warmup_frames == 6
    assert d435_spec.scan_flange_pos_m == (0.320, 0.000, 0.420)
    assert d435_spec.desk_z_nominal_m is None
    assert g305_spec.name == "gemini_305"
    assert g305_spec.reference_stream == "left"
    assert g305_spec.default_res == (848, 480)
    assert g305_spec.scan_warmup_frames == 28
    assert g305_spec.scan_flange_pos_m == (0.300, 0.000, 0.325)
    assert g305_spec.desk_z_nominal_m == pytest.approx(-0.0080)
    assert parse_camera_res(None, camera="gemini_305") == (848, 480)
    assert parse_camera_res("1280x720", camera="gemini_305") == (1280, 720)
    with pytest.raises(ValueError, match="unsupported camera"):
        get_camera_spec("thermal_cam")
    with pytest.raises(ValueError, match="WxH"):
        parse_camera_res("848-480")
    with pytest.raises(ValueError, match="positive"):
        parse_camera_res("0x480")

    mass_g2, _ = combined_tool_payload("gripper_g2", "gemini_305")
    mass_rq, com_rq = combined_tool_payload("robotiq_2f_85", "gemini_305")
    assert mass_g2 == pytest.approx(0.867, abs=1e-6)
    assert mass_rq == pytest.approx(1.155, abs=1e-6)
    assert com_rq == pytest.approx((5.6, -0.1, 53.1))

    # Live model/serial checks fail closed for Gemini 305.
    bad_model = SimpleNamespace(get_calibration=lambda: SimpleNamespace(camera_model="d435", camera_sn="OB_TEST_01"))
    with pytest.raises(RuntimeError, match="Expected live Orbbec Gemini 305"):
        verify_live_camera_calibration(bad_model, None, camera="gemini_305")
    bad_sn = SimpleNamespace(get_calibration=lambda: SimpleNamespace(camera_model="gemini_305", camera_sn="WRONG"))
    with pytest.raises(RuntimeError, match="does not match expected serial"):
        verify_live_camera_calibration(bad_sn, None, camera="gemini_305", expected_camera_sn="OB_TEST_01")

    try:
        urdf_g2 = compose_calibrated_urdf(DEFAULT_EXPECTED_SN, gripper="gripper_g2", camera="gemini_305")
        urdf_rq = compose_calibrated_urdf(DEFAULT_EXPECTED_SN, gripper="robotiq_2f_85", camera="gemini_305")
    except AssemblyError as exc:
        if "excluded from PyPI wheel" in str(exc):
            pytest.skip(str(exc))
        raise

    t_g2, _ = resolve_wrist_camera_extrinsic(urdf_g2, None, camera="gemini_305")
    t_rq, _ = resolve_wrist_camera_extrinsic(urdf_rq, None, camera="gemini_305")
    np.testing.assert_allclose(t_rq, t_g2, atol=1e-9)
    np.testing.assert_allclose(t_rq[:3, 3] * 1000.0, [67.496, -8.997, 22.020], atol=0.01)


def test_capture_and_detect_flushes_frames_before_warmup(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from ufactory.cameras import CameraIntrinsics

    from examples.rl.sim2real_pick_place.perception import CubeDetection, CubePerceptionConfig, TabletopCubePerceptor

    events: list[str] = []
    intr = CameraIntrinsics(width=4, height=4, fx=10.0, fy=10.0, cx=1.5, cy=1.5)
    rgb = np.zeros((4, 4, 3), dtype=np.uint8)
    depth = np.full((4, 4), 0.3, dtype=np.float32)

    class _FlushCam:
        def flush_frames(self) -> int:
            events.append("flush")
            return 10

        def read_frame(self, *, align_to_color: bool = True):
            events.append("read")
            return SimpleNamespace(rgb=rgb, aligned_depth_m=depth, color_intrinsics=intr)

    class _NoFlushCam:
        def read_frame(self, *, align_to_color: bool = True):
            events.append("read_no_flush")
            return SimpleNamespace(rgb=rgb, aligned_depth_m=depth, color_intrinsics=intr)

    perceptor = TabletopCubePerceptor(CubePerceptionConfig())
    monkeypatch.setattr(
        perceptor,
        "detect_single",
        lambda *_a, **_kw: CubeDetection(valid=False, reason="no red cube candidate found"),
    )

    perceptor.capture_and_detect(_FlushCam(), np.eye(4, dtype=np.float64), warmup=3, samples=2)
    assert events == ["flush", "read", "read", "read", "read", "read"]

    events.clear()
    perceptor.capture_and_detect(_NoFlushCam(), np.eye(4, dtype=np.float64), warmup=2, samples=1)
    assert events == ["read_no_flush", "read_no_flush", "read_no_flush"]
