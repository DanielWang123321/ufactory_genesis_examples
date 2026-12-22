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


def test_box_spec_matches_packaging_showcase() -> None:
    spec = BoxTaskSpec.from_packaging_yaml()
    assert spec.cube_size_m == pytest.approx(0.030)
    assert spec.cube_mass_kg == pytest.approx(0.017)
    assert spec.box_outer_size_m == pytest.approx((0.300, 0.200, 0.150))
    assert spec.box_center_xy_m == pytest.approx((0.300, 0.300))
    assert spec.release_bottom_clearance_m == pytest.approx(0.050)
    obs = spec.build_obstacles(DEFAULT_DESK_Z_M, include_box=True, box_xy_margin_m=0.0)
    assert len(obs) == 6
    assert {o.name for o in obs} == {
        "desk",
        "box_floor",
        "box_wall_ny",
        "box_wall_py",
        "box_wall_nx",
        "box_wall_px",
    }
    obs_inflated = {o.name: o for o in spec.build_obstacles(DEFAULT_DESK_Z_M, include_box=True, box_xy_margin_m=0.025)}
    wall_ny = obs_inflated["box_wall_ny"]
    assert wall_ny.center_m[1] - wall_ny.size_m[1] / 2.0 == pytest.approx(0.175)
    assert obs_inflated["box_floor"].size_m[0] == pytest.approx(0.350)
    assert obs_inflated["box_floor"].size_m[1] == pytest.approx(0.250)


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


def test_offline_16_frame_replay_and_trial_preflight(tmp_path: Path) -> None:
    if not (REPLAY_DIR / "manifest.json").is_file():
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
    assert len(plan.preflight) == 7
    assert [p.label for p in plan.preflight] == [
        "start->scan",
        "scan->pregrasp",
        "pregrasp->grasp",
        "grasp->lift",
        "blend@lift",
        "lift->release",
        "release->scan",
    ]
    for item in plan.preflight:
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
    assert adaptive_arch_blend_radius_m(0.095, spec) == pytest.approx(0.044, abs=1e-6)

    urdf = compose_calibrated_urdf(DEFAULT_EXPECTED_SN)
    backend = build_collision_backend(urdf, z_desk_m=DEFAULT_DESK_Z_M, box_spec=spec, include_box=True)
    q_start = np.array([-0.006981, -0.553269, -0.44855, 0.003491, 1.001819, -0.003491], dtype=np.float64)

    # Edge of tightened safe spawn zone (Y = +95 mm) passes with adaptive R = 44 mm.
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
    assert len(plan_edge.preflight) == 7
    assert plan_edge.blend_radius_m == pytest.approx(0.044, abs=1e-6)

    # Y = +120 mm infringes G2 right_outer_knuckle against inflated box wall (Y = 175 mm).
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


def test_wait_for_live_cube_polls_until_valid_and_confirms() -> None:
    dummy_rgb = np.zeros((2, 2, 3), dtype=np.uint8)
    dummy_depth = np.zeros((2, 2), dtype=np.float32)
    miss = CubeDetection(valid=False, reason="no red cube candidate found")
    hit = CubeDetection(valid=True, reason="ok", cube_center_base_m=(0.35, 0.0, 0.01))
    seq = [miss, miss, hit, hit]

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
        trial_num=1,
        total_trials=20,
        poll_interval_s=0.01,
        prompt_interval_s=0.01,
        settle_after_wait_s=0.02,
    )
    assert det.valid is True
    assert stub.calls == [(3, 3), (1, 3), (1, 3), (2, 3)]
