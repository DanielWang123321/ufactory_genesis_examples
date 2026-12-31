#!/usr/bin/env python3
"""Stage 1 D435 tabletop plane and red-cube 3D+yaw perception with offline 16-frame replay."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image
from ufactory.cameras import (
    CameraIntrinsics,
    compute_rectify_maps,
    deproject_pixels,
    genesis_pinhole_intrinsics,
    genesis_vfov_from_intrinsics,
    project_points,
    rectify_depth,
    rectify_rgb,
)

from examples.rl.sim2real_pick_place.box_geometry import (
    DEFAULT_DESK_Z_M,
    DEFAULT_EXPECTED_SN,
    SPAWN_X_RANGE_M,
    SPAWN_Y_RANGE_M,
    compose_calibrated_urdf,
    resolve_wrist_camera_extrinsic,
)
from examples.rl.sim2real_pick_place.camera_spec import DEFAULT_CAMERA, get_camera_spec

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class CubePerceptionConfig:
    """Thresholds for Stage 1 D435 RGB-D cube + green ESD mat detection."""

    # Red cube HSV thresholds (tight saturation rejects background clutter on edges)
    red_sat_min: int = 130
    red_val_min: int = 40
    # Green ESD mat HSV thresholds
    desk_hue_range: tuple[int, int] = (50, 102)
    desk_sat_min: int = 60
    desk_val_range: tuple[int, int] = (30, 235)
    # Physical sanity bounds (30 mm cube)
    expected_cube_size_m: float = 0.030
    height_range_m: tuple[float, float] = (0.023, 0.037)
    side_range_m: tuple[float, float] = (0.018, 0.042)
    max_aspect_ratio: float = 1.45
    max_desk_tilt_deg: float = 3.0
    desk_z_prior_m: float = DEFAULT_DESK_Z_M
    desk_z_tol_m: float = 0.025
    top_band_m: float = 0.0055
    exclude_bottom_px_at_480: int = 24
    min_depth_m: float = 0.14
    max_depth_m: float = 0.85
    min_cube_pixels_at_480: int = 120
    min_desk_pixels: int = 800
    ransac_iters: int = 60
    ransac_thresh_m: float = 0.003
    spawn_x_range_m: tuple[float, float] | None = SPAWN_X_RANGE_M
    spawn_y_range_m: tuple[float, float] | None = SPAWN_Y_RANGE_M


@dataclass(frozen=True)
class CubeDetection:
    valid: bool
    reason: str
    cube_center_base_m: tuple[float, float, float] | None = None
    cube_top_z_m: float | None = None
    cube_height_m: float | None = None
    cube_yaw_deg: float | None = None
    rect_sides_mm: tuple[float, float] | None = None
    z_desk_m: float | None = None
    desk_tilt_deg: float | None = None
    mask_area_px: int = 0
    top_point_count: int = 0
    desk_point_count: int = 0
    rect_corners_base_m: FloatArray | None = None
    rect_corners_uv: FloatArray | None = None
    rgb_rect: NDArray[np.uint8] | None = None
    mask_rect: NDArray[np.bool_] | None = None

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "reason": self.reason,
            "cube_center_base_mm": None
            if self.cube_center_base_m is None
            else [round(v * 1000.0, 2) for v in self.cube_center_base_m],
            "cube_top_z_mm": None if self.cube_top_z_m is None else round(self.cube_top_z_m * 1000.0, 2),
            "cube_height_mm": None if self.cube_height_m is None else round(self.cube_height_m * 1000.0, 2),
            "cube_yaw_deg": None if self.cube_yaw_deg is None else round(self.cube_yaw_deg, 2),
            "rect_sides_mm": None
            if self.rect_sides_mm is None
            else [round(self.rect_sides_mm[0], 2), round(self.rect_sides_mm[1], 2)],
            "z_desk_mm": None if self.z_desk_m is None else round(self.z_desk_m * 1000.0, 2),
            "desk_tilt_deg": None if self.desk_tilt_deg is None else round(self.desk_tilt_deg, 3),
            "mask_area_px": self.mask_area_px,
            "top_point_count": self.top_point_count,
            "desk_point_count": self.desk_point_count,
        }


def _segment_red_candidates(
    rgb: NDArray[np.uint8],
    cfg: CubePerceptionConfig,
    min_area: int,
) -> tuple[NDArray[np.bool_], list[tuple[NDArray[np.bool_], int]]]:
    h = int(rgb.shape[0])
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    m1 = cv2.inRange(
        hsv,
        np.array([0, cfg.red_sat_min, cfg.red_val_min], dtype=np.uint8),
        np.array([15, 255, 255], dtype=np.uint8),
    )
    m2 = cv2.inRange(
        hsv,
        np.array([165, cfg.red_sat_min, cfg.red_val_min], dtype=np.uint8),
        np.array([180, 255, 255], dtype=np.uint8),
    )
    scale = max(1, int(round(h / 480.0)))
    k_open = np.ones((5 * scale, 5 * scale), dtype=np.uint8)
    k_close = np.ones((3 * scale, 3 * scale), dtype=np.uint8)
    mask = cv2.morphologyEx(m1 | m2, cv2.MORPH_OPEN, k_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    exclude_px = max(16, int(round(cfg.exclude_bottom_px_at_480 * h / 480.0)))
    mask[-exclude_px:, :] = 0
    union_mask = mask > 0
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if num <= 1:
        return union_mask, []
    candidates: list[tuple[NDArray[np.bool_], int]] = []
    for label_id in range(1, num):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area >= min_area:
            candidates.append((labels == label_id, area))
    candidates.sort(key=lambda item: item[1], reverse=True)
    return union_mask, candidates


def _fit_desk_plane(
    rgb: NDArray[np.uint8],
    depth_m: NDArray[np.float32],
    intr: CameraIntrinsics,
    t_base_cam: FloatArray,
    red_mask: NDArray[np.bool_],
    cfg: CubePerceptionConfig,
) -> tuple[float, float, int, bool]:
    """Fit the green ESD mat plane in base frame via deterministic RANSAC + SVD."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gmask = cv2.inRange(
        hsv,
        np.array([cfg.desk_hue_range[0], cfg.desk_sat_min, cfg.desk_val_range[0]], dtype=np.uint8),
        np.array([cfg.desk_hue_range[1], 255, cfg.desk_val_range[1]], dtype=np.uint8),
    )
    dilated_red = cv2.dilate(red_mask.astype(np.uint8), np.ones((15, 15), dtype=np.uint8)) > 0
    valid = (
        (gmask > 0) & (~dilated_red) & np.isfinite(depth_m) & (depth_m > cfg.min_depth_m) & (depth_m < cfg.max_depth_m)
    )
    exclude_px = max(24, int(round(36 * rgb.shape[0] / 480.0)))
    valid[-exclude_px:, :] = False
    ys, xs = np.where(valid)
    if xs.size < cfg.min_desk_pixels:
        return cfg.desk_z_prior_m, 0.0, int(xs.size), False

    # Subsample deterministically for fast (<1 ms) robust plane fitting
    stride = max(1, int(math.sqrt(xs.size / 4000.0)))
    ys_s, xs_s = ys[::stride], xs[::stride]
    uv = np.column_stack([xs_s, ys_s]).astype(np.float64)
    z = depth_m[ys_s, xs_s].astype(np.float64)
    pts_cam = deproject_pixels(uv, z, intr)
    pts_base = pts_cam @ t_base_cam[:3, :3].T + t_base_cam[:3, 3]
    near_prior = np.abs(pts_base[:, 2] - cfg.desk_z_prior_m) <= cfg.desk_z_tol_m
    if int(near_prior.sum()) >= 200:
        pts_base = pts_base[near_prior]
    if pts_base.shape[0] < 200:
        return float(np.median(pts_base[:, 2])), 0.0, int(pts_base.shape[0]), False

    rng = np.random.default_rng(0)
    best_inliers: NDArray[np.bool_] | None = None
    best_count = -1
    n = pts_base.shape[0]
    # Reject strongly tilted 3-point noise planes on smooth passive-stereo tabletops.
    min_nz = math.cos(math.radians(max(float(cfg.max_desk_tilt_deg) * 2.5, 8.0)))
    for _ in range(cfg.ransac_iters):
        idx = rng.choice(n, size=3, replace=False)
        p0, p1, p2 = pts_base[idx]
        normal = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(normal))
        if norm < 1e-6:
            continue
        normal /= norm
        if abs(float(normal[2])) < min_nz:
            continue
        dists = np.abs((pts_base - p0) @ normal)
        inliers = dists <= cfg.ransac_thresh_m
        cnt = int(inliers.sum())
        if cnt > best_count:
            best_count = cnt
            best_inliers = inliers
    pts_fit = pts_base[best_inliers] if best_inliers is not None and best_count >= 100 else pts_base
    centroid = pts_fit.mean(axis=0)
    _, _, vt = np.linalg.svd(pts_fit - centroid, full_matrices=False)
    normal = vt[-1]
    if normal[2] < 0.0:
        normal = -normal
    tilt_deg = float(math.degrees(math.acos(np.clip(normal[2], -1.0, 1.0))))
    z_desk = float(np.median(pts_fit[:, 2]))
    return z_desk, tilt_deg, int(pts_fit.shape[0]), True


def _empty_observation_failure_reason(
    rgb: NDArray[np.uint8],
    depth_m: NDArray[np.float32],
    intr: CameraIntrinsics,
    t_base_cam: FloatArray,
    desk_n: int,
    desk_fitted: bool,
    cfg: CubePerceptionConfig,
) -> str | None:
    """Return a non-empty reason when frame quality is insufficient to certify an empty spawn zone."""
    if float(np.mean(rgb)) < 5.0:
        return "insufficient rgb exposure"
    valid_depth = np.isfinite(depth_m) & (depth_m > cfg.min_depth_m) & (depth_m < cfg.max_depth_m)
    valid_depth_n = int(np.count_nonzero(valid_depth))
    if valid_depth_n < cfg.min_desk_pixels:
        return f"insufficient valid depth coverage: {valid_depth_n}"
    if not desk_fitted or desk_n < 200:
        return f"insufficient desk plane support: {desk_n}"
    if cfg.spawn_x_range_m is not None and cfg.spawn_y_range_m is not None:
        ys, xs = np.where(valid_depth)
        stride = max(1, int(math.sqrt(xs.size / 4000.0)))
        uv = np.column_stack([xs[::stride], ys[::stride]]).astype(np.float64)
        z = depth_m[ys[::stride], xs[::stride]].astype(np.float64)
        pts_base = deproject_pixels(uv, z, intr) @ t_base_cam[:3, :3].T + t_base_cam[:3, 3]
        in_roi = (
            (pts_base[:, 0] >= cfg.spawn_x_range_m[0])
            & (pts_base[:, 0] <= cfg.spawn_x_range_m[1])
            & (pts_base[:, 1] >= cfg.spawn_y_range_m[0])
            & (pts_base[:, 1] <= cfg.spawn_y_range_m[1])
        )
        if int(np.count_nonzero(in_roi)) < 50:
            return f"spawn ROI not observable: {int(np.count_nonzero(in_roi))} pts"
    return None


def _rectify_maps_key(intr: CameraIntrinsics) -> tuple[int, int, float, float, float, float, str, tuple[float, ...]]:
    return (
        intr.width,
        intr.height,
        round(intr.fx, 6),
        round(intr.fy, 6),
        round(intr.cx, 6),
        round(intr.cy, 6),
        intr.distortion_model,
        tuple(round(c, 9) for c in intr.coeffs),
    )


def _rectify_frame(
    rgb: NDArray[np.uint8],
    depth_m: NDArray[np.float32],
    intr: CameraIntrinsics,
    cache: dict[tuple[Any, ...], tuple[Any, CameraIntrinsics]],
) -> tuple[NDArray[np.uint8], NDArray[np.float32], CameraIntrinsics]:
    key = _rectify_maps_key(intr)
    entry = cache.get(key)
    if entry is None:
        fov_v = genesis_vfov_from_intrinsics(intr)
        pinhole_intr = genesis_pinhole_intrinsics(intr.width, intr.height, fov_v)
        maps = compute_rectify_maps(intr, pinhole_intr)
        entry = (maps, pinhole_intr)
        cache[key] = entry
    maps, pinhole_intr = entry
    rgb_r = rectify_rgb(rgb, maps)
    depth_r = rectify_depth(depth_m, maps)
    return rgb_r, depth_r, pinhole_intr


class TabletopCubePerceptor:
    """Detect a 30 mm red wooden cube and tabletop height from D435 RGB-D frames."""

    def __init__(self, config: CubePerceptionConfig | None = None) -> None:
        self.cfg = config or CubePerceptionConfig()
        self._rect_cache: dict[tuple[Any, ...], tuple[Any, CameraIntrinsics]] = {}

    def detect_single(
        self,
        rgb: NDArray[np.uint8],
        depth_m: NDArray[np.float32],
        intr: CameraIntrinsics,
        t_base_cam: FloatArray,
        *,
        rectify: bool = True,
    ) -> CubeDetection:
        if rectify:
            rgb_use, depth_use, intr_use = _rectify_frame(rgb, depth_m, intr, self._rect_cache)
        else:
            rgb_use, depth_use, intr_use = rgb, depth_m, intr

        scale_area = (intr_use.width * intr_use.height) / (848.0 * 480.0)
        min_area = int(round(self.cfg.min_cube_pixels_at_480 * scale_area))
        union_mask, candidates = _segment_red_candidates(rgb_use, self.cfg, min_area)
        z_desk, tilt_deg, desk_n, desk_fitted = _fit_desk_plane(
            rgb_use, depth_use, intr_use, t_base_cam, union_mask, self.cfg
        )
        if tilt_deg > self.cfg.max_desk_tilt_deg:
            return CubeDetection(
                valid=False,
                reason=f"desk plane tilt {tilt_deg:.2f} deg > {self.cfg.max_desk_tilt_deg:.2f} deg",
                z_desk_m=z_desk,
                desk_tilt_deg=tilt_deg,
                mask_area_px=candidates[0][1] if candidates else 0,
                desk_point_count=desk_n,
                rgb_rect=rgb_use,
                mask_rect=union_mask,
            )
        if not candidates:
            obs_err = _empty_observation_failure_reason(
                rgb_use, depth_use, intr_use, t_base_cam, desk_n, desk_fitted, self.cfg
            )
            return CubeDetection(
                valid=False,
                reason=obs_err if obs_err is not None else "no red cube candidate found",
                z_desk_m=z_desk,
                desk_tilt_deg=tilt_deg,
                desk_point_count=desk_n,
                rgb_rect=rgb_use,
                mask_rect=union_mask,
            )

        outside_roi_count = 0
        first_rejection: CubeDetection | None = None
        for red_mask, area in candidates:
            yc, xc = np.where(
                red_mask
                & np.isfinite(depth_use)
                & (depth_use > self.cfg.min_depth_m)
                & (depth_use < self.cfg.max_depth_m)
            )
            if xc.size < 40:
                rej = CubeDetection(
                    valid=False,
                    reason=f"insufficient valid cube depths: {xc.size}",
                    z_desk_m=z_desk,
                    desk_tilt_deg=tilt_deg,
                    mask_area_px=area,
                    desk_point_count=desk_n,
                    rgb_rect=rgb_use,
                    mask_rect=union_mask,
                )
                if first_rejection is None:
                    first_rejection = rej
                continue
            pts_c_cam = deproject_pixels(np.column_stack([xc, yc]).astype(np.float64), depth_use[yc, xc], intr_use)
            pts_c_base = pts_c_cam @ t_base_cam[:3, :3].T + t_base_cam[:3, 3]
            mx = float(np.median(pts_c_base[:, 0]))
            my = float(np.median(pts_c_base[:, 1]))
            in_x = self.cfg.spawn_x_range_m is None or self.cfg.spawn_x_range_m[0] <= mx <= self.cfg.spawn_x_range_m[1]
            in_y = self.cfg.spawn_y_range_m is None or self.cfg.spawn_y_range_m[0] <= my <= self.cfg.spawn_y_range_m[1]
            if not (in_x and in_y):
                outside_roi_count += 1
                continue

            # Mild erosion stabilizes z_top against mixed background boundary depths.
            eroded = cv2.erode(red_mask.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
            ye, xe = np.where(
                eroded
                & np.isfinite(depth_use)
                & (depth_use > self.cfg.min_depth_m)
                & (depth_use < self.cfg.max_depth_m)
            )
            if xe.size < 40:
                rej = CubeDetection(
                    valid=False,
                    reason=f"insufficient valid eroded cube depths: {xe.size}",
                    z_desk_m=z_desk,
                    desk_tilt_deg=tilt_deg,
                    mask_area_px=area,
                    desk_point_count=desk_n,
                    rgb_rect=rgb_use,
                    mask_rect=union_mask,
                )
                if first_rejection is None:
                    first_rejection = rej
                continue
            pts_e_cam = deproject_pixels(np.column_stack([xe, ye]).astype(np.float64), depth_use[ye, xe], intr_use)
            pts_e_base = pts_e_cam @ t_base_cam[:3, :3].T + t_base_cam[:3, 3]
            z_hi = float(np.percentile(pts_e_base[:, 2], 78))
            top_e = pts_e_base[:, 2] >= (z_hi - self.cfg.top_band_m)
            z_top = float(np.median(pts_e_base[top_e, 2])) if int(top_e.sum()) >= 25 else z_hi
            cube_height_m = z_top - z_desk
            if not (self.cfg.height_range_m[0] <= cube_height_m <= self.cfg.height_range_m[1]):
                rej = CubeDetection(
                    valid=False,
                    reason=(
                        f"cube height {cube_height_m * 1000:.2f} mm outside "
                        f"[{self.cfg.height_range_m[0] * 1000:.1f}, {self.cfg.height_range_m[1] * 1000:.1f}] mm"
                    ),
                    cube_top_z_m=z_top,
                    cube_height_m=cube_height_m,
                    z_desk_m=z_desk,
                    desk_tilt_deg=tilt_deg,
                    mask_area_px=area,
                    desk_point_count=desk_n,
                    rgb_rect=rgb_use,
                    mask_rect=union_mask,
                )
                if first_rejection is None:
                    first_rejection = rej
                continue

            # Use un-eroded cube mask restricted to top-face Z band for unbiased XY center & yaw.
            top_sel = (pts_c_base[:, 2] >= z_top - self.cfg.top_band_m) & (pts_c_base[:, 2] <= z_top + 0.006)
            top_pts_base = pts_c_base[top_sel]
            if top_pts_base.shape[0] < 50:
                rej = CubeDetection(
                    valid=False,
                    reason=f"insufficient top-face points: {top_pts_base.shape[0]}",
                    cube_top_z_m=z_top,
                    cube_height_m=cube_height_m,
                    z_desk_m=z_desk,
                    desk_tilt_deg=tilt_deg,
                    mask_area_px=area,
                    top_point_count=int(top_pts_base.shape[0]),
                    desk_point_count=desk_n,
                    rgb_rect=rgb_use,
                    mask_rect=union_mask,
                )
                if first_rejection is None:
                    first_rejection = rej
                continue

            xy = top_pts_base[:, :2].astype(np.float32)
            hull = cv2.convexHull(xy)
            (cx, cy), (side_a, side_b), raw_angle_deg = cv2.minAreaRect(hull)
            side_a_mm, side_b_mm = float(side_a) * 1000.0, float(side_b) * 1000.0
            s_min, s_max = sorted((side_a_mm, side_b_mm))
            if not (
                self.cfg.side_range_m[0] * 1000.0 <= s_min <= self.cfg.side_range_m[1] * 1000.0
                and self.cfg.side_range_m[0] * 1000.0 <= s_max <= self.cfg.side_range_m[1] * 1000.0
                and (s_max / max(s_min, 1e-6)) <= self.cfg.max_aspect_ratio
            ):
                rej = CubeDetection(
                    valid=False,
                    reason=f"top-face size ({side_a_mm:.1f}, {side_b_mm:.1f}) mm failed square check",
                    cube_top_z_m=z_top,
                    cube_height_m=cube_height_m,
                    rect_sides_mm=(side_a_mm, side_b_mm),
                    z_desk_m=z_desk,
                    desk_tilt_deg=tilt_deg,
                    mask_area_px=area,
                    top_point_count=int(top_pts_base.shape[0]),
                    desk_point_count=desk_n,
                    rgb_rect=rgb_use,
                    mask_rect=union_mask,
                )
                if first_rejection is None:
                    first_rejection = rej
                continue

            # Re-verify the unbiased top-face center (cx, cy) against the spawn ROI so
            # side-face-biased pixel medians near the boundary cannot slip out-of-zone poses through.
            in_x_top = (
                self.cfg.spawn_x_range_m is None
                or self.cfg.spawn_x_range_m[0] <= float(cx) <= self.cfg.spawn_x_range_m[1]
            )
            in_y_top = (
                self.cfg.spawn_y_range_m is None
                or self.cfg.spawn_y_range_m[0] <= float(cy) <= self.cfg.spawn_y_range_m[1]
            )
            if not (in_x_top and in_y_top):
                outside_roi_count += 1
                continue

            # OpenCV minAreaRect angle is in [-90, 0] or (0, 90]; wrap to [-45, +45) by square symmetry.
            yaw_deg = (float(raw_angle_deg) + 45.0) % 90.0 - 45.0
            box_xy = cv2.boxPoints(((cx, cy), (side_a, side_b), raw_angle_deg)).astype(np.float64)
            corners_base = np.column_stack([box_xy, np.full(4, z_top, dtype=np.float64)])
            t_cb = np.linalg.inv(t_base_cam)
            corners_cam = corners_base @ t_cb[:3, :3].T + t_cb[:3, 3]
            corners_uv = project_points(corners_cam, intr_use)
            cube_center_z = z_desk + self.cfg.expected_cube_size_m * 0.5
            return CubeDetection(
                valid=True,
                reason="ok",
                cube_center_base_m=(float(cx), float(cy), float(cube_center_z)),
                cube_top_z_m=z_top,
                cube_height_m=cube_height_m,
                cube_yaw_deg=yaw_deg,
                rect_sides_mm=(side_a_mm, side_b_mm),
                z_desk_m=z_desk,
                desk_tilt_deg=tilt_deg,
                mask_area_px=area,
                top_point_count=int(top_pts_base.shape[0]),
                desk_point_count=desk_n,
                rect_corners_base_m=corners_base,
                rect_corners_uv=corners_uv,
                rgb_rect=rgb_use,
                mask_rect=red_mask,
            )

        if outside_roi_count == len(candidates):
            obs_err = _empty_observation_failure_reason(
                rgb_use, depth_use, intr_use, t_base_cam, desk_n, desk_fitted, self.cfg
            )
            return CubeDetection(
                valid=False,
                reason=obs_err if obs_err is not None else "no red cube in spawn ROI",
                z_desk_m=z_desk,
                desk_tilt_deg=tilt_deg,
                mask_area_px=candidates[0][1],
                desk_point_count=desk_n,
                rgb_rect=rgb_use,
                mask_rect=union_mask,
            )
        assert first_rejection is not None
        return first_rejection

    def capture_and_detect(
        self,
        cam: Any,
        t_base_cam: FloatArray,
        *,
        warmup: int = 8,
        samples: int = 5,
    ) -> tuple[CubeDetection, NDArray[np.uint8], NDArray[np.float32], CameraIntrinsics]:
        flush_fn = getattr(cam, "flush_frames", None)
        if callable(flush_fn):
            flush_fn()
        for _ in range(warmup):
            cam.read_frame(align_to_color=True)
        depths: list[NDArray[np.float32]] = []
        rgb_last: NDArray[np.uint8] | None = None
        intr_last: CameraIntrinsics | None = None
        for _ in range(samples):
            frame = cam.read_frame(align_to_color=True)
            rgb_last = frame.rgb
            intr_last = frame.color_intrinsics
            assert frame.aligned_depth_m is not None
            d = frame.aligned_depth_m.astype(np.float32).copy()
            d[(d <= 0.05) | (d >= 2.5)] = np.nan
            depths.append(d)
        assert rgb_last is not None and intr_last is not None
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med_depth = np.nanmedian(np.stack(depths, axis=0), axis=0).astype(np.float32)
        det = self.detect_single(rgb_last, med_depth, intr_last, t_base_cam, rectify=True)
        return det, rgb_last, med_depth, intr_last


def _intrinsics_from_npz(data: Any) -> CameraIntrinsics:
    return CameraIntrinsics(
        width=int(data["intr_width"]),
        height=int(data["intr_height"]),
        fx=float(data["intr_fx"]),
        fy=float(data["intr_fy"]),
        cx=float(data["intr_cx"]),
        cy=float(data["intr_cy"]),
        distortion_model=str(data["intr_model"]),
        coeffs=tuple(float(v) for v in np.asarray(data["intr_coeffs"], dtype=np.float64).ravel()),
    )


def _draw_detection_overlay(det: CubeDetection, title: str) -> NDArray[np.uint8]:
    assert det.rgb_rect is not None
    img = det.rgb_rect.copy()
    if det.mask_rect is not None:
        contours, _ = cv2.findContours(det.mask_rect.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, contours, -1, (0, 255, 80), 1)
    if det.valid and det.rect_corners_uv is not None:
        pts = np.round(det.rect_corners_uv).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], isClosed=True, color=(255, 255, 0), thickness=2)
        c = det.rect_corners_uv.mean(axis=0)
        mid01 = 0.5 * (det.rect_corners_uv[0] + det.rect_corners_uv[1])
        cv2.arrowedLine(
            img,
            (int(round(c[0])), int(round(c[1]))),
            (int(round(mid01[0])), int(round(mid01[1]))),
            (0, 220, 255),
            2,
            tipLength=0.25,
        )
    cv2.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), thickness=-1)
    cv2.putText(img, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def replay_directory(
    replay_dir: Path,
    out_dir: Path,
    *,
    calib_yaml: Path | None = None,
) -> dict[str, Any]:
    capture_meta = json.loads((replay_dir / "capture_meta.json").read_text(encoding="utf-8"))
    cam_spec = get_camera_spec(str(capture_meta.get("camera_model", DEFAULT_CAMERA)))
    urdf_path = Path(capture_meta.get("urdf_path", ""))
    if not urdf_path.is_file():
        urdf_path = compose_calibrated_urdf(capture_meta.get("sn") or DEFAULT_EXPECTED_SN, camera=cam_spec.name)
    t_link6_cam, _ = resolve_wrist_camera_extrinsic(urdf_path, calib_yaml, camera=cam_spec.name)

    from examples.rl.sim2real_pick_place.box_geometry import build_collision_backend, flange_pose_matrix

    backend = build_collision_backend(urdf_path, include_box=False)
    perceptor = TabletopCubePerceptor(
        CubePerceptionConfig(
            desk_z_prior_m=cam_spec.desk_z_nominal_m if cam_spec.desk_z_nominal_m is not None else DEFAULT_DESK_Z_M,
            red_sat_min=cam_spec.red_sat_min,
            ransac_thresh_m=cam_spec.ransac_thresh_m,
            min_depth_m=cam_spec.min_depth_m,
        )
    )
    captures = capture_meta["captures"]
    records: list[dict[str, Any]] = []
    tiles: list[NDArray[np.uint8]] = []

    for cap in captures:
        name = str(cap["name"])
        npz_path = replay_dir / "captures" / f"{name}.npz"
        with np.load(npz_path, allow_pickle=False) as d:
            rgb = np.asarray(d["rgb"], dtype=np.uint8)
            depth = np.asarray(d["depth_m"], dtype=np.float32)
            intr = _intrinsics_from_npz(d)
        q_rad = np.radians(np.asarray(cap["q_actual_deg"], dtype=np.float64))
        t_base_cam = flange_pose_matrix(backend, q_rad) @ t_link6_cam
        det = perceptor.detect_single(rgb, depth, intr, t_base_cam, rectify=True)
        rec = {"name": name, **det.to_summary_dict()}
        records.append(rec)
        if det.rgb_rect is not None:
            if det.valid:
                assert det.cube_center_base_m is not None and det.cube_height_m is not None
                assert det.cube_yaw_deg is not None and det.z_desk_m is not None
                title = (
                    f"{name} h={det.cube_height_m * 1000:.1f}mm "
                    f"xy=({det.cube_center_base_m[0] * 1000:.1f},{det.cube_center_base_m[1] * 1000:.1f}) "
                    f"yaw={det.cube_yaw_deg:+.1f}d desk={det.z_desk_m * 1000:.2f}mm"
                )
            else:
                title = f"{name} INVALID: {det.reason}"
            tile = _draw_detection_overlay(det, title)
            tiles.append(cv2.resize(tile, (424, 240), interpolation=cv2.INTER_AREA))

    valid_recs = [r for r in records if r["valid"]]
    centers = (
        np.asarray([r["cube_center_base_mm"] for r in valid_recs], dtype=np.float64) if valid_recs else np.empty((0, 3))
    )
    heights = np.asarray([r["cube_height_mm"] for r in valid_recs], dtype=np.float64) if valid_recs else np.empty(0)
    desks = np.asarray([r["z_desk_mm"] for r in valid_recs], dtype=np.float64) if valid_recs else np.empty(0)
    yaws = np.asarray([r["cube_yaw_deg"] for r in valid_recs], dtype=np.float64) if valid_recs else np.empty(0)
    yaw_diffs = (yaws - float(np.median(yaws)) + 45.0) % 90.0 - 45.0 if yaws.size else np.empty(0)

    summary = {
        "replay_dir": str(replay_dir),
        "mode": "calib" if calib_yaml is not None else "stage1_cad",
        "total_frames": len(records),
        "valid_frames": len(valid_recs),
        "cube_xy_std_mm": [round(float(v), 2) for v in np.std(centers[:, :2], axis=0)] if centers.size else [],
        "cube_3d_std_norm_mm": round(float(np.linalg.norm(np.std(centers, axis=0))), 2) if centers.size else None,
        "cube_height_mean_mm": round(float(heights.mean()), 2) if heights.size else None,
        "cube_height_min_max_mm": [round(float(heights.min()), 2), round(float(heights.max()), 2)]
        if heights.size
        else [],
        "z_desk_mean_mm": round(float(desks.mean()), 2) if desks.size else None,
        "z_desk_std_mm": round(float(desks.std()), 2) if desks.size else None,
        "yaw_median_deg": round(float(np.median(yaws)), 2) if yaws.size else None,
        "yaw_std_mod90_deg": round(float(np.std(yaw_diffs)), 2) if yaw_diffs.size else None,
        "frames": records,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    if tiles:
        cols = 4
        rows = math.ceil(len(tiles) / cols)
        blank = np.zeros_like(tiles[0])
        grid_rows = []
        for r in range(rows):
            row_items = tiles[r * cols : (r + 1) * cols]
            while len(row_items) < cols:
                row_items.append(blank)
            grid_rows.append(np.concatenate(row_items, axis=1))
        Image.fromarray(np.concatenate(grid_rows, axis=0)).save(out_dir / "perception_replay_grid.png")
    (out_dir / "perception_replay_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay-dir",
        type=Path,
        default=Path("dev/cameras/fov_alignment/results/live_xarm6_d435"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
    )
    parser.add_argument("--calib", type=Path, default=None)
    args = parser.parse_args()
    summary = replay_directory(args.replay_dir, args.out_dir, calib_yaml=args.calib)
    print(json.dumps({k: v for k, v in summary.items() if k != "frames"}, indent=2))
    for r in summary["frames"]:
        print(
            f"  {r['name']:20s} valid={str(r['valid']):5s} h={r['cube_height_mm']}mm "
            f"xy={r['cube_center_base_mm'][:2] if r['cube_center_base_mm'] else None} "
            f"yaw={r['cube_yaw_deg']}deg sides={r['rect_sides_mm']} desk={r['z_desk_mm']}mm reason={r['reason']}"
        )


if __name__ == "__main__":
    main()
