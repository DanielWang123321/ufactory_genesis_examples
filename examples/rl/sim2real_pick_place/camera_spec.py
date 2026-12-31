"""Camera optical and perception presets for ``sim2real_pick_place``.

Strictly Genesis-free, Torch-free, and dependency-minimal so ``rl_runner.py``,
``deterministic_pick_place.py``, and offline planning/RL modules share one
source of truth across Intel RealSense D435 and Orbbec Gemini 305.
"""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_CAMERA = "d435"
SUPPORTED_CAMERAS: tuple[str, ...] = ("d435", "gemini_305")
DEFAULT_CAMERA_RES: tuple[int, int] = (848, 480)


@dataclass(frozen=True)
class Sim2RealCameraSpec:
    """Nominal hardware, optical, and tabletop-perception defaults for one wrist camera."""

    name: str
    display_name: str
    reference_stream: str
    urdf_optical_frame: str
    streams: tuple[str, ...]
    default_res: tuple[int, int]
    mass_kg: float
    red_sat_min: int
    ransac_thresh_m: float
    min_depth_m: float
    scan_warmup_frames: int = 6
    scan_flange_pos_m: tuple[float, float, float] = (0.320, 0.000, 0.420)
    # Optional nominal tabletop Z override (m); None keeps checkpoint / DEFAULT_DESK_Z_M.
    desk_z_nominal_m: float | None = None


D435_CAMERA_SPEC = Sim2RealCameraSpec(
    name="d435",
    display_name="Intel RealSense D435",
    reference_stream="color",
    urdf_optical_frame="d435_color_optical_frame",
    streams=("color", "depth", "infra2"),
    default_res=DEFAULT_CAMERA_RES,
    mass_kg=0.075,
    red_sat_min=130,
    ransac_thresh_m=0.003,
    min_depth_m=0.14,
    scan_warmup_frames=6,
    scan_flange_pos_m=(0.320, 0.000, 0.420),
    desk_z_nominal_m=None,
)

GEMINI_305_CAMERA_SPEC = Sim2RealCameraSpec(
    name="gemini_305",
    display_name="Orbbec Gemini 305",
    reference_stream="left",
    urdf_optical_frame="gemini_305_left_optical_frame",
    streams=("left", "right"),
    default_res=DEFAULT_CAMERA_RES,
    mass_kg=0.068,
    red_sat_min=95,
    ransac_thresh_m=0.006,
    min_depth_m=0.08,
    # Skip Gemini 305 ISP auto-exposure overshoot (~f=12..16 under cold strat=0) before red-hue segmentation.
    scan_warmup_frames=28,
    # Wide 92.2x60.9 deg FOV + 18 mm passive-stereo baseline sweet spot (~310 mm above tabletop).
    scan_flange_pos_m=(0.300, 0.000, 0.325),
    # True physical tabletop datum (-8.00 mm under the 8.00 mm mounting plate); avoids D435's -6.10 mm bias.
    desk_z_nominal_m=-0.0080,
)

_CAMERA_SPECS: dict[str, Sim2RealCameraSpec] = {
    "d435": D435_CAMERA_SPEC,
    "gemini_305": GEMINI_305_CAMERA_SPEC,
}

_CAMERA_ALIASES: dict[str, str] = {
    "d435": "d435",
    "d435i": "d435",
    "realsense_d435": "d435",
    "realsense_d435i": "d435",
    "gemini_305": "gemini_305",
    "gemini305": "gemini_305",
    "orbbec_gemini_305": "gemini_305",
}


def get_camera_spec(camera: str = DEFAULT_CAMERA) -> Sim2RealCameraSpec:
    """Resolve Sim2Real camera spec for ``d435`` or ``gemini_305`` (accepts common aliases)."""
    key = str(camera).strip().lower().replace("-", "_").replace(" ", "_")
    canonical = _CAMERA_ALIASES.get(key)
    if canonical is None:
        raise ValueError(f"unsupported camera {camera!r}; expected one of {SUPPORTED_CAMERAS}")
    return _CAMERA_SPECS[canonical]


def parse_camera_res(
    raw: str | tuple[int, int] | None,
    *,
    camera: str = DEFAULT_CAMERA,
) -> tuple[int, int]:
    """Parse ``'WxH'`` camera resolution text or validate an ``(int, int)`` tuple."""
    if raw is None:
        return get_camera_spec(camera).default_res
    if isinstance(raw, tuple):
        if len(raw) != 2:
            raise ValueError(f"camera resolution must have length 2, got {raw!r}")
        w, h = int(raw[0]), int(raw[1])
    else:
        text = str(raw).strip().lower()
        parts = text.split("x", maxsplit=1)
        if len(parts) != 2:
            raise ValueError(f"camera resolution must be formatted as WxH (e.g. 848x480), got {raw!r}")
        try:
            w, h = int(parts[0]), int(parts[1])
        except ValueError as exc:
            raise ValueError(f"camera resolution must contain positive integers, got {raw!r}") from exc
    if w <= 0 or h <= 0:
        raise ValueError(f"camera resolution dimensions must be positive, got ({w}, {h})")
    return (w, h)
