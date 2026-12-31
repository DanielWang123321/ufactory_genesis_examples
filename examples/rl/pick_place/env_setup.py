"""Task paths and rendering settings for the pick_place RL example."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ufactory.training.env_protocol import SUPPORTED_FRAMEWORKS
from ufactory.training.env_setup import (
    check_rsl_rl_installed as require_training_runtime,
)
from ufactory.training.env_setup import (
    check_sb3_installed as require_training_sb3_runtime,
)
from ufactory.training.env_setup import (
    patch_pyglet_screen as patch_pyglet_screen,
)
from ufactory.training.env_setup import (
    require_checkpoint as require_training_checkpoint,
)
from ufactory.training.env_setup import (
    setup_training_env as configure_training_runtime,
)

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TRAIN_CONFIG = Path(__file__).with_name("train_config.yaml")
OUTPUT_ROOT = ROOT / "outputs" / "rl" / "pick_place"
CACHE_ROOT = ROOT / ".cache" / "rl" / "pick_place"
PICK_PLACE_FRAMEWORKS: tuple[str, str] = SUPPORTED_FRAMEWORKS


def setup_training_env(cache_root: Path | None = None, *, viewer: bool = False) -> None:
    configure_training_runtime(
        Path(cache_root or os.environ.get("PICK_PLACE_CACHE_DIR", CACHE_ROOT)),
        project_root=ROOT,
        viewer=viewer,
    )


def check_rsl_rl_installed() -> None:
    require_training_runtime("pick-place PPO")


def check_sb3_installed() -> None:
    require_training_sb3_runtime("pick-place PPO")


def require_backend(gs: Any, requested: str) -> None:
    if requested == "gpu" and not str(gs.device).startswith("cuda"):
        gs.destroy()
        raise RuntimeError("GPU was requested but Genesis fell back to CPU; use --backend cpu explicitly")


def require_checkpoint(path: Path) -> Path:
    return require_training_checkpoint(
        path,
        train_command="python -m examples.rl.pick_place.train -e pick_place_e2e_s1",
        output_root="outputs/rl/pick_place",
    )
