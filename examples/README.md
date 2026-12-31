# Examples overview

[中文](README_zh.md)

## Prerequisites

1. Pre-install `torch>=2.8` matching your platform (Python 3.14 requires `>=2.9`; Apple Metal requires `>=2.12`).
2. Install this repository from the repository root with `pip install -e ".[rl]"` (automatically installs `ufactory-genesis>=0.4.1` from PyPI; add `[rl,real]` for Sim2Real hardware / RealSense D435 capture).
3. **Runtime cache directories**: `examples.rl.reach.env_setup` and `examples.rl.pick_place.env_setup` call `ufactory.training.env_setup.setup_training_env`, defaulting to repo-local `.cache/rl/reach` and `.cache/rl/pick_place` (overridable via `REACH_CACHE_DIR` / `PICK_PLACE_CACHE_DIR` inside the repository root). It **overwrites (`override=True`) 8 cache variables** (`XDG_CACHE_HOME`, `NUMBA_CACHE_DIR`, `GS_CACHE_FILE_PATH`, `QD_OFFLINE_CACHE_FILE_PATH`, `CUDA_CACHE_PATH`, `__GL_SHADER_DISK_CACHE_PATH`, `TORCH_HOME`, `MPLCONFIGDIR`) and sets `PYTHONDONTWRITEBYTECODE=1`, so pre-set shell cache exports do not override RL entries.
4. **No supported GPU / backend selection**: `reach` and `pick_place` support explicit `--backend cpu` (no silent fallback from `gpu`); full-scale RL training still recommends Linux + NVIDIA GPU.

## Directories

| Directory | Purpose |
|---|---|
| `rl/` | Bare-arm Reach, tabletop Pick & Place, and Sim2Real box packing (`xArm6` + `Gripper G2` / `Robotiq 2F-85` + `D435`); see [RL index](rl/README.md) |
| `simulation/` | Task-level Genesis workstation simulations (Bio Gripper G2 SBS 96-well microplate pick-and-place); see [simulation index](simulation/README.md) |

For robot visualization, kinematics checks, and trajectory-controlled simulation examples, see [`ufactory_genesis`](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/README.md).
