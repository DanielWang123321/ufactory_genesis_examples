# Changelog

## 0.0.1.dev0

- Initial standalone repository split out from [`xArm-Developer/ufactory_genesis`](https://github.com/xArm-Developer/ufactory_genesis).
- Migrated `examples/rl/reach/` and `examples/rl/pick_place/` along with their unit, smoke, and GPU tests (`tests/rl/reach/`, `tests/rl/pick_place/`).
- Added `examples/rl/sim2real_pick_place/` (xArm6 + Gripper G2 + RealSense D435 force-free Asymmetric PPO Sim2Real box pick-and-place, Stage A deterministic baseline, staged hardware runner, and benchmark summaries).
- Removed hard-coded robot IP, serial numbers, and local calibration YAML paths from `sim2real_pick_place`; `--ip` and `--expected-sn` (for motion modes) are now explicit CLI arguments, with optional `--kinematics-yaml`.
- Updated `reach` and `pick_place` provenance collectors to resolve `ufactory` sources from the installed package and runtime YAMLs via `discover_asset_store()`.
- Pinned `[rl]` dependency to `rsl-rl-lib>=5.5.0,<6` (drops the hard `torchvision` requirement while capping below unverified `6.x`).
- Added docs/privacy consistency checks (`tests/quality/test_docs_consistency.py`) and GitHub Actions CI (`.github/workflows/ci.yml`).

### Refactored

- Absorbed all RL task-specific modules from `ufactory-genesis` (`ufactory.training` now keeps only the task-agnostic framework layer):
  - Added `examples/rl/pick_place/config.py` (constants, runtime override validation, `build_pick_place_task_configs`, `PICK_PLACE_RUNTIME_ENV_CONTRACT_KEYS`, `validate_pick_place_checkpoint_contract`) and moved `action_penalty` into `examples/rl/pick_place/metrics.py`.
  - Added `examples/rl/reach/{config,evaluation,logic}.py` (constants, `build_reach_task_configs`, `REACH_RUNTIME_ENV_CONTRACT_KEYS`, `validate_reach_checkpoint_contract`, fixed-target evaluation, and Genesis-free reach math).
  - Updated all `reach` / `pick_place` entries and tests to pass explicit `runtime_env_keys` and `task_validator` callbacks into `ufactory.training.validate_checkpoint_artifacts` / `validate_and_load_{rsl,sb3}_checkpoint`.
  - Migrated `tests/rl/pick_place/test_pick_place_config.py` and `tests/rl/reach/test_reach_config_and_logic.py`.
- Added dual-version compatibility for `rsl-rl-lib>=5.5.0,<7` (validated on `5.5.2` and `6.1.0`, including strict loading of 5.x checkpoints): updated `sim2real_pick_place/rl/train.py` `_hooked_log` to read `stats_dict["Optimizer/learning_rate"]` / `stats_dict["Model/mean_policy_std"]` on `6.x`.
