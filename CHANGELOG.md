# Changelog

## 0.0.1.dev0

- Initial standalone repository split out from [`xArm-Developer/ufactory_genesis`](https://github.com/xArm-Developer/ufactory_genesis).
- Migrated `examples/rl/reach/` and `examples/rl/pick_place/` along with their unit, smoke, and GPU tests (`tests/rl/reach/`, `tests/rl/pick_place/`).
- Added `examples/rl/sim2real_pick_place/` (xArm6 + Gripper G2 + RealSense D435 force-free Asymmetric PPO Sim2Real box pick-and-place, Stage A deterministic baseline, staged hardware runner, and benchmark summaries).
- Removed hard-coded robot IP, serial numbers, and local calibration YAML paths from `sim2real_pick_place`; `--ip` and `--expected-sn` (for motion modes) are now explicit CLI arguments, with optional `--kinematics-yaml`.
- Updated `reach` and `pick_place` provenance collectors to resolve `ufactory` sources from the installed package and runtime YAMLs via `discover_asset_store()`.
- Pinned `[rl]` dependency to `rsl-rl-lib>=5.5.0,<6` (drops the hard `torchvision` requirement while capping below unverified `6.x`).
- Added docs/privacy consistency checks (`tests/quality/test_docs_consistency.py`) and GitHub Actions CI (`.github/workflows/ci.yml`).
