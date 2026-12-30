# Changelog

## [Unreleased]

### Changed

- **Breaking (Terminology Cleanup — Align `AssetLocator` / `CheckpointMeta` / `capture_meta.json` with `ufactory-genesis`):** Updated `reach`, `pick_place`, and `sim2real_pick_place` to use `discover_asset_locator()`, `CheckpointMeta`, `write_checkpoint_meta()`, and sidecar suffix `*.checkpoint_meta.json` (renaming `sim2real_pick_place/rl/checkpoint.py` helpers to `meta_path_for()`, `write_sim2real_checkpoint_meta()`, `validate_sim2real_checkpoint_meta()`, and `require_meta`, and renaming offline D435 replay capture metadata in `perception.py` to `capture_meta.json`).

## [0.1.1] — 2026-12-25

### Added

- Added zero-shot **Robotiq 2F-85** support (`--gripper robotiq_2f_85`) across `examples/rl/sim2real_pick_place/` (`gripper_profile.py`, `box_geometry.py`, `rl/{env,train,evaluate,audit_policy}.py`, `viz/genesis_closed_loop.py`, `deterministic_pick_place.py`, and `rl_runner.py`), enabling direct reuse of existing Gripper G2 policies without retraining (`254/256 = 99.22%` Full-DR sim blind eval, `0/16` MuJoCo audit collisions, and `20/20 = 100%` physical boxed real-robot runs on xArm6).
- Added `--apply-controller-params`, `--collision-sensitivity`, `--gripper-speed-pct`, `--gripper-force-pct`, and `--robotiq-gpo-open/closed` controls to `rl_runner.py`, along with full-stroke `[0, 85 mm]` activation preflight, default `15%` low-force grasping, transient `gFLT=0x09` reread recovery, and dedicated Robotiq unit/env contract tests.

### Fixed

- Re-verified the unbiased top-face center `(cx, cy)` against `spawn_x_range_m` / `spawn_y_range_m` in `perception.py` and checked spawn-zone bounds inside `_wait_for_live_cube`, so out-of-FOV or out-of-zone cubes prompt and wait on the current trial instead of burning/skipping trials as `plan_rejected`.

## [0.1.0] — 2026-12-25

- Initial standalone repository split out from [`xArm-Developer/ufactory_genesis`](https://github.com/xArm-Developer/ufactory_genesis).
- Migrated `examples/rl/reach/` and `examples/rl/pick_place/` along with their unit, smoke, and GPU tests (`tests/rl/reach/`, `tests/rl/pick_place/`).
- Added `examples/rl/sim2real_pick_place/` (xArm6 + Gripper G2 + RealSense D435 force-free Asymmetric PPO Sim2Real box pick-and-place, Stage A deterministic baseline, staged hardware runner, and benchmark summaries).
- Removed hard-coded robot IP, serial numbers, and local calibration YAML paths from `sim2real_pick_place`; `--ip` and `--expected-sn` (for motion modes) are now explicit CLI arguments, with optional `--kinematics-yaml`.
- Updated `reach` and `pick_place` provenance collectors to resolve `ufactory` sources from the installed package and runtime YAMLs via `discover_asset_store()`.
- Set `[rl]` dependency to `rsl-rl-lib>=5.5.0,<7` (drops the hard `torchvision` requirement; validated on `5.5.2` and `6.1.0`, including strict loading of 5.x checkpoints).
- Added docs/privacy consistency checks (`tests/quality/test_docs_consistency.py`) and GitHub Actions CI (`.github/workflows/ci.yml`).

### Refactored

- Absorbed all RL task-specific modules from `ufactory-genesis` (`ufactory.training` now keeps only the task-agnostic framework layer):
  - Added `examples/rl/pick_place/config.py` (constants, runtime override validation, `build_pick_place_task_configs`, `PICK_PLACE_RUNTIME_ENV_CONTRACT_KEYS`, `validate_pick_place_checkpoint_contract`) and moved `action_penalty` into `examples/rl/pick_place/metrics.py`.
  - Added `examples/rl/reach/{config,evaluation,logic}.py` (constants, `build_reach_task_configs`, `REACH_RUNTIME_ENV_CONTRACT_KEYS`, `validate_reach_checkpoint_contract`, fixed-target evaluation, and Genesis-free reach math).
  - Updated all `reach` / `pick_place` entries and tests to pass explicit `runtime_env_keys` and `task_validator` callbacks into `ufactory.training.validate_checkpoint_artifacts` / `validate_and_load_{rsl,sb3}_checkpoint`.
  - Migrated `tests/rl/pick_place/test_pick_place_config.py` and `tests/rl/reach/test_reach_config_and_logic.py`.
- Updated `sim2real_pick_place/rl/train.py` `_hooked_log` to read `stats_dict["Optimizer/learning_rate"]` / `stats_dict["Model/mean_policy_std"]` on `rsl-rl-lib` `6.x`.
- Simplified `sim2real_pick_place` and `reach` onto library-native APIs and removed the direct `trimesh` dependency from `pyproject.toml`: `box_geometry.py` now reads `G2_LINKAGE_GEOMETRY.{base_joint_z_m,pad_tip_z_m}` and `compute_link_to_frame_transform` (zero `trimesh` / raw XML parsing) and aliases `SegmentPreflight = CartesianPreflightResult`; `deterministic_pick_place.py` reuses a single MuJoCo backend with `gripper_drives` overrides instead of compiling 3 backends per trial; `rl/env.py` uses Genesis `robot.get_dofs_limit`, `gripper_dof_multipliers`, and `linkage_pad_gap_m` (dropping duplicate aspect-ratio reset and write-only DR buffers); `rl_runner.py` and `genesis_closed_loop.py` reuse `ufactory.kinematics.orientation.{wrap_angle_deg,quat_wxyz_to_rotation}`; and `realtime_viewer.py` drops pre-1.5.1 `viewer_flags["save_directory"]`.

### Fixed

- Hardened `sim2real_pick_place` hardware runners against SN-mismatch stop commands, unchecked G2/joint-state return codes, NaN IK residuals, unvalidated servo substeps, empty-grasp `lift->scan` gaps, oversized blend radii, and unbound camera calibrations; guard rejections now halt immediately with `set_state(4)` and exit non-zero without auto-opening, retreating, or continuing to the next trial.
- Tightened `rl_runner.py` success metrics (`grasp_evidenced`, `release_evidenced`, `is_spawn_zone_cleared`, live-only `gate_20_95`) and documented proxy-only in-box verification limits.
- Fixed fixed-quota unbiased episode collection in `evaluate.py` / `audit_policy.py` using post-step/pre-reset `extras["step_state"]`, bound manifest checks strictly to the loaded config in `checkpoint.py`, fixed final checkpoint saving and fresh `training_metrics.jsonl` reset on reused output directories in `sim2real_pick_place/rl/train.py`, and recorded custom `--recipe` + runtime YAML sources in `pick_place/train.py` provenance.
- Simplified `sim2real_pick_place` collision and gripper handling: removed `box_xy_margin_m` box inflation in favor of real physical box walls checked against dynamic current/target G2 gripper gaps; unified `rl_runner.py` clearance guard to a single validated `--min-clearance-mm` (default `3.0 mm`, rejecting `NaN`/negative inputs); replaced manual 25 ms G2 polling and private `_arm` wrappers with SDK `wait=True` and public `get_gripper_status()`; tightened caught-state command suppression to `<= g_mm + 2 mm` across carry/box approach and filtered wide-open false `CAUGHT` before policy observation.
- Hardened `sim2real_pick_place` execution and auditing: holding or unconfirmed-release timeouts (`caught_hw`, live `g2 < 55 mm`, or G2 read error) now halt immediately with `set_state(4)` and exit non-zero without opening or retreating; `release_evidenced` now requires carrying into the box above `rim_z` before transitioning to open; unified finite IK validation via `validate_ik_solution()`; `--mode dry-run` now fails closed when `cube_valid` is `False`; aligned `SPAWN_X_RANGE_M` / `SPAWN_Y_RANGE_M` across perception, prompts, runners, and training (`[275,505] x [-210,95] mm`); and switched `audit_policy.py` MuJoCo subsampling to deterministic length-stratified selection (`select_audit_subset`).
- Resolved all `review_041_final` Sim2Real safety, perception, and parity findings (`#02`–`#05`, `#12`–`#15`): `SafetyGuard` now enforces workspace, floor, `block_descent`, and joint-accel bounds across acceleration-clamped targets and every interpolated substep; `rl_runner.py` validates perceived desk height quality/deviation (`reconcile_perceived_desk_z_m`) and synchronizes all MuJoCo desk/box obstacles, floor, and rim/release heights (`sync_desk_height`); in-place G2 opening (`_open_g2_checked` / `check_g2_gap_sweep_clearance`) and all MoveJ segments (`start->scan`, `scan->policy_start`, `policy_end->scan`) preflight with actual gripper gaps; empty-closed jaws (`< 22 mm` uncaught) clear `carrying_cube` so empty box flyovers cannot satisfy `release_evidenced` / `gate_20_95`; `perception.py` requires exposure, depth coverage, desk plane support, and spawn-ROI visibility before reporting an empty table; `_send_servo_substeps()` reschedules past RS485/substep overruns without back-to-back bursts; `_run_dry_run_check()` shares `start->scan` / open-G2 / `q_cmd_prev` / zero-`dq_prev` first-step parity with live execution; and `audit_policy.py` shares `sample_g2_clearance_gaps_m()` (18 mm linkage peak) with `SafetyGuard`.
- Fixed real-hardware Sim2Real `SafetyGuard` ceiling ratchet (`block_descent` capped to `ws_z_max_m`), switched joint-acceleration clamping to uniform scaling (`ddq * scale`), and added predictive discrete braking before workspace and floor limits (verified end-to-end on real xArm6 `live` pick-and-place); standardized `sim2real_pick_place` README invocations to `python -m` module form and updated `docs/sim2real_guide.md` and `docs/benchmarks/sim2real_pick_place.md`.
- Switched core dependency to official PyPI `ufactory-genesis>=0.4.1`, removing pre-release git-SHA install pins from `.github/workflows/ci.yml` and documentation.
