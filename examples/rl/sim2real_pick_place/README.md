# `sim2real_pick_place` (xArm6 + Gripper G2 / Robotiq 2F-85 + D435 / Gemini 305)

Force-free Asymmetric PPO (`obs["policy"]`: 33D, `obs["critic"]`: 52D) Sim2Real pick-and-place into a fixed `300×200×150 mm` box at `(300, 300) mm`, alongside the Stage A deterministic baseline. Supports `gripper_g2` (default) / zero-shot `robotiq_2f_85` (`--gripper robotiq_2f_85`) and `d435` (default) / `gemini_305` (`--camera gemini_305`, `848×480` default, using URDF CAD extrinsics out of the box with no retraining required).

[中文说明](README_zh.md) · [RL examples](../README.md) · [Previous: Pick & Place](../pick_place/README.md)

## Setup & safety

- Install `pip install -e ".[rl,real]"` for RL training, RealSense D435 capture, and xArm SDK control (see [examples overview](../../README.md)). Add `orbbec` (`pip install -e ".[rl,real,orbbec]"`) for Orbbec Gemini 305 (default tabletop nominal `desk_z_nominal_m=-0.0080` matching the 8 mm plate datum; stale SDK FIFO frames are drained via `flush_frames()` before warmup); `gemini_305` URDF meshes require a `ufactory_genesis` source checkout (excluded from PyPI wheels due to upstream vendor CAD license terms).
- Before running hardware motion, read the [Sim2Real deployment and safety guide](../../../docs/sim2real_guide.md) (checkpoint metadata/config requirements, calibration binding, Robotiq 2F-85 activation/load rules, Gemini 305 notes, stop-on-guard-reject behavior, and proxy-only in-box metrics).
- Latest results: [Benchmark summary](../../../docs/benchmarks/sim2real_pick_place.md).

## Commands

```bash
# Deterministic baseline (read-only dry-run; add --gripper robotiq_2f_85 / --camera gemini_305 as needed)
python -m examples.rl.sim2real_pick_place.deterministic_pick_place --ip <ROBOT_IP> --expected-sn <ROBOT_SN> --mode dry-run
python -m examples.rl.sim2real_pick_place.deterministic_pick_place --camera gemini_305 --gripper robotiq_2f_85 --ip <ROBOT_IP> --expected-sn <ROBOT_SN> --mode dry-run

# RL training (writes outputs/rl/)
python -m examples.rl.sim2real_pick_place.rl.train --num-envs 256 --max-iterations 1500 --seed 1 --dr

# Actor-only blind eval (G2 default, zero-shot Robotiq 2F-85, and Gemini 305)
python -m examples.rl.sim2real_pick_place.rl.evaluate --checkpoint outputs/rl/<run>/model_1200.pt --episodes 256 --num-envs 256 --dr
python -m examples.rl.sim2real_pick_place.rl.evaluate --checkpoint outputs/rl/<run>/model_1200.pt --gripper robotiq_2f_85 --episodes 256 --num-envs 64 --dr
python -m examples.rl.sim2real_pick_place.rl.evaluate --checkpoint outputs/rl/<run>/model_1200.pt --gripper robotiq_2f_85 --camera gemini_305 --episodes 256 --num-envs 64 --dr

# Kinematics / gripper hygiene / MuJoCo safety audit
python -m examples.rl.sim2real_pick_place.rl.audit_policy --checkpoint outputs/rl/<run>/model_1200.pt
python -m examples.rl.sim2real_pick_place.rl.audit_policy --checkpoint outputs/rl/<run>/model_1200.pt --gripper robotiq_2f_85
python -m examples.rl.sim2real_pick_place.rl.audit_policy --checkpoint outputs/rl/<run>/model_1200.pt --gripper robotiq_2f_85 --camera gemini_305

# Staged hardware runner (read-only dry-run -> air-test -> live; pass --kinematics-yaml if calibrated, --desk-z-mm to override tabletop Z)
python -m examples.rl.sim2real_pick_place.rl_runner --checkpoint outputs/rl/<run>/model_1200.pt --ip <ROBOT_IP> --expected-sn <ROBOT_SN> --mode dry-run
python -m examples.rl.sim2real_pick_place.rl_runner --checkpoint outputs/rl/<run>/model_1200.pt --ip <ROBOT_IP> --expected-sn <ROBOT_SN> --mode air-test --confirm-motion
python -m examples.rl.sim2real_pick_place.rl_runner --checkpoint outputs/rl/<run>/model_1200.pt --ip <ROBOT_IP> --expected-sn <ROBOT_SN> --mode live --confirm-motion --speed-scale 0.6 --trials 20
python -m examples.rl.sim2real_pick_place.rl_runner --checkpoint outputs/rl/<run>/model_1200.pt --gripper robotiq_2f_85 --ip <ROBOT_IP> --expected-sn <ROBOT_SN> --mode live --confirm-motion --speed-scale 0.6 --trials 20
python -m examples.rl.sim2real_pick_place.rl_runner --checkpoint outputs/rl/<run>/model_1200.pt --gripper robotiq_2f_85 --camera gemini_305 --ip <ROBOT_IP> --expected-sn <ROBOT_SN> --mode dry-run

# Genesis 1.7.0 closed-loop physics comparison
python -m examples.rl.sim2real_pick_place.viz.genesis_closed_loop --viewer
```
