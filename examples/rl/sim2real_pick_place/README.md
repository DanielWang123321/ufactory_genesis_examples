# `sim2real_pick_place` (xArm6 + Gripper G2 / Robotiq 2F-85 + D435)

Force-free Asymmetric PPO (`obs["policy"]`: 33D, `obs["critic"]`: 52D) Sim2Real pick-and-place into a fixed `300×200×150 mm` box at `(300, 300) mm`, alongside the Stage A deterministic D435 baseline. Supports both `gripper_g2` (default) and zero-shot `robotiq_2f_85` reuse (`--gripper robotiq_2f_85`, no retraining required).

[中文说明](README_zh.md) · [RL examples](../README.md) · [Previous: Pick & Place](../pick_place/README.md)

## Setup & safety

- Install `pip install -e ".[rl,real]"` for RL training, RealSense D435 capture, and xArm SDK control (see [examples overview](../../README.md)).
- Before running hardware motion, read the [Sim2Real deployment and safety guide](../../../docs/sim2real_guide.md) (checkpoint manifest/config requirements, calibration binding, Robotiq 2F-85 activation/load rules, stop-on-guard-reject behavior, and proxy-only in-box metrics).
- Latest results: [Benchmark summary](../../../docs/benchmarks/sim2real_pick_place.md).

## Commands

```bash
# Deterministic D435 baseline (read-only dry-run; add --gripper robotiq_2f_85 for 2F-85)
python -m examples.rl.sim2real_pick_place.deterministic_pick_place --ip <ROBOT_IP> --expected-sn <ROBOT_SN> --mode dry-run

# RL training (writes outputs/rl/)
python -m examples.rl.sim2real_pick_place.rl.train --num-envs 256 --max-iterations 1500 --seed 1 --dr

# Actor-only blind eval (G2 default, and zero-shot Robotiq 2F-85)
python -m examples.rl.sim2real_pick_place.rl.evaluate --checkpoint outputs/rl/<run>/model_1200.pt --episodes 256 --num-envs 256 --dr
python -m examples.rl.sim2real_pick_place.rl.evaluate --checkpoint outputs/rl/<run>/model_1200.pt --gripper robotiq_2f_85 --episodes 256 --num-envs 64 --dr

# Kinematics / gripper hygiene / MuJoCo safety audit
python -m examples.rl.sim2real_pick_place.rl.audit_policy --checkpoint outputs/rl/<run>/model_1200.pt
python -m examples.rl.sim2real_pick_place.rl.audit_policy --checkpoint outputs/rl/<run>/model_1200.pt --gripper robotiq_2f_85

# Staged hardware runner (read-only dry-run -> air-test -> live; pass --kinematics-yaml if calibrated)
python -m examples.rl.sim2real_pick_place.rl_runner --checkpoint outputs/rl/<run>/model_1200.pt --ip <ROBOT_IP> --expected-sn <ROBOT_SN> --mode dry-run
python -m examples.rl.sim2real_pick_place.rl_runner --checkpoint outputs/rl/<run>/model_1200.pt --ip <ROBOT_IP> --expected-sn <ROBOT_SN> --mode air-test --confirm-motion
python -m examples.rl.sim2real_pick_place.rl_runner --checkpoint outputs/rl/<run>/model_1200.pt --ip <ROBOT_IP> --expected-sn <ROBOT_SN> --mode live --confirm-motion --speed-scale 0.6 --trials 20
python -m examples.rl.sim2real_pick_place.rl_runner --checkpoint outputs/rl/<run>/model_1200.pt --gripper robotiq_2f_85 --ip <ROBOT_IP> --expected-sn <ROBOT_SN> --mode live --confirm-motion --speed-scale 0.6 --trials 20

# Genesis 1.7.0 closed-loop physics comparison
python -m examples.rl.sim2real_pick_place.viz.genesis_closed_loop --viewer
```
