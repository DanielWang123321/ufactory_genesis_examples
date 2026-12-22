# `sim2real_pick_place` (xArm6 + Gripper G2 + D435)

Force-free Asymmetric PPO (`obs["policy"]`: 33D, `obs["critic"]`: 52D) Sim2Real pick-and-place into a fixed `300×200×150 mm` box at `(300, 300) mm`, alongside the Stage A deterministic D435 baseline.

## Commands

```bash
# Deterministic D435 baseline (read-only dry-run)
python examples/rl/sim2real_pick_place/deterministic_pick_place.py --ip <ROBOT_IP> --expected-sn <ROBOT_SN> --mode dry-run

# RL training (writes outputs/rl/)
python examples/rl/sim2real_pick_place/rl/train.py --num-envs 256 --max-iterations 1500 --seed 1 --dr

# Actor-only blind eval
python examples/rl/sim2real_pick_place/rl/evaluate.py --checkpoint outputs/rl/<run>/model_1200.pt --episodes 256 --num-envs 256 --dr

# Kinematics / G2 hygiene / MuJoCo safety audit
python examples/rl/sim2real_pick_place/rl/audit_policy.py --checkpoint outputs/rl/<run>/model_1200.pt

# Staged hardware runner (read-only dry-run -> air-test -> live; pass --kinematics-yaml if calibrated)
python examples/rl/sim2real_pick_place/rl_runner.py --checkpoint outputs/rl/<run>/model_1200.pt --ip <ROBOT_IP> --expected-sn <ROBOT_SN> --mode dry-run
python examples/rl/sim2real_pick_place/rl_runner.py --checkpoint outputs/rl/<run>/model_1200.pt --ip <ROBOT_IP> --expected-sn <ROBOT_SN> --mode air-test --confirm-motion
python examples/rl/sim2real_pick_place/rl_runner.py --checkpoint outputs/rl/<run>/model_1200.pt --ip <ROBOT_IP> --expected-sn <ROBOT_SN> --mode live --confirm-motion --speed-scale 0.6 --trials 20

# Genesis 1.7.0 closed-loop physics comparison
python examples/rl/sim2real_pick_place/viz/genesis_closed_loop.py --viewer
```
