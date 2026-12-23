# `sim2real_pick_place`（xArm6 + Gripper G2 + D435）

无力觉 Asymmetric PPO（`obs["policy"]`：33D，`obs["critic"]`：52D）Sim2Real 抓方块装箱示例（放入 `(300, 300) mm` 处固定的 `300×200×150 mm` 箱体），同时包含 Stage A 确定性 D435 基线。

[English](README.md) · [RL 示例](../README_zh.md) · [前一例：Pick & Place](../pick_place/README_zh.md)

## 准备与安全说明

- RL 训练、RealSense D435 采集与 xArm SDK 控制需安装 `pip install -e ".[rl,real]"`（见[示例总览](../../README_zh.md)）。
- 真机运行前请先阅读 [Sim2Real 真机部署与安全预检手册](../../../docs/sim2real_guide.md)，并严格按 `dry-run` → `air-test --confirm-motion` → `live --confirm-motion` 逐级放行。
- 最新实测数据见[基准汇总](../../../docs/benchmarks/sim2real_pick_place.md)。

## 常用命令

```bash
# Stage A 确定性 D435 基线（只读 dry-run）
python examples/rl/sim2real_pick_place/deterministic_pick_place.py --ip <ROBOT_IP> --expected-sn <ROBOT_SN> --mode dry-run

# RL 训练（产物写入 outputs/rl/）
python examples/rl/sim2real_pick_place/rl/train.py --num-envs 256 --max-iterations 1500 --seed 1 --dr

# 仅 Actor 盲测评估
python examples/rl/sim2real_pick_place/rl/evaluate.py --checkpoint outputs/rl/<run>/model_1200.pt --episodes 256 --num-envs 256 --dr

# 运动学 / G2 卫生性 / MuJoCo 安全审计
python examples/rl/sim2real_pick_place/rl/audit_policy.py --checkpoint outputs/rl/<run>/model_1200.pt

# 分级真机执行器（只读 dry-run -> air-test -> live；如有实机标定文件可传入 --kinematics-yaml）
python examples/rl/sim2real_pick_place/rl_runner.py --checkpoint outputs/rl/<run>/model_1200.pt --ip <ROBOT_IP> --expected-sn <ROBOT_SN> --mode dry-run
python examples/rl/sim2real_pick_place/rl_runner.py --checkpoint outputs/rl/<run>/model_1200.pt --ip <ROBOT_IP> --expected-sn <ROBOT_SN> --mode air-test --confirm-motion
python examples/rl/sim2real_pick_place/rl_runner.py --checkpoint outputs/rl/<run>/model_1200.pt --ip <ROBOT_IP> --expected-sn <ROBOT_SN> --mode live --confirm-motion --speed-scale 0.6 --trials 20

# Genesis 1.7.0 闭环物理仿真对比
python examples/rl/sim2real_pick_place/viz/genesis_closed_loop.py --viewer
```
