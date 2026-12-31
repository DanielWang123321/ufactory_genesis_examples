# `sim2real_pick_place`（xArm6 + Gripper G2 / Robotiq 2F-85 + D435 / Gemini 305）

无力觉 Asymmetric PPO（`obs["policy"]`：33D，`obs["critic"]`：52D）Sim2Real 抓方块装箱示例（放入 `(300, 300) mm` 处固定的 `300×200×150 mm` 箱体），同时包含 Stage A 确定性基线。默认使用 `gripper_g2` 与 `d435`，并支持通过 `--gripper robotiq_2f_85` 与 `--camera gemini_305`（默认 `848×480`、直接复用 URDF CAD 外参）免重训零样本复用已有权重。

[English](README.md) · [RL 示例](../README_zh.md) · [前一例：Pick & Place](../pick_place/README_zh.md)

## 准备与安全说明

- RL 训练、RealSense D435 采集与 xArm SDK 控制需安装 `pip install -e ".[rl,real]"`（见[示例总览](../../README_zh.md)）。使用 Orbbec Gemini 305 时追加 `orbbec`（`pip install -e ".[rl,real,orbbec]"`；默认名义桌面高度 `desk_z_nominal_m=-0.0080` 对齐 8 mm 安装底板基准，并在预热前调用 `flush_frames()` 清空 SDK 内部陈旧 FIFO 帧）；因上游厂商 CAD 许可限制，`gemini_305` 网格资产仅存在于 `ufactory_genesis` 源码仓（不含于 PyPI wheel），使用该相机时需源码 editable 安装主仓。
- 真机运行前请先阅读 [Sim2Real 真机部署与轨迹碰撞检查手册](../../../docs/sim2real_guide.md)（含权重元数据/配置、标定绑定、Robotiq 2F-85 激活与负载约束、Gemini 305 说明、护栏拒绝停机策略及箱内代理指标边界）。
- 最新实测数据见[基准汇总](../../../docs/benchmarks/sim2real_pick_place.md)。

## 常用命令

```bash
# 确定性基线（只读 dry-run；按需加 --gripper robotiq_2f_85 / --camera gemini_305）
python -m examples.rl.sim2real_pick_place.deterministic_pick_place --ip <ROBOT_IP> --expected-sn <ROBOT_SN> --mode dry-run
python -m examples.rl.sim2real_pick_place.deterministic_pick_place --camera gemini_305 --gripper robotiq_2f_85 --ip <ROBOT_IP> --expected-sn <ROBOT_SN> --mode dry-run

# RL 训练（产物写入 outputs/rl/）
python -m examples.rl.sim2real_pick_place.rl.train --num-envs 256 --max-iterations 1500 --seed 1 --dr

# 仅 Actor 盲测评估（默认 G2、零样本 Robotiq 2F-85 与 Gemini 305）
python -m examples.rl.sim2real_pick_place.rl.evaluate --checkpoint outputs/rl/<run>/model_1200.pt --episodes 256 --num-envs 256 --dr
python -m examples.rl.sim2real_pick_place.rl.evaluate --checkpoint outputs/rl/<run>/model_1200.pt --gripper robotiq_2f_85 --episodes 256 --num-envs 64 --dr
python -m examples.rl.sim2real_pick_place.rl.evaluate --checkpoint outputs/rl/<run>/model_1200.pt --gripper robotiq_2f_85 --camera gemini_305 --episodes 256 --num-envs 64 --dr

# 运动学 / 夹爪卫生性 / MuJoCo 安全审计
python -m examples.rl.sim2real_pick_place.rl.audit_policy --checkpoint outputs/rl/<run>/model_1200.pt
python -m examples.rl.sim2real_pick_place.rl.audit_policy --checkpoint outputs/rl/<run>/model_1200.pt --gripper robotiq_2f_85
python -m examples.rl.sim2real_pick_place.rl.audit_policy --checkpoint outputs/rl/<run>/model_1200.pt --gripper robotiq_2f_85 --camera gemini_305

# 分级真机执行器（只读 dry-run -> air-test -> live；如有实机标定文件可传入 --kinematics-yaml，--desk-z-mm 可覆盖名义桌面 Z）
python -m examples.rl.sim2real_pick_place.rl_runner --checkpoint outputs/rl/<run>/model_1200.pt --ip <ROBOT_IP> --expected-sn <ROBOT_SN> --mode dry-run
python -m examples.rl.sim2real_pick_place.rl_runner --checkpoint outputs/rl/<run>/model_1200.pt --ip <ROBOT_IP> --expected-sn <ROBOT_SN> --mode air-test --confirm-motion
python -m examples.rl.sim2real_pick_place.rl_runner --checkpoint outputs/rl/<run>/model_1200.pt --ip <ROBOT_IP> --expected-sn <ROBOT_SN> --mode live --confirm-motion --speed-scale 0.6 --trials 20
python -m examples.rl.sim2real_pick_place.rl_runner --checkpoint outputs/rl/<run>/model_1200.pt --gripper robotiq_2f_85 --ip <ROBOT_IP> --expected-sn <ROBOT_SN> --mode live --confirm-motion --speed-scale 0.6 --trials 20
python -m examples.rl.sim2real_pick_place.rl_runner --checkpoint outputs/rl/<run>/model_1200.pt --gripper robotiq_2f_85 --camera gemini_305 --ip <ROBOT_IP> --expected-sn <ROBOT_SN> --mode dry-run

# Genesis 1.7.0 闭环物理仿真对比
python -m examples.rl.sim2real_pick_place.viz.genesis_closed_loop --viewer
```
