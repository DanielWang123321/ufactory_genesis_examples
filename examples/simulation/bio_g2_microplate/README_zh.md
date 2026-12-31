# Bio Gripper G2 微孔板搬运仿真

[English](README.md) · [仿真索引](../README_zh.md) · [示例总览](../../README_zh.md)

基于 UFACTORY Bio Gripper G2 的 ANSI/SLAS SBS 96 孔微孔板（`127.76 × 85.48 × 14.35 mm`、`0.100 kg`）工作站搬运 Genesis 物理仿真。支持 `xarm5`、`xarm6`、`xarm7` 与 `uf850`，复用 `ufactory-genesis` 的器件模型、伺服控制器、`ArmController` 及 MuJoCo `SafetyChecker`。

支持模块方式（`python -m examples.simulation.bio_g2_microplate ...`）与脚本方式（`python examples/simulation/bio_g2_microplate/run.py ...`）运行。

## 参数

| 参数 | 取值 / 说明 |
|------|-------------|
| `--robot` | 默认 `xarm6`；支持 `xarm5`、`xarm6`、`xarm7`、`uf850`（含 `xarm6_1305` 等变体 key；拒绝 `lite6`） |
| `--executor` | `servo_cartesian`（默认）或 `servo_j` |
| `--backend` | 可选：`cpu` / `gpu`；覆盖 `simulation.backend`（无支持显卡时用 `cpu`） |
| `--visual` | 打开 Genesis 查看器视窗（默认无头运行） |
| `--config` | 可选：严格的局部覆盖 YAML 路径 |
| `--print-config` | 打印叠加 `--config` 与 `--backend` 后的基础运行时 YAML 并退出 |
| `--dry-run` | 仅运行离线 MuJoCo 工作站 `SafetyChecker` 轨迹与碰撞检查，不启动 Genesis（不可与 `--visual`、`--csv` 或 `--sim-report` 同用） |
| `--speed-mm-s` / `--speed-percent` | 单指夹爪速度 mm/s（`41.67–333.33`，默认 `200`）或百分比 `(0, 100]`（二者互斥） |
| `--transport-speed-mm-s` | 机械臂搬运巡航速度 mm/s（默认 `250`） |
| `--force-percent` | 夹持力百分比 `[1, 100]`（默认 `50`） |
| `--report` | 可选：轨迹检查报告输出路径（JSON） |
| `--csv` | 可选：逐步仿真采样记录输出路径（CSV） |
| `--sim-report` | 可选：仿真验收报告输出路径（JSON，绝不回退至 `--report`） |

## 配置覆盖语义

- `--print-config` 输出叠加 `--config` 与 `--backend` 后的基础配置（不含 Bio G2 轨迹检查上下限派生）。
- 物理仿真器读取 `simulation.backend`、`simulation.substeps`（默认 `2`）、`simulation.show_viewer`，以及通过 `robot.urdf` 指定的 F/T 传感器装配（如 `assembly:bio_gripper_g2+ft_sensor_ai1500`；因默认使用 `assembly:bio_gripper_g2`，单独覆盖 `robot.ft_sensor` 会触发配置冲突）。
- `bio_g2_safety_config()` 吸收 `--config` 中其余 `safety.*`、`motion.*` 与 `task.allowed_contacts` 覆盖，按 `scale = max(1.0, transport_speed_mm_s / 250.0)` 将 4 项关节/笛卡尔速度与加速度上限提升至不低于下限（`joint_speed >= 2.0*scale`、`joint_acc >= 50.0*scale^2`、`cartesian_speed >= 0.35*scale`、`cartesian_acc >= 14.0*scale^2`），并强制 `safety.min_collision_distance_m = 0.0005`（`0.5 mm`）。

## 运行指令

```bash
# 打印解析后的配置并退出
python -m examples.simulation.bio_g2_microplate --robot xarm6 --print-config

# 离线 MuJoCo 工作站轨迹与碰撞检查（不启动 Genesis）
python -m examples.simulation.bio_g2_microplate --robot xarm6 --dry-run

# xArm6 + Bio Gripper G2 物理仿真并打开查看器（默认 servo_cartesian）
python -m examples.simulation.bio_g2_microplate --robot xarm6 --visual

# xArm6 预编译 servo_j 模式，并分别输出轨迹检查、CSV 采样与仿真验收报告
python -m examples.simulation.bio_g2_microplate \
  --robot xarm6 --executor servo_j \
  --report outputs/bio_g2/check.json \
  --csv outputs/bio_g2/samples.csv \
  --sim-report outputs/bio_g2/sim_report.json

# UF850 使用 CPU 后端运行（无支持 GPU 时）
python -m examples.simulation.bio_g2_microplate --robot uf850 --backend cpu
```

## 说明

- `assets/microplate/` 包含 ANSI/SLAS 96 孔定义（`SBS_96_well_plate.json`，BSD-3-Clause）、GLB 视觉网格、凸包碰撞 STL 与 URDF。若任一生成文件缺失，`microplate.py` 会在用户缓存目录（`default_urdf_cache_dir("microplate")`）中自动重建。
- Bio Gripper G2 真机空抓验证链路（`dry-run` / `sdk-sim` / `real`）继续保留在主仓 `ufactory-genesis` 的 `ufactory-pick-place --gripper bio_gripper_g2`。
