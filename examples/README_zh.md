# 示例总览

[English](README.md)

## 前置条件

1. 先按平台预装 `torch>=2.8`（Python 3.14 需 `>=2.9`；Apple Metal 需 `>=2.12`）。
2. 在仓库根目录执行 `pip install -e ".[rl]"`（自动从 PyPI 安装 `ufactory-genesis>=0.4.1`；Sim2Real 真机与 RealSense D435 采集需安装 `pip install -e ".[rl,real]"`），并以模块方式（`python -m examples.rl...`）运行示例。
3. **运行时缓存目录**：`examples.rl.reach.env_setup` 与 `examples.rl.pick_place.env_setup` 调用 `ufactory.training.env_setup.setup_training_env`，默认使用项目内 `.cache/rl/reach` 与 `.cache/rl/pick_place`（可通过 `REACH_CACHE_DIR` / `PICK_PLACE_CACHE_DIR` 指定项目根目录内路径），并在启动时以 `override=True` 强制覆盖 8 个缓存变量（`XDG_CACHE_HOME`、`NUMBA_CACHE_DIR`、`GS_CACHE_FILE_PATH`、`QD_OFFLINE_CACHE_FILE_PATH`、`CUDA_CACHE_PATH`、`__GL_SHADER_DISK_CACHE_PATH`、`TORCH_HOME`、`MPLCONFIGDIR`）且设置 `PYTHONDONTWRITEBYTECODE=1`，外部手动 `export` 的缓存环境变量对 RL 入口不生效。
4. **无可用 GPU / 后端选择**：`reach` 与 `pick_place` 支持显式传入 `--backend cpu`（不从 `gpu` 静默回退）；完整规模强化学习训练仍推荐 Linux + NVIDIA GPU。

## 目录总览

| 目录 | 用途 |
|---|---|
| `rl/` | 裸臂 Reach、桌面 Pick & Place 与 Sim2Real 抓方块装箱（`xArm6` + `Gripper G2` / `Robotiq 2F-85` + `D435`）；见 [RL 索引](rl/README_zh.md) |
| `simulation/` | 任务级 Genesis 工作站仿真（Bio Gripper G2 SBS 96 孔微孔板搬运）；见 [仿真索引](simulation/README_zh.md) |

可视化、运动学校验与轨迹控制物理仿真示例位于主仓库 [`ufactory_genesis`](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/README_zh.md)。
