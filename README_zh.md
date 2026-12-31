# ufactory_genesis_examples

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue) ![License](https://img.shields.io/badge/license-MIT%20%2F%20BSD--3--Clause-green) ![Version](https://img.shields.io/badge/version-0.1.1-blue) ![CI](https://github.com/DanielWang123321/ufactory_genesis_examples/actions/workflows/ci.yml/badge.svg)

基于 [`ufactory-genesis`](https://github.com/xArm-Developer/ufactory_genesis) 的任务级强化学习（RL）、Sim2Real 与操作示例仓库。

[English](README.md) | [安装](#安装) | [RL 示例](#强化学习示例) | [仿真示例](#仿真示例) | [Sim2Real](examples/rl/sim2real_pick_place/README_zh.md)

## 安装

先按平台预装 `torch>=2.8`（Python 3.14 需 `>=2.9`；Apple Metal 需 `>=2.12`），再以 editable 模式安装本仓库及依赖：

```bash
# 1. Pre-install PyTorch >= 2.8 matching your platform
pip install "torch>=2.8"

# 2. Install editable package with RL extras (pulls ufactory-genesis>=0.4.1 from PyPI and rsl-rl-lib>=5.5.0,<7)
pip install -e ".[rl]"

# Optional: real-robot control and RealSense D435 capture
pip install -e ".[rl,real]"

# Optional: developer lint and test tools
pip install -e ".[rl,dev]"
```

- **前置依赖（`ufactory-genesis>=0.4.1`）**：执行上方安装命令时会自动从 [PyPI](https://pypi.org/project/ufactory-genesis/) 安装（本地联调时亦可从源码仓执行 `pip install -e ../ufactory_genesis`）。完整规模训练推荐 Linux + NVIDIA GPU；仿真 RL 示例（`Reach`、`Pick & Place`）亦支持显式传入 `--backend cpu`。
- **为何使用 `rsl-rl-lib>=5.5.0,<7`**：`5.5.0+` 移除了 `torchvision` 硬依赖（减少对预装 `torch` 的版本冲突），已双版本验证 `5.5.x` 与 `6.x`（含 `6.1.0` 严格加载 5.x 检查点），上界 `<7` 用于隔离未来未验证的大版本变更。
- **不在 Git 中提交大体积产物**：检查点（`.pt`、`.zip`）、视频（`.mp4`）、采集包（`.npz`）与日志默认写入被忽略的 `outputs/`。

## 强化学习示例

[![Reach 评估演示](https://i.ytimg.com/vi/FRZopwFl-aM/maxresdefault.jpg)](https://www.bilibili.com/video/BV12rpk69ENc/)

完整学习顺序见[示例总览](examples/README_zh.md)与 [RL 索引](examples/rl/README_zh.md)。Reach 与 Pick & Place 预训练检查点托管于 Hugging Face（[`UFACTORY-Developer/ufactory_genesis_rl`](https://huggingface.co/UFACTORY-Developer/ufactory_genesis_rl)）。

1. **[Reach：目标到达](examples/rl/reach/README_zh.md)**：裸臂末端到达（`xarm5`、`xarm6`、`xarm7`、`uf850`、`lite6`），成功距离 `< 5 mm`（支持 RSL-RL PPO 与 SB3 PPO/SAC）。
2. **[Pick & Place：桌面抓放](examples/rl/pick_place/README_zh.md)**：xArm6 + Gripper G2 桌面抓放方块（`g2_calibrated_v1`，v5 动作模式）。
3. **[Sim2Real Pick & Place：抓方块装箱](examples/rl/sim2real_pick_place/README_zh.md)**：xArm6 + Gripper G2 / Robotiq 2F-85（零样本复用）+ RealSense D435 无力觉 Asymmetric PPO（`obs["policy"]` 33D / `obs["critic"]` 52D），含 Stage A 确定性基线与分级真机执行器。

> Sim2Real 真机运行须严格按 `dry-run` → `air-test --confirm-motion` → `live --confirm-motion` 逐级放行，严禁自动清错；详见 [docs/sim2real_guide.md](docs/sim2real_guide.md) 与 [SECURITY.md](SECURITY.md)。

## 仿真示例

1. **[Bio Gripper G2 微孔板搬运仿真](examples/simulation/bio_g2_microplate/README_zh.md)**：多机型（`xarm5`、`xarm6`、`xarm7`、`uf850`）SBS 96 孔微孔板工作站仿真，含五次 Bézier 圆角搬运轨迹、对准/夹持力/回零护栏、MuJoCo 碰撞检查与可选六维力矩传感器装配。

## 快速校验

```bash
ruff check .
pytest tests/ -m "not gpu and not slow and not integration and not display and not hardware" -q
```

## 文档

- [Sim2Real 真机部署与轨迹碰撞检查手册](docs/sim2real_guide.md)
- [Sim2Real 基准汇总](docs/benchmarks/sim2real_pick_place.md)
- [贡献指南](CONTRIBUTING.md) · [路线图](ROADMAP.md) · [安全策略](SECURITY.md) · [变更记录](CHANGELOG.md)

## 许可

MIT License — 见 [LICENSE](LICENSE)。第三方微孔板资产许可声明见 [NOTICE](NOTICE)。
