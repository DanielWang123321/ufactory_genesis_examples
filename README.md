# ufactory_genesis_examples

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13%20%7C%203.14-blue) ![License](https://img.shields.io/badge/license-MIT-green) ![Version](https://img.shields.io/badge/version-0.0.1.dev0-orange) ![CI](https://github.com/DanielWang123321/ufactory_genesis_examples/actions/workflows/ci.yml/badge.svg)

Task-level reinforcement learning, Sim2Real, and manipulation examples built on [`ufactory-genesis`](https://github.com/xArm-Developer/ufactory_genesis).

[中文](README_zh.md) | [Installation](#installation) | [RL examples](#reinforcement-learning-examples) | [Sim2Real](examples/rl/sim2real_pick_place/README.md)

## Installation

Pre-install `torch>=2.8` matching your platform (Python 3.14 requires `>=2.9`; Apple Metal requires `>=2.12`), then install this repository and its dependencies in editable mode:

```bash
# 1. Pre-install PyTorch >= 2.8 matching your platform
pip install "torch>=2.8"

# 2. Pre-0.4.1 release: install companion ufactory-genesis >=0.4.1.dev0 source
pip install "git+https://github.com/DanielWang123321/ufactory_genesis.git@6725c68"

# 3. Install editable package with RL extras (uses rsl-rl-lib>=5.5.0,<7)
pip install -e ".[rl]"

# Optional: real-robot control and RealSense D435 capture
pip install -e ".[rl,real]"

# Optional: developer lint and test tools
pip install -e ".[rl,dev]"
```

- **Prerequisite (`ufactory-genesis>=0.4.1.dev0`)**: before `0.4.1` is published on PyPI, install the companion `0.4.1.dev0` development build first (either via the `git+https://github.com/DanielWang123321/ufactory_genesis.git@6725c68` command above or a local checkout `pip install -e ../ufactory_genesis`). Full-scale training recommends Linux + NVIDIA GPU; simulation RL examples (`Reach`, `Pick & Place`) also support explicit `--backend cpu`.
- **Why `rsl-rl-lib>=5.5.0,<7`**: `5.5.0+` drops the hard `torchvision` dependency (reducing version conflicts with pre-installed `torch`), both `5.5.x` and `6.x` are validated (including strict loading of 5.x checkpoints on `6.1.0`), and `<7` guards against future major breaking changes.
- **No large artifacts in Git**: checkpoints (`.pt`, `.zip`), videos (`.mp4`), captures (`.npz`), and logs write under `outputs/` (gitignored).

## Reinforcement learning examples

[![Reach evaluation demo](https://i.ytimg.com/vi/FRZopwFl-aM/maxresdefault.jpg)](https://youtu.be/FRZopwFl-aM)

See the [examples overview](examples/README.md) and [RL index](examples/rl/README.md) for the full progression. Pretrained Reach and Pick & Place checkpoints are hosted on Hugging Face ([`UFACTORY-Developer/ufactory_genesis_rl`](https://huggingface.co/UFACTORY-Developer/ufactory_genesis_rl)).

1. **[Reach — target reaching](examples/rl/reach/README.md)**: bare-arm end-effector reaching (`xarm5`, `xarm6`, `xarm7`, `uf850`, `lite6`) with `< 5 mm` success distance (RSL-RL PPO and SB3 PPO/SAC).
2. **[Pick & Place — tabletop](examples/rl/pick_place/README.md)**: xArm6 + Gripper G2 tabletop cube grasping and placing (`g2_calibrated_v1`, v5 contract).
3. **[Sim2Real Pick & Place — box packing](examples/rl/sim2real_pick_place/README.md)**: xArm6 + Gripper G2 + RealSense D435 force-free Asymmetric PPO (`obs["policy"]` 33D / `obs["critic"]` 52D) with Stage A deterministic baseline and staged hardware runner.

> Real-robot Sim2Real runs must progress strictly through `dry-run` → `air-test --confirm-motion` → `live --confirm-motion` with no automatic error clearing; see [docs/sim2real_guide.md](docs/sim2real_guide.md) and [SECURITY.md](SECURITY.md).

## Quick checks

```bash
ruff check .
pytest tests/ -m "not gpu and not slow and not integration and not display and not hardware" -q
```

## Documentation

- [Sim2Real deployment and safety guide](docs/sim2real_guide.md)
- [Sim2Real benchmark summary](docs/benchmarks/sim2real_pick_place.md)
- [Contributing](CONTRIBUTING.md) · [Roadmap](ROADMAP.md) · [Security](SECURITY.md) · [Changelog](CHANGELOG.md)

## License

MIT License — see [LICENSE](LICENSE).
