# Contributing

Thank you for contributing to `ufactory_genesis_examples`.

## Development Setup

```bash
pip install "torch>=2.8"
pip install -e ".[rl,dev]"
# Optional: for local co-development against a sibling ufactory_genesis checkout:
# pip install -e ../ufactory_genesis
```

## Project Structure

| Directory | Purpose |
|-----------|---------|
| `examples/rl/reach/` | Bare-arm Reach RL training, evaluation, real-time viewer, and training configs |
| `examples/rl/pick_place/` | xArm6 + Gripper G2 tabletop Pick & Place RL (RSL-RL PPO & SB3 PPO/SAC) |
| `examples/rl/sim2real_pick_place/` | xArm6 + G2 + D435 force-free Asymmetric PPO Sim2Real box packing |
| `docs/` | Deployment safety guide and sanitized benchmark summaries |
| `tests/` | Unit, training-config, docs/privacy, CPU smoke, and GPU tests |

## Checks Before Submitting a PR

1. `ruff check . && ruff format --check .`
2. `pytest tests/ -m "not gpu and not slow and not integration and not display and not hardware" -q`
3. Do not commit checkpoints (`.pt`, `.zip`), videos (`.mp4`), raw captures (`.npz`), real robot IPs, serial numbers, or personal calibration files.
4. Keep English and Chinese fenced shell commands identical in paired `README.md` / `README_zh.md` files.
