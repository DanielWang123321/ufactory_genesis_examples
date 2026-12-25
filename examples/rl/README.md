# Reinforcement-learning examples

Follow the examples in increasing order of difficulty. Run commands as modules from the repository root.

Policy weights are not committed to Git. Pretrained Reach and Pick & Place checkpoints are hosted on Hugging Face ([`UFACTORY-Developer/ufactory_genesis_rl`](https://huggingface.co/UFACTORY-Developer/ufactory_genesis_rl)). Training artifacts are saved under `outputs/rl/` (ignored by Git).

Core environments implement the framework-agnostic `ufactory.training.BatchedEnvProtocol` (where `step()` returns the 5-tuple `(obs, rewards, terminated, truncated, extras)` with `torch.Tensor` values for the first four items — no `TensorDict` — and a `dict` for the fifth item `extras`) and support both **RSL-RL** (`--framework rsl_rl`, default) and **Stable-Baselines3** (`--framework sb3`) via thin `RslRlVecEnvWrapper` / `Sb3VecEnvWrapper` adapters.

1. **[Reach — target reaching](reach/README.md)**: move the bare-arm end effector (`xarm5`, `xarm6`, `xarm7`, `uf850`, `lite6`) to a target without a gripper. Success requires a distance strictly below **5 mm**; the default training seed is 7.
2. **[Pick & Place — tabletop](pick_place/README.md)**: use xArm6 + Gripper G2 to grasp, lift and transfer a cube, then set it down and release it at a tabletop target. The cube start position is sampled uniformly at random in `x ∈ [300, 500] mm`, `y ∈ [-200, 200] mm` with a fixed target at `(300, 300) mm`.
3. **[Sim2Real Pick & Place — box packing](sim2real_pick_place/README.md)**: xArm6 + Gripper G2 / Robotiq 2F-85 (zero-shot reuse) + RealSense D435 force-free Asymmetric PPO (`obs["policy"]` 33D / `obs["critic"]` 52D) into a fixed `300×200×150 mm` box at `(300, 300) mm`, with Stage A deterministic baseline and staged hardware runner.

The existing trajectory-controlled [packaging showcase](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/simulation/packaging/README.md) lives in `ufactory_genesis`.

[中文说明](README_zh.md)
