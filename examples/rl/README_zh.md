# 强化学习示例

按以下顺序从易到难运行示例。请在项目根目录通过模块方式运行指令。

仓库内不直接提交策略权重文件。Reach 与 Pick & Place 预训练检查点托管于 Hugging Face（[`UFACTORY-Developer/ufactory_genesis_rl`](https://huggingface.co/UFACTORY-Developer/ufactory_genesis_rl)）。训练产物保存在 Git 忽略的 `outputs/rl/` 下。

核心环境实现框架无关的 `ufactory.training.BatchedEnvProtocol`（`step()` 返回标准 5 元组 `(obs, rewards, terminated, truncated, extras)`：前四项为纯 `torch.Tensor`、无 `TensorDict`，第五项 `extras` 为字典 `dict`），并通过薄封装 `RslRlVecEnvWrapper` 与 `Sb3VecEnvWrapper` 同时支持 **RSL-RL**（`--framework rsl_rl`，默认）与 **Stable-Baselines3**（`--framework sb3`）。

1. **[Reach：目标到达](reach/README_zh.md)**：不装夹爪，让机械臂（`xarm5`、`xarm6`、`xarm7`、`uf850`、`lite6`）末端到达目标点。成功距离严格小于 **5 mm**，默认训练种子 7。
2. **[Pick & Place：桌面抓放](pick_place/README_zh.md)**：使用 xArm6 + Gripper G2 抓取、抬升并搬运方块，在桌面目标位置放下、松爪。方块起点在 `x ∈ [300, 500] mm`、`y ∈ [-200, 200] mm` 矩形区域内均匀随机采样，目标点固定在 `(300, 300) mm`。
3. **[Sim2Real Pick & Place：抓方块装箱](sim2real_pick_place/README_zh.md)**：xArm6 + Gripper G2 / Robotiq 2F-85（零样本复用）+ RealSense D435 无力觉 Asymmetric PPO（`obs["policy"]` 33D / `obs["critic"]` 52D），放入 `(300, 300) mm` 固定 `300×200×150 mm` 箱体，含 Stage A 确定性基线与分级真机执行器。

轨迹控制版[装箱展示](https://github.com/xArm-Developer/ufactory_genesis/blob/main/examples/simulation/packaging/README_zh.md)位于主仓库 `ufactory_genesis`。

[English](README.md)
