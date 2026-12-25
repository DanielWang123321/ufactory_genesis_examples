"""Contract tests for Force-Free Asymmetric PPO Sim2Real RL environment."""

from __future__ import annotations

from pathlib import Path

import torch
from ufactory.training import assert_zero_privileged_leakage, find_forbidden_imports_in_tree

REPO_ROOT = Path(__file__).resolve().parents[3]
RL_DIR = REPO_ROOT / "examples/rl/sim2real_pick_place/rl"


def test_rl_package_has_no_forbidden_imports() -> None:
    violations = find_forbidden_imports_in_tree(
        RL_DIR,
        ("dev", "examples"),
        allowed_prefixes=("examples.rl.sim2real_pick_place",),
    )
    assert not violations, "Forbidden imports in rl/:\n" + "\n".join(violations)


def test_env_contract_zero_force_leakage_and_rollout() -> None:
    from examples.rl.sim2real_pick_place.rl.env import (
        NUM_ACTIONS,
        NUM_CRITIC_OBS,
        NUM_POLICY_OBS,
        Sim2RealBoxPickPlaceEnv,
    )

    env = Sim2RealBoxPickPlaceEnv(num_envs=4, dr_enabled=True, seed=7)
    obs, _ = env.reset()
    assert obs["policy"].shape == (4, NUM_POLICY_OBS)
    assert obs["critic"].shape == (4, NUM_CRITIC_OBS)
    assert torch.isfinite(obs["policy"]).all()
    assert torch.isfinite(obs["critic"]).all()

    # Verify 1 mm quantization of G2 gap (index 18 in policy obs: 6+6+3+3=18).
    gap_mm = obs["policy"][:, 18] * 1000.0
    assert torch.allclose(gap_mm, torch.round(gap_mm), atol=1e-4)

    # Zero force leakage: perturbing contact force tensors must NOT alter obs["policy"],
    # while changing obs["critic"] (indices 43:45 = 33 + 3 + 3 + 3 + 1).
    torch.manual_seed(999)
    obs_before = env.get_observations()
    orig_l = env.left_contact_force.clone()
    orig_r = env.right_contact_force.clone()
    env.left_contact_force = torch.full_like(orig_l, 12.3)
    env.right_contact_force = torch.full_like(orig_r, 7.9)
    torch.manual_seed(999)
    obs_after = env.get_observations()
    assert float((obs_after["policy"] - obs_before["policy"]).abs().max().item()) == 0.0
    assert float((obs_after["critic"][:, 43:45] - obs_before["critic"][:, 43:45]).abs().min().item()) > 1.0
    assert_zero_privileged_leakage(
        lambda m: m["policy"][:, :4],
        obs_after["policy"],
        critic_obs_a=obs_before["critic"],
        critic_obs_b=obs_after["critic"],
    )
    env.left_contact_force = orig_l
    env.right_contact_force = orig_r

    # Run 20-step random rollout and verify shapes/finiteness.
    gen = torch.Generator(device=env.device).manual_seed(123)
    for _ in range(20):
        act = torch.rand(4, NUM_ACTIONS, generator=gen, device=env.device, dtype=env.dtype) * 2.0 - 1.0
        obs, rew, term, trunc, extras = env.step(act)
        assert obs["policy"].shape == (4, NUM_POLICY_OBS)
        assert obs["critic"].shape == (4, NUM_CRITIC_OBS)
        assert rew.shape == (4,) and torch.isfinite(rew).all()
        assert term.dtype == torch.bool and trunc.dtype == torch.bool
        assert torch.isfinite(obs["policy"]).all() and torch.isfinite(obs["critic"]).all()
        assert "log" in extras


def test_env_contract_robotiq_2f_85_zero_force_leakage_and_rollout() -> None:
    from examples.rl.sim2real_pick_place.rl.env import (
        NUM_ACTIONS,
        NUM_CRITIC_OBS,
        NUM_POLICY_OBS,
        Sim2RealBoxPickPlaceEnv,
    )

    env = Sim2RealBoxPickPlaceEnv(num_envs=4, gripper="robotiq_2f_85", dr_enabled=True, seed=11)
    assert env.gripper_name == "robotiq_2f_85"
    obs, _ = env.reset()
    assert obs["policy"].shape == (4, NUM_POLICY_OBS)
    assert obs["critic"].shape == (4, NUM_CRITIC_OBS)
    assert torch.isfinite(obs["policy"]).all()
    assert torch.isfinite(obs["critic"]).all()
    assert float(obs["policy"][:, 18].max().item()) <= 0.084 + 1e-5

    torch.manual_seed(999)
    obs_before = env.get_observations()
    orig_l = env.left_contact_force.clone()
    orig_r = env.right_contact_force.clone()
    env.left_contact_force = torch.full_like(orig_l, 15.0)
    env.right_contact_force = torch.full_like(orig_r, 9.5)
    torch.manual_seed(999)
    obs_after = env.get_observations()
    assert float((obs_after["policy"] - obs_before["policy"]).abs().max().item()) == 0.0
    assert float((obs_after["critic"][:, 43:45] - obs_before["critic"][:, 43:45]).abs().min().item()) > 1.0
    env.left_contact_force = orig_l
    env.right_contact_force = orig_r

    gen = torch.Generator(device=env.device).manual_seed(321)
    for _ in range(10):
        act = torch.rand(4, NUM_ACTIONS, generator=gen, device=env.device, dtype=env.dtype) * 2.0 - 1.0
        obs, rew, term, trunc, extras = env.step(act)
        assert obs["policy"].shape == (4, NUM_POLICY_OBS)
        assert obs["critic"].shape == (4, NUM_CRITIC_OBS)
        assert rew.shape == (4,) and torch.isfinite(rew).all()
        assert term.dtype == torch.bool and trunc.dtype == torch.bool
        assert "log" in extras
