"""Default training config test for examples/rl/reach."""

from __future__ import annotations

from pathlib import Path

import pytest
from ufactory.training import load_train_config

TRAIN_CONFIG = Path(__file__).resolve().parents[3] / "examples" / "rl" / "reach" / "train_config.yaml"


def test_reach_train_config_has_the_three_training_sections() -> None:
    cfg = load_train_config(TRAIN_CONFIG)
    assert set(cfg) == {"format_version", "environment", "reward", "train"}
    assert cfg["environment"]["num_envs"] == 4096
    assert cfg["environment"]["genesis_performance_mode"] is True
    assert cfg["train"]["algorithm"]["learning_rate"] == pytest.approx(3.0e-4)
    assert cfg["train"]["runner"]["max_iterations"] == 300
    assert cfg["train"]["num_steps_per_env"] == 24
    assert cfg["train"]["seed"] == 7
    assert cfg["reward"]["success"] == 2.0
    assert cfg["train"]["algorithm"]["schedule"] == "fixed"
    assert cfg["train"]["algorithm"]["entropy_coef"] == pytest.approx(0.001)
    assert cfg["train"]["save_interval"] == 25
    assert cfg["train"]["actor"]["obs_normalization"] is True
    assert cfg["train"]["critic"]["obs_normalization"] is True
    assert cfg["train"]["actor"]["distribution_cfg"] == {
        "class_name": "BetaDistribution",
        "action_range": [-1.0, 1.0],
    }
