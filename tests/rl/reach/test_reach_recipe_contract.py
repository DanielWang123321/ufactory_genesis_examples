"""Canonical recipe contract test for examples/rl/reach."""

from __future__ import annotations

from pathlib import Path

import pytest
from ufactory.training import load_training_recipe

RECIPE = Path(__file__).resolve().parents[3] / "examples" / "rl" / "reach" / "recipe.yaml"


def test_reach_recipe_has_the_three_training_sections() -> None:
    recipe = load_training_recipe(RECIPE)
    assert set(recipe) == {"schema_version", "environment", "reward", "train"}
    assert recipe["environment"]["num_envs"] == 4096
    assert recipe["environment"]["genesis_performance_mode"] is True
    assert recipe["train"]["algorithm"]["learning_rate"] == pytest.approx(3.0e-4)
    assert recipe["train"]["runner"]["max_iterations"] == 300
    assert recipe["train"]["num_steps_per_env"] == 24
    assert recipe["train"]["seed"] == 7
    assert recipe["reward"]["success"] == 2.0
    assert recipe["train"]["algorithm"]["schedule"] == "fixed"
    assert recipe["train"]["algorithm"]["entropy_coef"] == pytest.approx(0.001)
    assert recipe["train"]["save_interval"] == 25
    assert recipe["train"]["actor"]["obs_normalization"] is True
    assert recipe["train"]["critic"]["obs_normalization"] is True
    assert recipe["train"]["actor"]["distribution_cfg"] == {
        "class_name": "BetaDistribution",
        "action_range": [-1.0, 1.0],
    }
