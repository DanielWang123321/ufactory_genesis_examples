"""Default training config and entry-point tests for examples/rl/pick_place."""

from __future__ import annotations

from pathlib import Path

import pytest
from ufactory.training import load_train_config

PROJECT_ROOT = Path(__file__).resolve().parents[3]
_PICK_PLACE_EXAMPLE = PROJECT_ROOT / "examples" / "rl" / "pick_place"
DEFAULT_TRAIN_CONFIG = _PICK_PLACE_EXAMPLE / "train_config.yaml"


@pytest.mark.parametrize(
    ("key_path", "expected"),
    (
        (("environment", "env_version"), 5),
        (("environment", "control"), "cartesian_and_g2_gap_increment"),
        (("environment", "num_envs"), 2048),
        (("environment", "num_obs"), 70),
        (("environment", "num_actions"), 4),
        (("environment", "action_scale"), 0.005),
        (("environment", "gap_action_scale"), 0.003),
        (("environment", "pre_grasp_gap_m"), 0.050),
        (("environment", "close_floor_gap_m"), 0.012),
        (("environment", "place_success_dist_m"), 0.020),
        (("environment", "success_hold_steps"), 10),
        (("reward", "approach_potential"), 8.0),
        (("reward", "grasp_potential"), 4.0),
        (("reward", "lift_drive_potential"), 1.2),
        (("reward", "place_potential"), 9.0),
        (("reward", "release_potential"), 8.0),
        (("reward", "hold_potential"), 8.0),
        (("reward", "pre_lift_stall_penalty"), 0.04),
        (("reward", "lift_potential"), 40.0),
        (("reward", "transit_potential"), 8.0),
        (("reward", "success"), 40.0),
        (("train", "algorithm", "class_name"), "PPO"),
        (("train", "algorithm", "learning_rate"), 3e-4),
        (("train", "actor", "class_name"), "MLPModel"),
        (("train", "actor", "distribution_cfg", "std_range"), [0.16, 0.65]),
        (("train", "critic", "class_name"), "MLPModel"),
        (("train", "runner", "max_iterations"), 2000),
        (("train", "runner", "early_stop_evaluations"), 2),
        (("train", "num_steps_per_env"), 32),
    ),
)
def test_default_train_config_values(key_path: tuple[str, ...], expected: object) -> None:
    value = load_train_config(DEFAULT_TRAIN_CONFIG)
    for key in key_path:
        value = value[key]
    assert value == expected


def test_public_rl_tree_contains_only_pure_ppo_files() -> None:
    assert sorted(path.name for path in _PICK_PLACE_EXAMPLE.glob("*.yaml")) == ["train_config.yaml"]
    assert not (_PICK_PLACE_EXAMPLE / "pretrained").exists()
    assert not (_PICK_PLACE_EXAMPLE / "scenarios").exists()
    assert not (_PICK_PLACE_EXAMPLE / "random_start").exists()
    assert not any(_PICK_PLACE_EXAMPLE.rglob("*.sh"))


def test_public_entries_are_module_only_and_never_use_unsafe_rsl_loading() -> None:
    combined = "\n".join(path.read_text(encoding="utf-8") for path in _PICK_PLACE_EXAMPLE.glob("*.py"))
    assert "sys.path" not in combined
    assert "weights_only=False" not in combined
    assert ".load(str(" not in combined
    assert 'ROOT / "outputs" / "rl" / "pick_place"' in combined


def test_no_legacy_checkpoint_or_random_start_is_published() -> None:
    for readme in (_PICK_PLACE_EXAMPLE / "README.md", _PICK_PLACE_EXAMPLE / "README_zh.md"):
        text = readme.read_text(encoding="utf-8")
        assert "model_199" not in text
        assert "model_299_g2stable" not in text
        assert "Genesis World 1.3.1" not in text
        assert "random_start/" not in text
