"""Strict pick-place RL task configuration, runtime override, and checkpoint contract tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from ufactory.config import load_runtime_config
from ufactory.training import load_training_recipe

from examples.rl.pick_place.config import (
    PICK_PLACE_RL_NOSLIP_ITERATIONS,
    build_pick_place_task_configs,
    load_pick_place_rl_runtime_config,
    validate_pick_place_contact_force_sensor_config,
)

GRASP_RECIPE = Path(__file__).resolve().parents[3] / "examples" / "rl" / "pick_place" / "recipe.yaml"


def _yaml(value: object) -> str:
    return yaml.safe_dump(value, sort_keys=False)


def test_pick_place_binds_the_resolved_runtime_hash() -> None:
    pytest.importorskip("trimesh")
    grasp_env, _reward, _robot = build_pick_place_task_configs("xarm6", recipe_path=GRASP_RECIPE)

    rl_config = load_pick_place_rl_runtime_config("xarm6")
    assert grasp_env["runtime_config_sha256"] == rl_config.sha256
    assert grasp_env["noslip_iterations"] == rl_config.simulation.noslip_iterations == PICK_PLACE_RL_NOSLIP_ITERATIONS
    assert rl_config.sha256 == load_runtime_config("xarm6", task="pick_place").sha256
    assert grasp_env["num_obs"] == 70
    assert grasp_env["num_actions"] == 4
    assert grasp_env["spawn_xy_lower"] == pytest.approx([0.30, -0.20])
    assert grasp_env["spawn_xy_upper"] == pytest.approx([0.50, 0.20])
    assert grasp_env["workspace_lower"] == pytest.approx([0.10, -0.35, -0.02])
    assert grasp_env["workspace_upper"] == pytest.approx([0.65, 0.35, 0.55])


def test_pick_place_rl_rejects_non_xarm6_robots() -> None:
    with pytest.raises(ValueError, match="only xArm6"):
        build_pick_place_task_configs("lite6", recipe_path=GRASP_RECIPE)


@pytest.mark.parametrize(
    "override",
    [
        {"arm": {"kp": [1] * 6}},
        {"robot": {"urdf": "xarm6_1305.urdf"}},
        {"task": {"parameters": {"default_ee_position_m": [0.3, 0.0, 0.25]}}},
        {"task": {"parameters": {"object_size_m": [0.04] * 3}}},
        {"task": {"parameters": {"fixed_object_position_m": [0.3, 0.1, 0.015]}}},
        {"task": {"parameters": {"episode_length_s": 12}}},
        {"simulation": {"noslip_iterations": 5}},
        {"simulation": {"g2": {"position_mm": 10}}},
    ],
)
def test_pick_place_rejects_unused_runtime_overrides(tmp_path: Path, override: dict) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(_yaml({"format_version": 1, **override}), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported pick-place RL runtime override"):
        load_pick_place_rl_runtime_config("xarm6", config_path=path)


@pytest.mark.parametrize(
    "field,value", [("randomize_target", True), ("fixed_demo_layout", False), ("base_pos", [1, 0, 0])]
)
def test_pick_place_rejects_unused_recipe_fields(tmp_path: Path, field: str, value: object) -> None:
    recipe = load_training_recipe(GRASP_RECIPE)
    recipe["environment"][field] = value
    path = tmp_path / "recipe.yaml"
    path.write_text(_yaml(recipe), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported pick-place RL environment fields"):
        build_pick_place_task_configs("xarm6", recipe_path=path)


def test_pick_place_supported_overrides_reach_the_environment(tmp_path: Path) -> None:
    pytest.importorskip("trimesh")
    path = tmp_path / "runtime.yaml"
    path.write_text(
        _yaml(
            {
                "format_version": 1,
                "task": {"parameters": {"object_mass_kg": 0.02, "workspace_upper_m": [0.6, 0.35, 0.55]}},
                "gripper": {"damping": 0.2, "frictionloss": 0.1},
                "simulation": {"g2": {"speed_percent": 90, "force_percent": 80}},
            }
        ),
        encoding="utf-8",
    )
    env, _, robot = build_pick_place_task_configs("xarm6", recipe_path=GRASP_RECIPE, runtime_config_path=path)
    assert env["obj_mass_kg"] == 0.02
    assert env["workspace_upper"] == [0.6, 0.35, 0.55]
    assert env["g2"] == {"speed_percent": 90, "force_percent": 80}
    assert robot == {"gripper_damping": 0.2, "gripper_frictionloss": 0.1}
    assert not {"table_height", "obj_size", "obj_spawn_lower", "fixed_obj_pos", "default_ee_pos"} & env.keys()


def test_pick_place_optional_contact_force_sensor_config(tmp_path: Path) -> None:
    pytest.importorskip("trimesh")
    recipe = load_training_recipe(GRASP_RECIPE)

    recipe["environment"]["contact_force_sensor"] = {}
    empty_path = tmp_path / "empty_sensor.yaml"
    empty_path.write_text(_yaml(recipe), encoding="utf-8")
    env_empty, _, _ = build_pick_place_task_configs("xarm6", recipe_path=empty_path)
    assert "contact_force_sensor" not in env_empty

    recipe["environment"]["contact_force_sensor"] = {"delay": 0.02, "noise": 0.05}
    noisy_path = tmp_path / "noisy_sensor.yaml"
    noisy_path.write_text(_yaml(recipe), encoding="utf-8")
    env_noisy, _, _ = build_pick_place_task_configs("xarm6", recipe_path=noisy_path)
    assert env_noisy["contact_force_sensor"] == {"delay": 0.02, "noise": 0.05}

    recipe["environment"]["contact_force_sensor"] = {
        "delay": 0.02,
        "jitter": 0.02,
        "bias": [-0.1, 0.0, 0.2],
        "noise": [0.01, 0.02, 0.03],
        "random_walk": 0.005,
        "resolution": [0.001, 0.001, 0.002],
    }
    full_path = tmp_path / "full_sensor.yaml"
    full_path.write_text(_yaml(recipe), encoding="utf-8")
    env_full, _, _ = build_pick_place_task_configs("xarm6", recipe_path=full_path)
    assert env_full["contact_force_sensor"] == {
        "delay": 0.02,
        "jitter": 0.02,
        "bias": [-0.1, 0.0, 0.2],
        "noise": [0.01, 0.02, 0.03],
        "random_walk": 0.005,
        "resolution": [0.001, 0.001, 0.002],
    }
    assert validate_pick_place_contact_force_sensor_config({"bias": -0.2}) == {"bias": -0.2}

    recipe["environment"]["contact_force_sensor"] = "invalid"
    bad_path = tmp_path / "bad_sensor.yaml"
    bad_path.write_text(_yaml(recipe), encoding="utf-8")
    with pytest.raises(ValueError, match="contact_force_sensor must be a mapping"):
        build_pick_place_task_configs("xarm6", recipe_path=bad_path)


@pytest.mark.parametrize(
    "opts,expected_field",
    [
        ({"history_length": 2}, "history_length"),
        ({"max_force": 0.03}, "max_force"),
        ({"min_force": 0.4}, "min_force"),
        ({"filter_link_idx": []}, "filter_link_idx"),
        ({"noise": -0.05}, "noise"),
        ({"random_walk": -0.01}, "random_walk"),
        ({"resolution": -0.01}, "resolution"),
        ({"delay": -0.02}, "delay"),
        ({"jitter": -0.01}, "jitter"),
        ({"noise": [0.1, -0.1, 0.1]}, "noise"),
        ({"noise": [0.1, 0.2]}, "noise"),
        ({"bias": [0.1, 0.2, 0.3, 0.4]}, "bias"),
        ({"delay": True}, "delay"),
        ({"bias": False}, "bias"),
        ({"noise": [0.1, True, 0.2]}, "noise"),
        ({"delay": 0.0, "jitter": 0.01}, "jitter"),
        ({"delay": 0.04, "jitter": 0.03}, "jitter"),
    ],
)
def test_pick_place_rejects_invalid_contact_force_sensor_options(
    tmp_path: Path, opts: dict, expected_field: str
) -> None:
    pytest.importorskip("trimesh")
    recipe = load_training_recipe(GRASP_RECIPE)
    recipe["environment"]["contact_force_sensor"] = opts
    path = tmp_path / "invalid_sensor.yaml"
    path.write_text(_yaml(recipe), encoding="utf-8")
    with pytest.raises(ValueError, match=expected_field):
        build_pick_place_task_configs("xarm6", recipe_path=path)


@pytest.mark.parametrize(
    "opts,expected_field",
    [
        ({"delay": float("nan")}, "delay"),
        ({"noise": float("inf")}, "noise"),
        ({"bias": [0.0, float("-inf"), 0.0]}, "bias"),
    ],
)
def test_pick_place_sensor_validator_rejects_non_finite_values(opts: dict, expected_field: str) -> None:
    with pytest.raises(ValueError, match=expected_field):
        validate_pick_place_contact_force_sensor_config(opts, ctrl_dt=0.02)


def test_pick_place_sb3_gamma_must_match_reward_gamma(tmp_path: Path) -> None:
    pytest.importorskip("trimesh")

    recipe = load_training_recipe(GRASP_RECIPE)
    recipe["train"]["sb3"] = {"ppo": {"gamma": 0.99}}
    bad_ppo = tmp_path / "bad_ppo.yaml"
    bad_ppo.write_text(_yaml(recipe), encoding="utf-8")
    with pytest.raises(ValueError, match="SB3 PPO gamma"):
        build_pick_place_task_configs("xarm6", recipe_path=bad_ppo)

    recipe["train"]["sb3"] = {"algorithm": "SAC", "sac": {"gamma": 0.99}}
    bad_sac = tmp_path / "bad_sac.yaml"
    bad_sac.write_text(_yaml(recipe), encoding="utf-8")
    with pytest.raises(ValueError, match="SB3 SAC gamma"):
        build_pick_place_task_configs("xarm6", recipe_path=bad_sac)

    recipe["train"]["sb3"] = {"algorithm": "SAC", "sac": {"gamma": 0.995}}
    ok_sac = tmp_path / "ok_sac.yaml"
    ok_sac.write_text(_yaml(recipe), encoding="utf-8")
    pp_env, _, _ = build_pick_place_task_configs("xarm6", recipe_path=ok_sac)
    assert pp_env["reward_gamma"] == pytest.approx(0.995)


def test_pick_place_provenance_matches_runtime_contract_keys(tmp_path: Path) -> None:
    import hashlib
    import json

    from ufactory.training import (
        load_training_config,
        runtime_env_contract,
        write_run_provenance,
        write_training_config,
    )

    from examples.rl.pick_place.config import PICK_PLACE_RUNTIME_ENV_CONTRACT_KEYS

    pytest.importorskip("trimesh")
    pp_env, pp_reward, pp_robot = build_pick_place_task_configs("xarm6", recipe_path=GRASP_RECIPE)
    cfg_path = tmp_path / "config.yaml"
    write_training_config(
        cfg_path,
        task="pick_place",
        robot_key="xarm6_1305",
        env=pp_env,
        reward=pp_reward,
        robot=pp_robot,
        train={"seed": 1},
    )
    artifact = load_training_config(cfg_path)
    prov_path = tmp_path / "provenance.json"
    write_run_provenance(
        prov_path,
        training_config=artifact,
        source_paths=[cfg_path],
        runtime_env_keys=PICK_PLACE_RUNTIME_ENV_CONTRACT_KEYS,
    )
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    expected_contract = runtime_env_contract(artifact["env"], keys=PICK_PLACE_RUNTIME_ENV_CONTRACT_KEYS)
    expected_hash = hashlib.sha256(
        json.dumps(expected_contract, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert prov["runtime_env_contract_sha256"] == expected_hash


def test_pick_place_provenance_sources_include_custom_recipe_and_runtime_sources(tmp_path: Path) -> None:
    import ufactory
    from ufactory.config import discover_asset_locator, resolve_runtime_config_sources

    from examples.rl.pick_place.train import _provenance_sources

    custom_recipe = tmp_path / "custom_recipe.yaml"
    custom_recipe.write_text(GRASP_RECIPE.read_text(encoding="utf-8"), encoding="utf-8")
    runtime_cfg = load_pick_place_rl_runtime_config("xarm6")
    sources = _provenance_sources(
        Path(ufactory.__file__).resolve().parent,
        recipe_path=custom_recipe,
        runtime_config=runtime_cfg,
    )
    assert custom_recipe.resolve() in sources
    for rt_src in resolve_runtime_config_sources(runtime_cfg, discover_asset_locator()):
        assert rt_src.resolve() in sources
