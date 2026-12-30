"""Configuration, contract constants, and task-level checkpoint validation for pick-place RL."""

from __future__ import annotations

import math
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

from ufactory.config import ConfigError, load_runtime_config
from ufactory.config.models import G2_PHYSICS_PROFILE
from ufactory.training import ArtifactError, CheckpointManifest, load_training_recipe

PICK_PLACE_ENV_VERSION = 5
PICK_PLACE_NUM_OBS = 70
PICK_PLACE_NUM_ACTIONS = 4
PICK_PLACE_CONTROL = "cartesian_and_g2_gap_increment"
PICK_PLACE_ACTION_CONTRACT = "cartesian_and_g2_gap_delta_v5"
PICK_PLACE_RL_ROBOTS = ("xarm6", "xarm6_1305")
# RL keeps the post-solve no-slip PGS pass off (noslip_iterations=5 slows a 512-env
# batch ~3.5x on an RTX 5090). Tangential contact stability is handled directly by
# the elliptic Signorini Newton solver configuration.
PICK_PLACE_RL_NOSLIP_ITERATIONS = 0

PICK_PLACE_RUNTIME_ENV_CONTRACT_KEYS: tuple[str, ...] = (
    "runtime_config_sha256",
    "physics_profile",
    "g2",
    "g2_physics",
    "episode_length_s",
    "ctrl_dt",
    "sim_rate_hz",
    "spawn_xy_lower",
    "spawn_xy_upper",
    "workspace_lower",
    "workspace_upper",
    "place_success_dist_m",
    "success_hold_steps",
    "substeps",
    "constraint_solver",
    "solver_iterations",
    "noslip_iterations",
    "friction_cone",
    "contact_resolution",
    "constraint_time_constant_s",
    "use_gjk_collision",
    "obj_mass_kg",
    "task_name",
    "env_version",
    "num_obs",
    "num_actions",
    "control",
    "action_scale",
    "action_clip",
    "gap_action_scale",
    "setpoint_leash_m",
    "pre_grasp_gap_m",
    "close_floor_gap_m",
    "reward_gamma",
    "place_clearance_m",
    "release_max_height_m",
    "press_limit_m",
    "near_table_m",
    "max_near_table_descent_m_s",
    "table_overload_margin_n",
    "drag_limit_m",
    "tilt_limit_deg",
    "contact_force_sensor",
)

PICK_PLACE_CONTACT_FORCE_SENSOR_FIELDS = frozenset(
    {
        "delay",
        "jitter",
        "noise",
        "bias",
        "random_walk",
        "resolution",
    }
)
_SCALAR_NONNEGATIVE_SENSOR_FIELDS = frozenset({"delay", "jitter"})
_VECTOR3_NONNEGATIVE_SENSOR_FIELDS = frozenset({"noise", "random_walk", "resolution"})
_VECTOR3_SIGNED_SENSOR_FIELDS = frozenset({"bias"})

_PICK_PLACE_RUNTIME_OVERRIDES = frozenset(
    {
        "task.parameters.control_dt_s",
        "task.parameters.workspace_lower_m",
        "task.parameters.workspace_upper_m",
        "task.parameters.object_mass_kg",
        "gripper.damping",
        "gripper.frictionloss",
        "simulation.substeps",
        "simulation.constraint_solver",
        "simulation.solver_iterations",
        "simulation.friction_cone",
        "simulation.contact_resolution",
        "simulation.constraint_time_constant_s",
        "simulation.use_gjk_collision",
        "simulation.g2.speed_percent",
        "simulation.g2.force_percent",
    }
)
_PICK_PLACE_RECIPE_FIELDS = frozenset(
    {
        "task_name",
        "env_version",
        "num_envs",
        "num_obs",
        "num_actions",
        "control",
        "genesis_performance_mode",
        "high_fidelity",
        "action_scale",
        "action_clip",
        "gap_action_scale",
        "setpoint_leash_m",
        "pre_grasp_gap_m",
        "close_floor_gap_m",
        "reward_gamma",
        "place_clearance_m",
        "release_max_height_m",
        "press_limit_m",
        "near_table_m",
        "max_near_table_descent_m_s",
        "table_overload_margin_n",
        "place_success_dist_m",
        "drag_limit_m",
        "tilt_limit_deg",
        "success_hold_steps",
        "contact_force_sensor",
    }
)

# Fixed scene in robot-base coordinates, shared by configuration and metrics.
SPAWN_X, SPAWN_Y = 0.300, 0.000
SPAWN_XY_LOWER = (0.300, -0.200)
SPAWN_XY_UPPER = (0.500, 0.200)
TARGET_X, TARGET_Y = 0.300, 0.300
CUBE_SIZE = 0.030
CUBE_REST_Z = CUBE_SIZE / 2
SAFE_LIFT_Z = 0.080
PRE_LIFT_PAD_FLOOR_Z = 0.02908
TOUCHDOWN_REF_MARGIN_Z = 0.0022
HOME_EE_POS = (0.30, 0.0, 0.30)
TABLE_SIZE = (0.60, 0.90, 0.04)
TABLE_POS = (0.35, 0.15, -0.02)
TARGET_PAD_SIZE = (0.05, 0.05, 0.001)
TARGET_PAD_POS = (TARGET_X, TARGET_Y, 0.0005)
PICK_PLACE_ROBOT = "xarm6"
# xArm6 + Gripper G2 with STL visuals, composed at runtime (see ufactory.robots.assembly).
PICK_PLACE_URDF = "assembly:gripper_g2:stl"


def _parse_sensor_float(value: Any, *, field: str, allow_negative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{field} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite")
    if not allow_negative and number < 0.0:
        raise ValueError(f"{field} must be non-negative")
    return number


def validate_pick_place_contact_force_sensor_config(
    raw: Any,
    *,
    ctrl_dt: float | None = None,
) -> dict[str, float | list[float]]:
    """Validate and normalize pick-place ``contact_force_sensor`` options."""

    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError("pick-place contact_force_sensor must be a mapping when set")

    unsupported = sorted(str(key) for key in raw if key not in PICK_PLACE_CONTACT_FORCE_SENSOR_FIELDS)
    if unsupported:
        raise ValueError(f"unsupported pick-place contact_force_sensor fields: {', '.join(unsupported)}")

    validated: dict[str, float | list[float]] = {}
    for key, value in raw.items():
        key_str = str(key)
        field = f"pick-place contact_force_sensor.{key_str}"
        if key_str in _SCALAR_NONNEGATIVE_SENSOR_FIELDS:
            validated[key_str] = _parse_sensor_float(value, field=field, allow_negative=False)
        elif key_str in _VECTOR3_NONNEGATIVE_SENSOR_FIELDS or key_str in _VECTOR3_SIGNED_SENSOR_FIELDS:
            allow_negative = key_str in _VECTOR3_SIGNED_SENSOR_FIELDS
            if isinstance(value, list | tuple):
                if len(value) != 3:
                    raise ValueError(f"{field} sequence must have length 3")
                validated[key_str] = [
                    _parse_sensor_float(item, field=field, allow_negative=allow_negative) for item in value
                ]
            else:
                validated[key_str] = _parse_sensor_float(value, field=field, allow_negative=allow_negative)
        else:
            raise ValueError(f"unsupported pick-place contact_force_sensor field: {key_str}")

    delay_val = validated.get("delay")
    jitter_val = validated.get("jitter")
    delay = delay_val if isinstance(delay_val, float) else 0.0
    jitter = jitter_val if isinstance(jitter_val, float) else 0.0
    if jitter > delay:
        raise ValueError(f"pick-place contact_force_sensor.jitter ({jitter}) must not exceed delay ({delay})")
    if ctrl_dt is not None and jitter > float(ctrl_dt):
        raise ValueError(
            f"pick-place contact_force_sensor.jitter ({jitter}) must not exceed ctrl_dt ({float(ctrl_dt)})"
        )
    return validated


def _validate_pick_place_runtime_overrides(config_path: str | Path | None) -> None:
    if config_path is None:
        return
    import yaml

    try:
        override = yaml.safe_load(Path(config_path).expanduser().read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read pick-place RL runtime configuration: {exc}") from exc
    if not isinstance(override, dict) or override.get("format_version") != 1:
        raise ConfigError("pick-place RL runtime configuration requires format_version 1")

    def validate(mapping: dict[str, Any], prefix: str = "") -> None:
        for key, value in mapping.items():
            if not prefix and key == "format_version":
                continue
            field = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, dict):
                if not any(allowed.startswith(field + ".") for allowed in _PICK_PLACE_RUNTIME_OVERRIDES):
                    raise ConfigError(f"unsupported pick-place RL runtime override: {field}")
                validate(value, field)
            elif field not in _PICK_PLACE_RUNTIME_OVERRIDES:
                raise ConfigError(f"unsupported pick-place RL runtime override: {field}")

    validate(override)


def load_pick_place_rl_runtime_config(robot: str, *, config_path: str | Path | None = None) -> Any:
    """Resolve the runtime configuration shared by pick-place RL training and evaluation."""

    _validate_pick_place_runtime_overrides(config_path)
    return load_runtime_config(
        robot,
        task="pick_place",
        config_path=config_path,
        overrides={
            "simulation.noslip_iterations": PICK_PLACE_RL_NOSLIP_ITERATIONS,
        },
    )


def build_pick_place_task_configs(
    robot: str,
    *,
    recipe_path: str | Path,
    runtime_config_path: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Resolve the retained xArm6 + Gripper G2 pick-place RL task."""

    from ufactory.simulation import G2_PHYSICS_PROFILE as sim_g2_profile
    from ufactory.simulation.g2_model import g2_physics_summary

    if robot not in PICK_PLACE_RL_ROBOTS:
        raise ValueError("the pick-place RL environment supports only xArm6 + Gripper G2")
    config = load_pick_place_rl_runtime_config(robot, config_path=runtime_config_path)
    if config.gripper is None or config.gripper.adapter != "g2":
        raise ValueError("the pick-place RL environment requires Gripper G2")
    params = config.task.parameters
    recipe = load_training_recipe(recipe_path)
    env_cfg = deepcopy(recipe["environment"])
    unsupported = sorted(set(env_cfg) - _PICK_PLACE_RECIPE_FIELDS)
    if unsupported:
        raise ValueError(f"unsupported pick-place RL environment fields: {', '.join(unsupported)}")
    if env_cfg.get("task_name", "pick_place") != "pick_place" or (
        env_cfg.get("env_version"),
        env_cfg.get("num_obs"),
        env_cfg.get("num_actions"),
        env_cfg.get("control"),
    ) != (PICK_PLACE_ENV_VERSION, PICK_PLACE_NUM_OBS, PICK_PLACE_NUM_ACTIONS, PICK_PLACE_CONTROL):
        raise ValueError(
            f"pick-place v{PICK_PLACE_ENV_VERSION} requires 70 observations and 4 continuous command increments"
        )
    env_cfg["task_name"] = "pick_place"
    sensor_cfg = validate_pick_place_contact_force_sensor_config(
        env_cfg.get("contact_force_sensor"),
        ctrl_dt=float(params["control_dt_s"]),
    )
    if sensor_cfg:
        env_cfg["contact_force_sensor"] = sensor_cfg
    else:
        env_cfg.pop("contact_force_sensor", None)
    if float(env_cfg.get("reward_gamma", 0.995)) != float(recipe["train"]["algorithm"]["gamma"]):
        raise ValueError("pick-place reward_gamma must match PPO gamma for potential shaping")
    sb3_cfg = recipe["train"].get("sb3")
    if isinstance(sb3_cfg, dict):
        sb3_algo = str(sb3_cfg.get("algorithm", "PPO")).strip().upper()
        algo_cfg = sb3_cfg.get("ppo") if sb3_algo == "PPO" else (sb3_cfg.get("sac") if sb3_algo == "SAC" else None)
        sb3_gamma = algo_cfg.get("gamma", sb3_cfg.get("gamma")) if isinstance(algo_cfg, dict) else sb3_cfg.get("gamma")
        if sb3_gamma is not None and float(env_cfg.get("reward_gamma", 0.995)) != float(sb3_gamma):
            raise ValueError(f"pick-place reward_gamma must match SB3 {sb3_algo} gamma for potential shaping")
    for key in ("place_clearance_m", "release_max_height_m", "press_limit_m"):
        if float(env_cfg.get(key, 0.0)) <= 0.0:
            raise ValueError(f"pick-place v{PICK_PLACE_ENV_VERSION} requires positive {key}")
    env_cfg.update(
        {
            "runtime_config_sha256": config.sha256,
            "physics_profile": sim_g2_profile,
            "g2": {
                "speed_percent": config.simulation.g2.speed_percent,
                "force_percent": config.simulation.g2.force_percent,
            },
            "g2_physics": g2_physics_summary(simulation=config.simulation, rate_hz=float(config.simulation.rate_hz)),
            "episode_length_s": float(params["episode_length_s"]),
            "ctrl_dt": float(params["control_dt_s"]),
            "sim_rate_hz": float(config.simulation.rate_hz),
            "spawn_xy_lower": list(SPAWN_XY_LOWER),
            "spawn_xy_upper": list(SPAWN_XY_UPPER),
            "workspace_lower": list(params["workspace_lower_m"]),
            "workspace_upper": list(params["workspace_upper_m"]),
            "substeps": int(config.simulation.substeps),
            "constraint_solver": config.simulation.constraint_solver,
            "solver_iterations": config.simulation.solver_iterations,
            "noslip_iterations": config.simulation.noslip_iterations,
            "friction_cone": config.simulation.friction_cone,
            "contact_resolution": config.simulation.contact_resolution,
            "constraint_time_constant_s": config.simulation.constraint_time_constant_s,
            "use_gjk_collision": config.simulation.use_gjk_collision,
            "obj_mass_kg": float(params["object_mass_kg"]),
        }
    )
    robot_cfg = {
        "gripper_damping": config.gripper.damping,
        "gripper_frictionloss": config.gripper.frictionloss,
    }
    return env_cfg, deepcopy(recipe["reward"]), robot_cfg


def validate_pick_place_checkpoint_contract(
    config: Mapping[str, Any],
    manifest: CheckpointManifest,
) -> None:
    """Enforce pick-place v5 action contract and G2 physics profile on checkpoints."""

    env = config["env"]
    if config.get("task") == "pick_place":
        if env.get("env_version") != PICK_PLACE_ENV_VERSION:
            raise ArtifactError(
                "pick-place environment v5 switched contact reads to native ContactForce sensors; retrain the policy"
            )
        if manifest.executor_action_contract != PICK_PLACE_ACTION_CONTRACT:
            raise ArtifactError("checkpoint artifact mismatch: pick-place v5 action contract (retrain the policy)")
        if env.get("physics_profile") != G2_PHYSICS_PROFILE:
            raise ArtifactError("checkpoint artifact mismatch: G2 physics version (retrain the policy)")
