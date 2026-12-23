"""Configuration, control limits, and checkpoint contract validation for the reach RL task."""

from __future__ import annotations

import math
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

from ufactory.config import load_runtime_config
from ufactory.robots.paths import robot_urdf
from ufactory.robots.registry import robot_cli_choices
from ufactory.training import ArtifactError, CheckpointManifest, load_training_recipe

REACH_ENV_VERSION = 3
REACH_SUCCESS_DISTANCE_M = 0.005
REACH_ACTION_CONTRACT = "normalized_joint_position_delta"
REACH_RL_ROBOTS = tuple(robot_cli_choices())

REACH_RUNTIME_ENV_CONTRACT_KEYS: tuple[str, ...] = (
    "task_name",
    "env_version",
    "num_obs",
    "num_actions",
    "episode_length_s",
    "ctrl_dt",
    "sim_rate_hz",
    "success_distance_m",
    "action_scale",
    "action_clip",
    "servo_speed_rad_s",
    "max_joint_delta_rad",
    "target_pos_lower",
    "target_pos_upper",
    "substeps",
    "constraint_solver",
    "solver_iterations",
    "noslip_iterations",
    "friction_cone",
    "contact_resolution",
    "constraint_time_constant_s",
    "use_gjk_collision",
)


def effective_max_joint_delta_rad(
    *,
    action_scale: float,
    action_clip: float,
    ctrl_dt: float | None = None,
    servo_speed_rad_s: float | None = None,
    max_joint_delta_rad: float | None = None,
) -> float:
    """Per-step joint increment limit after scaling and the servo speed cap."""

    values = [action_scale, action_clip, ctrl_dt, servo_speed_rad_s, max_joint_delta_rad]
    if any(value is not None and (not math.isfinite(value) or value <= 0.0) for value in values):
        raise ValueError("reach control limits must be finite and positive")
    action_bound = float(action_scale) * float(action_clip)
    candidates = [action_bound]
    if ctrl_dt is not None and servo_speed_rad_s is not None:
        candidates.append(abs(float(servo_speed_rad_s)) * abs(float(ctrl_dt)))
    if max_joint_delta_rad is not None:
        candidates.append(abs(float(max_joint_delta_rad)))
    limit = min(candidates)
    if limit <= 0.0:
        raise ValueError(f"max joint delta must be positive, got {limit}")
    return float(limit)


def build_reach_task_configs(
    robot: str,
    *,
    recipe_path: str | Path,
    runtime_config_path: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Resolve the bare-arm reach task for any supported UFACTORY robot."""

    if robot not in REACH_RL_ROBOTS:
        raise ValueError(f"unsupported reach RL robot {robot!r}; expected one of {REACH_RL_ROBOTS}")
    config = load_runtime_config(robot, task="reach", config_path=runtime_config_path)
    params = config.task.parameters
    if float(params["success_distance_m"]) != REACH_SUCCESS_DISTANCE_M:
        raise ValueError("reach success_distance_m must be 0.005 (5 mm)")
    recipe = load_training_recipe(recipe_path)
    env_cfg = deepcopy(recipe["environment"])
    ctrl_dt = float(params["control_dt_s"])
    action_scale = float(params["action_scale_rad"])
    action_clip = float(params["action_clip"])
    servo_speed = float(params["servo_speed_rad_s"])
    max_joint_delta = effective_max_joint_delta_rad(
        action_scale=action_scale,
        action_clip=action_clip,
        ctrl_dt=ctrl_dt,
        servo_speed_rad_s=servo_speed,
    )
    num_obs = int(config.robot.dof) * 3 + 6
    num_actions = int(config.robot.dof)
    if "num_obs" in env_cfg and int(env_cfg["num_obs"]) != num_obs:
        raise ValueError(f"reach recipe num_obs must be {num_obs}, got {env_cfg['num_obs']}")
    if "num_actions" in env_cfg and int(env_cfg["num_actions"]) != num_actions:
        raise ValueError(f"reach recipe num_actions must be {num_actions}, got {env_cfg['num_actions']}")
    env_cfg.update(
        {
            "task_name": "reach",
            "env_version": REACH_ENV_VERSION,
            "num_obs": num_obs,
            "num_actions": num_actions,
            "runtime_config_sha256": config.sha256,
            "episode_length_s": float(params["episode_length_s"]),
            "ctrl_dt": ctrl_dt,
            "sim_rate_hz": float(config.simulation.rate_hz),
            "success_distance_m": float(params["success_distance_m"]),
            "action_scale": action_scale,
            "action_clip": action_clip,
            "servo_speed_rad_s": servo_speed,
            "max_joint_delta_rad": max_joint_delta,
            "target_pos_lower": list(params["target_position_lower_m"]),
            "target_pos_upper": list(params["target_position_upper_m"]),
            "substeps": int(config.simulation.substeps),
            "constraint_solver": config.simulation.constraint_solver,
            "solver_iterations": config.simulation.solver_iterations,
            "noslip_iterations": config.simulation.noslip_iterations,
            "friction_cone": config.simulation.friction_cone,
            "contact_resolution": config.simulation.contact_resolution,
            "constraint_time_constant_s": config.simulation.constraint_time_constant_s,
            "use_gjk_collision": config.simulation.use_gjk_collision,
        }
    )
    joint_dyn = config.arm.resolve_joint_dynamics()
    robot_cfg: dict[str, Any] = {
        "robot_key": config.robot.key,
        "urdf_path": robot_urdf(config.robot.key, config.robot.urdf, ft_sensor=config.robot.ft_sensor),
        "base_pos": [0.0, 0.0, 0.0],
        "ee_link_name": config.robot.ee_link,
        "joint_names": list(config.robot.joint_names),
        "default_qpos": list(config.arm.default_qpos_rad),
        "kp": list(config.arm.kp),
        "kv": list(config.arm.kv),
        "force_lower": list(config.arm.force_lower_nm),
        "force_upper": list(config.arm.force_upper_nm),
        "dynamics_profile": config.arm.dynamics_profile,
    }
    if joint_dyn is not None:
        robot_cfg["armature"] = list(joint_dyn.armature)
        robot_cfg["damping"] = list(joint_dyn.damping)
        robot_cfg["frictionloss"] = list(joint_dyn.frictionloss)
    return env_cfg, deepcopy(recipe["reward"]), robot_cfg


def validate_reach_checkpoint_contract(
    config: Mapping[str, Any],
    manifest: CheckpointManifest,
) -> None:
    """Enforce reach v3 environment version, action contract, and 5 mm success threshold."""

    env = config["env"]
    if config.get("task") == "reach":
        if env.get("env_version") != REACH_ENV_VERSION:
            raise ArtifactError(
                "reach environment version changed (3 * dof + 6 observations, accumulated commands); retrain the policy"
            )
        if manifest.executor_action_contract != REACH_ACTION_CONTRACT:
            raise ArtifactError(
                f"checkpoint artifact mismatch: reach action contract must be {REACH_ACTION_CONTRACT!r}, "
                f"got {manifest.executor_action_contract!r}"
            )
        if env.get("success_distance_m") != REACH_SUCCESS_DISTANCE_M:
            raise ArtifactError("checkpoint artifact mismatch: reach success_distance_m (5 mm required)")
