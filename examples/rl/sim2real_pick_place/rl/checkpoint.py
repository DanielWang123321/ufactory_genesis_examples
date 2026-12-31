"""Safe checkpoint metadata verification and weights-only loading for Sim2Real RL checkpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import yaml

SIM2REAL_TASK_NAME = "sim2real_pick_place"
SIM2REAL_ACTION_MODE = "cartesian_xyz_and_g2_gap_delta_v1"
SIM2REAL_POLICY_OBS_DIM = 33
SIM2REAL_ACTION_DIM = 4


def meta_path_for(checkpoint_path: str | Path) -> Path:
    return Path(checkpoint_path).resolve().with_suffix(".checkpoint_meta.json")


def write_sim2real_checkpoint_meta(
    checkpoint_path: str | Path,
    *,
    resolved_config_path: str | Path,
    observation_dim: int = SIM2REAL_POLICY_OBS_DIM,
    action_dim: int = SIM2REAL_ACTION_DIM,
    action_mode: str = SIM2REAL_ACTION_MODE,
) -> Path:
    """Write metadata beside a Sim2Real RSL-RL checkpoint."""
    ckpt = Path(checkpoint_path).resolve()
    cfg_path = Path(resolved_config_path).resolve()
    if not ckpt.is_file():
        raise FileNotFoundError(f"checkpoint not found: {ckpt}")
    if not cfg_path.is_file():
        raise FileNotFoundError(f"resolved config not found: {cfg_path}")
    meta_dict = {
        "format_version": 1,
        "task": SIM2REAL_TASK_NAME,
        "framework": "rsl_rl",
        "checkpoint_file": ckpt.name,
        "config_file": cfg_path.name,
        "observation_dim": int(observation_dim),
        "action_dim": int(action_dim),
        "action_mode": str(action_mode),
    }
    target = meta_path_for(ckpt)
    target.write_text(json.dumps(meta_dict, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def validate_sim2real_checkpoint_meta(
    checkpoint_path: str | Path,
    *,
    resolved_config_path: Path | None = None,
    expected_obs_dim: int = SIM2REAL_POLICY_OBS_DIM,
    expected_action_dim: int = SIM2REAL_ACTION_DIM,
    expected_action_mode: str = SIM2REAL_ACTION_MODE,
) -> dict[str, Any]:
    """Verify checkpoint metadata before any torch deserialization."""
    ckpt = Path(checkpoint_path).resolve()
    mpath = meta_path_for(ckpt)
    if not mpath.is_file():
        raise FileNotFoundError(
            f"missing checkpoint metadata beside {ckpt.name}: {mpath}; "
            "refusing to load unverified checkpoint (generate or re-export metadata first)"
        )
    try:
        data = json.loads(mpath.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid checkpoint metadata {mpath}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"checkpoint metadata must be a JSON object: {mpath}")

    failures: list[str] = []
    version = data.get("format_version", data.get("schema_version"))
    if version != 1:
        failures.append("format_version")
    if data.get("task") != SIM2REAL_TASK_NAME:
        failures.append("task")
    if data.get("framework") != "rsl_rl":
        failures.append("framework")
    if data.get("checkpoint_file") != ckpt.name:
        failures.append("checkpoint_file")
    if data.get("observation_dim") != int(expected_obs_dim):
        failures.append("observation_dim")
    if data.get("action_dim") != int(expected_action_dim):
        failures.append("action_dim")
    actual_mode = data.get("action_mode", data.get("executor_action_contract"))
    if actual_mode != str(expected_action_mode):
        failures.append("action_mode")

    if resolved_config_path is not None:
        cfg_path = resolved_config_path.resolve()
        if not cfg_path.is_file():
            failures.append("resolved_config missing")
        elif data.get("config_file") != cfg_path.name:
            failures.append("config_file")

    if failures:
        raise ValueError(f"Sim2Real checkpoint metadata mismatch ({ckpt.name}): {', '.join(failures)}")
    return data


def validate_and_load_sim2real_checkpoint(
    checkpoint_path: str | Path,
    *,
    device: str = "cpu",
    config_override: str | Path | None = None,
    default_config_path: str | Path | None = None,
    require_resolved_config: bool = True,
    require_meta: bool = True,
    require_critic: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    """Validate config & checkpoint metadata first, then deserialize checkpoint with ``weights_only=True``."""
    ckpt = Path(checkpoint_path).resolve()
    if not ckpt.is_file():
        raise FileNotFoundError(f"checkpoint not found: {ckpt}")

    beside_cfg = ckpt.parent / "resolved_config.yaml"
    if config_override is not None:
        cfg_source = Path(config_override).resolve()
        if not cfg_source.is_file():
            raise FileNotFoundError(f"training config not found: {cfg_source}")
    elif beside_cfg.is_file():
        cfg_source = beside_cfg
    elif not require_resolved_config and default_config_path is not None:
        cfg_source = Path(default_config_path).resolve()
    else:
        raise FileNotFoundError(f"missing resolved_config.yaml beside checkpoint: {beside_cfg}")

    cfg = yaml.safe_load(cfg_source.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or "environment" not in cfg or "train" not in cfg:
        raise ValueError(f"invalid Sim2Real config structure: {cfg_source}")
    env_cfg = cfg["environment"]
    train_cfg = cfg["train"]
    actor_cfg = train_cfg.get("actor")
    if not isinstance(actor_cfg, dict) or actor_cfg.get("class_name") != "MLPModel":
        raise ValueError(f"unsupported actor class_name: {actor_cfg!r}")
    num_obs = int(env_cfg.get("num_obs", SIM2REAL_POLICY_OBS_DIM))
    num_actions = int(env_cfg.get("num_actions", SIM2REAL_ACTION_DIM))
    if num_obs != SIM2REAL_POLICY_OBS_DIM or num_actions != SIM2REAL_ACTION_DIM:
        raise ValueError(
            f"expected ({SIM2REAL_POLICY_OBS_DIM}, {SIM2REAL_ACTION_DIM}) policy I/O, got ({num_obs}, {num_actions})"
        )

    meta: dict[str, Any] | None = None
    mpath = meta_path_for(ckpt)
    if require_meta:
        # Always bind the metadata check strictly to the config file actually loaded and returned.
        meta = validate_sim2real_checkpoint_meta(
            ckpt,
            resolved_config_path=cfg_source,
            expected_obs_dim=num_obs,
            expected_action_dim=num_actions,
        )
    elif mpath.is_file() and config_override is None and cfg_source == beside_cfg:
        meta = validate_sim2real_checkpoint_meta(
            ckpt,
            resolved_config_path=cfg_source,
            expected_obs_dim=num_obs,
            expected_action_dim=num_actions,
        )

    ckpt_data = torch.load(str(ckpt), map_location=device, weights_only=True)
    if not isinstance(ckpt_data, dict):
        raise ValueError(f"Sim2Real checkpoint payload must be a dict: {ckpt}")
    if "actor_state_dict" not in ckpt_data:
        raise KeyError(f"checkpoint missing 'actor_state_dict': {ckpt}")
    if require_critic and "critic_state_dict" not in ckpt_data:
        raise KeyError(f"checkpoint missing 'critic_state_dict': {ckpt}")
    return ckpt_data, cfg, meta
