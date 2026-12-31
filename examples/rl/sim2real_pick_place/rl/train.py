#!/usr/bin/env python3
"""Standalone Asymmetric PPO training CLI for Force-Free Sim2Real pick-and-place."""

from __future__ import annotations

import argparse
import json
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
import yaml
from rsl_rl.runners import OnPolicyRunner

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ufactory.training.rsl_rl import RslRlVecEnvWrapper

from examples.rl.sim2real_pick_place.camera_spec import SUPPORTED_CAMERAS
from examples.rl.sim2real_pick_place.gripper_spec import DEFAULT_GRIPPER, SUPPORTED_GRIPPERS
from examples.rl.sim2real_pick_place.rl.checkpoint import write_sim2real_checkpoint_meta
from examples.rl.sim2real_pick_place.rl.env import DEFAULT_TRAIN_CONFIG_PATH, Sim2RealBoxPickPlaceEnv


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-config", type=Path, default=DEFAULT_TRAIN_CONFIG_PATH)
    parser.add_argument("--gripper", choices=SUPPORTED_GRIPPERS, default=None)
    parser.add_argument("--camera", choices=SUPPORTED_CAMERAS, default=None)
    parser.add_argument("--gripper-speed-percent", type=float, default=None)
    parser.add_argument("--gripper-force-percent", type=float, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--max-iterations", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--dr", dest="dr", action="store_true", default=True, help="Enable domain randomization")
    parser.add_argument("--no-dr", dest="dr", action="store_false", help="Disable domain randomization")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    raw_cfg = yaml.safe_load(args.train_config.read_text(encoding="utf-8"))
    env_cfg = dict(raw_cfg["environment"])
    reward_cfg = dict(raw_cfg["reward"])
    train_cfg = deepcopy(raw_cfg["train"])

    num_envs = int(args.num_envs if args.num_envs is not None else env_cfg["num_envs"])
    max_iterations = int(
        args.max_iterations if args.max_iterations is not None else train_cfg["runner"]["max_iterations"]
    )
    if num_envs < 1:
        raise SystemExit("--num-envs must be >= 1")
    if max_iterations < 1:
        raise SystemExit("--max-iterations must be >= 1")
    train_cfg["seed"] = int(args.seed)
    train_cfg["runner"]["max_iterations"] = max_iterations

    ts = time.strftime("%Y%m%d_%H%M%S")
    default_out = REPO_ROOT / "outputs/rl" / f"s{args.seed}_{'dr' if args.dr else 'nodr'}_{ts}"
    out_dir = (args.out_dir or default_out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.reset_peak_memory_stats()

    resolved_gripper = args.gripper if args.gripper is not None else str(env_cfg.get("gripper", DEFAULT_GRIPPER))
    t_start = time.monotonic()
    env = Sim2RealBoxPickPlaceEnv(
        num_envs=num_envs,
        train_config_path=args.train_config,
        env_cfg=env_cfg,
        reward_cfg=reward_cfg,
        gripper=resolved_gripper,
        camera=args.camera,
        gripper_speed_percent=args.gripper_speed_percent,
        gripper_force_percent=args.gripper_force_percent,
        dr_enabled=bool(args.dr),
        device=args.device,
        seed=int(args.seed),
    )
    vec_env = RslRlVecEnvWrapper(env)
    runner = OnPolicyRunner(vec_env, train_cfg, log_dir=str(out_dir), device=str(env.device))
    cold_start_s = time.monotonic() - t_start

    # Save resolved config next to checkpoints for reproducibility.
    resolved = {
        "environment": {
            **env_cfg,
            "gripper": env.gripper_name,
            "camera": env.camera_name,
            "gripper_speed_percent": env.gripper_speed_percent,
            "gripper_force_percent": env.gripper_force_percent,
            "num_envs": num_envs,
            "dr_enabled": bool(args.dr),
        },
        "reward": reward_cfg,
        "train": train_cfg,
        "cold_start_s": round(cold_start_s, 3),
    }
    resolved_cfg_path = out_dir / "resolved_config.yaml"
    resolved_cfg_path.write_text(yaml.safe_dump(resolved, sort_keys=False), encoding="utf-8")

    saved_paths: set[Path] = set()
    orig_save = runner.save

    def _save_with_meta(path: str, infos: dict[str, Any] | None = None) -> None:
        orig_save(path, infos)
        write_sim2real_checkpoint_meta(
            path,
            resolved_config_path=resolved_cfg_path,
            observation_dim=int(env_cfg.get("num_obs", 33)),
            action_dim=int(env_cfg.get("num_actions", 4)),
        )
        saved_paths.add(Path(path).resolve())

    runner.save = _save_with_meta  # type: ignore[method-assign]

    # Instrument periodic metrics dump via runner.save / log interception.
    metrics_path = out_dir / "training_metrics.jsonl"
    metrics_path.write_text("", encoding="utf-8")
    orig_log = runner.logger.log if hasattr(runner, "logger") and hasattr(runner.logger, "log") else None
    t_train0 = time.monotonic()
    last_log_snapshot: dict[str, Any] = {}

    if orig_log is not None:

        def _to_json_scalar(val: Any) -> Any:
            if isinstance(val, torch.Tensor):
                return float(val.detach().item()) if val.numel() == 1 else val.detach().cpu().tolist()
            if isinstance(val, (int, float, bool)) or val is None:
                return val
            return str(val)

        def _hooked_log(*l_args: Any, **l_kwargs: Any) -> Any:
            nonlocal last_log_snapshot
            res = orig_log(*l_args, **l_kwargs)
            it = int(getattr(runner, "current_learning_iteration", -1))
            raw_locs = l_args[0] if (l_args and isinstance(l_args[0], dict)) else l_kwargs
            raw_env_log = dict(env.extras.get("log", {}))
            env_log = {str(k): _to_json_scalar(v) for k, v in raw_env_log.items()}
            row: dict[str, Any] = {
                "iter": int(raw_locs.get("it", it)),
                "elapsed_s": round(time.monotonic() - t_train0, 2),
                "env_steps": int(env.total_env_steps),
                "ik_reject_cum": float(env.ik_rejects.sum().item()),
                "env_log": env_log,
            }
            loss_dict = raw_locs.get("loss_dict")
            if isinstance(loss_dict, dict):
                row["losses"] = {str(k): _to_json_scalar(v) for k, v in loss_dict.items()}
            rew_buf = getattr(runner.logger, "rewbuffer", None)
            if rew_buf is not None and len(rew_buf) > 0:
                row["mean_reward"] = round(float(sum(rew_buf) / len(rew_buf)), 4)
            len_buf = getattr(runner.logger, "lenbuffer", None)
            if len_buf is not None and len(len_buf) > 0:
                row["mean_ep_len"] = round(float(sum(len_buf) / len(len_buf)), 2)
            for k in ("collect_time", "collection_time", "learn_time"):
                if k in raw_locs:
                    row[k] = round(float(raw_locs[k]), 4)
            stats_dict = raw_locs.get("stats_dict") if isinstance(raw_locs.get("stats_dict"), dict) else {}
            if "learning_rate" in raw_locs:
                row["learning_rate"] = float(_to_json_scalar(raw_locs["learning_rate"]))
            elif "Optimizer/learning_rate" in stats_dict:
                row["learning_rate"] = float(_to_json_scalar(stats_dict["Optimizer/learning_rate"]))
            elif hasattr(runner, "alg") and hasattr(runner.alg, "learning_rate"):
                row["learning_rate"] = float(runner.alg.learning_rate)
            raw_std = raw_locs.get("action_std", stats_dict.get("Model/mean_policy_std"))
            if isinstance(raw_std, torch.Tensor):
                row["action_std"] = round(float(raw_std.detach().mean().item()), 4)
            elif isinstance(raw_std, (int, float)):
                row["action_std"] = round(float(raw_std), 4)
            last_log_snapshot = row
            with metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            return res

        runner.logger.log = _hooked_log

    runner.learn(num_learning_iterations=max_iterations, init_at_random_ep_len=True)
    train_s = time.monotonic() - t_train0
    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)) if torch.cuda.is_available() else 0.0
    iters_per_min = (max_iterations / max(1e-6, train_s)) * 60.0

    # Ensure the true final iteration checkpoint is freshly written in this run (including reused out_dir).
    last_it = getattr(runner, "current_learning_iteration", None)
    final_iter = int(last_it) if last_it is not None else max(0, max_iterations - 1)
    final_ckpt = (out_dir / f"model_{final_iter}.pt").resolve()
    if final_ckpt not in saved_paths:
        runner.save(str(final_ckpt))

    summary = {
        "out_dir": str(out_dir),
        "checkpoint": str(final_ckpt),
        "gripper": env.gripper_name,
        "camera": env.camera_name,
        "num_envs": num_envs,
        "max_iterations": max_iterations,
        "seed": int(args.seed),
        "dr_enabled": bool(args.dr),
        "cold_start_s": round(cold_start_s, 3),
        "train_s": round(train_s, 3),
        "total_s": round(cold_start_s + train_s, 3),
        "iters_per_min": round(iters_per_min, 2),
        "transitions_per_sec": round(float(env.total_env_steps) / max(1e-6, train_s), 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "last_log": last_log_snapshot,
    }
    (out_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("[TRAIN_DONE]", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
