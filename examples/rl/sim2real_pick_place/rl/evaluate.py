#!/usr/bin/env python3
"""Actor-only evaluation CLI for Asymmetric PPO Sim2Real pick-and-place checkpoints.

Strictly passes ONLY ``obs["policy"]`` (33 dims, zero force/truth) into the
loaded Actor policy to prove deployment parity without Critic inputs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ufactory.training import assert_actor_only_obs_group
from ufactory.training.rsl_rl import RslRlVecEnvWrapper, rsl_rl_inference_policy

from examples.rl.sim2real_pick_place.camera_spec import SUPPORTED_CAMERAS
from examples.rl.sim2real_pick_place.gripper_spec import DEFAULT_GRIPPER, SUPPORTED_GRIPPERS
from examples.rl.sim2real_pick_place.rl.checkpoint import validate_and_load_sim2real_checkpoint
from examples.rl.sim2real_pick_place.rl.env import DEFAULT_TRAIN_CONFIG_PATH, Sim2RealBoxPickPlaceEnv


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--train-config", type=Path, default=None)
    parser.add_argument("--gripper", choices=SUPPORTED_GRIPPERS, default=None)
    parser.add_argument("--camera", choices=SUPPORTED_CAMERAS, default=None)
    parser.add_argument("--gripper-speed-percent", type=float, default=None)
    parser.add_argument("--gripper-force-percent", type=float, default=None)
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dr", dest="dr", action="store_true", default=True)
    parser.add_argument("--no-dr", dest="dr", action="store_false")
    parser.add_argument("--record-video", type=Path, default=None, help="Optional B=1 GLB MP4 output path")
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument(
        "--allow-unverified-checkpoint",
        action="store_true",
        help="Offline-only: allow legacy checkpoint without .checkpoint_meta.json (still weights_only=True)",
    )
    return parser.parse_args()


def _summarize_records(records: list[dict[str, float]], elapsed_s: float) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        raise RuntimeError("no episodes completed")

    def _mean(key: str) -> float:
        return round(float(np.mean([r[key] for r in records])), 4)

    return {
        "episodes": n,
        "elapsed_s": round(elapsed_s, 3),
        "success_rate": _mean("success"),
        "drop_rate": _mean("dropped"),
        "timeout_rate": _mean("timeout"),
        "grasp_rate": _mean("ever_grasped"),
        "lift_rim_rate": _mean("ever_lifted_rim"),
        "over_box_rate": _mean("ever_over_box"),
        "box_contact_any_rate": round(float(np.mean([r["box_contact_steps"] > 0 for r in records])), 4),
        "table_contact_any_rate": round(float(np.mean([r["table_contact_steps"] > 0 for r in records])), 4),
        "mean_ik_rejects": _mean("ik_rejects"),
        "mean_return": _mean("ep_return"),
        "mean_ep_len": _mean("ep_len"),
    }


def collect_episodes_fixed_quota(
    env: Any,
    policy: Any,
    *,
    target_eps: int,
    num_envs: int,
    record_video: bool = False,
) -> tuple[list[dict[str, float]], list[np.ndarray]]:
    """Collect an equal per-env quota of completed episodes to avoid fast-env bias."""
    if target_eps < 1 or num_envs < 1:
        raise ValueError(f"target_eps and num_envs must be >= 1, got ({target_eps}, {num_envs})")
    obs, _ = env.reset()
    quotas = [target_eps // num_envs + (1 if i < target_eps % num_envs else 0) for i in range(num_envs)]
    collected = [0] * num_envs
    records: list[dict[str, float]] = []
    frames: list[np.ndarray] = []

    with torch.inference_mode():
        while len(records) < target_eps:
            # STRICT Actor-only input: never pass obs["critic"] or any privileged tensor!
            policy_only = assert_actor_only_obs_group({"policy": obs["policy"]})
            actions = policy(policy_only)
            obs, _, terminated, truncated, extras = env.step(actions)
            if (
                record_video
                and getattr(env, "camera", None) is not None
                and (int(env.episode_length_buf[0].item()) % 2 == 0)
            ):
                frames.append(env.camera.render(rgb=True)[0])
            if "terminal" in extras:
                term = extras["terminal"]
                if "env_ids" in term:
                    done_indices = [int(v.item()) for v in term["env_ids"].reshape(-1)]
                else:
                    done_mask = (terminated | truncated).detach().cpu().numpy()
                    done_indices = [int(i) for i in np.flatnonzero(done_mask)]
                for j, env_i in enumerate(done_indices):
                    if len(records) >= target_eps or collected[env_i] >= quotas[env_i]:
                        continue
                    collected[env_i] += 1
                    records.append({k: float(v[j].item()) for k, v in term.items() if k != "env_ids"})
    return records, frames


def main() -> None:
    args = _parse_args()
    if int(args.episodes) < 1:
        raise SystemExit("--episodes must be >= 1")
    if int(args.num_envs) < 1:
        raise SystemExit("--num-envs must be >= 1")
    ckpt_path = args.checkpoint.resolve()
    payload, cfg, _meta = validate_and_load_sim2real_checkpoint(
        ckpt_path,
        device="cpu",
        config_override=args.train_config,
        default_config_path=DEFAULT_TRAIN_CONFIG_PATH,
        require_resolved_config=False,
        require_meta=not bool(args.allow_unverified_checkpoint),
        require_critic=False,
    )

    env_cfg = dict(cfg["environment"])
    reward_cfg = dict(cfg["reward"])
    train_cfg = deepcopy(cfg["train"])
    record_video = args.record_video is not None
    num_envs = 1 if record_video else max(1, min(int(args.num_envs), int(args.episodes)))

    resolved_gripper = args.gripper if args.gripper is not None else str(env_cfg.get("gripper", DEFAULT_GRIPPER))
    env = Sim2RealBoxPickPlaceEnv(
        num_envs=num_envs,
        env_cfg=env_cfg,
        reward_cfg=reward_cfg,
        gripper=resolved_gripper,
        camera=args.camera,
        gripper_speed_percent=args.gripper_speed_percent,
        gripper_force_percent=args.gripper_force_percent,
        dr_enabled=bool(args.dr),
        high_fidelity=record_video,
        capture=record_video,
        device=args.device,
        seed=int(args.seed),
    )
    vec_env = RslRlVecEnvWrapper(env)
    runner = OnPolicyRunner(vec_env, train_cfg, log_dir=None, device=str(env.device))
    runner.alg.load(payload, None, strict=True)
    actor = runner.get_inference_policy(device=str(env.device))
    policy = rsl_rl_inference_policy(actor, obs_key="policy")

    t0 = time.monotonic()
    target_eps = 1 if record_video else int(args.episodes)
    records, frames = collect_episodes_fixed_quota(
        env,
        policy,
        target_eps=target_eps,
        num_envs=num_envs,
        record_video=record_video,
    )

    elapsed_s = time.monotonic() - t0
    summary = _summarize_records(records, elapsed_s)
    summary["checkpoint"] = str(ckpt_path)
    summary["gripper"] = env.gripper_name
    summary["camera"] = env.camera_name
    summary["dr_enabled"] = bool(args.dr)
    summary["actor_only_obs_dim"] = int(env.num_obs)

    if record_video and frames:
        args.record_video.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(str(args.record_video), frames, fps=12.5, macro_block_size=1)
        summary["video_path"] = str(args.record_video.resolve())
        summary["video_frames"] = len(frames)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[EVAL_DONE]", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
