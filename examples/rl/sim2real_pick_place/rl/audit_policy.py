#!/usr/bin/env python3
"""Offline kinematics, G2-hygiene, and MuJoCo collision safety audit for RL checkpoints.

Strictly offline (zero real-robot connection, zero cross-task ``examples.*`` imports).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ufactory.training.rsl_rl import RslRlVecEnvWrapper, rsl_rl_inference_policy

from examples.rl.sim2real_pick_place.box_geometry import (
    DEFAULT_EXPECTED_SN,
    BoxTaskSpec,
    build_collision_backend,
    compose_calibrated_urdf,
    sample_gripper_clearance_gaps_m,
)
from examples.rl.sim2real_pick_place.camera_spec import DEFAULT_CAMERA, SUPPORTED_CAMERAS
from examples.rl.sim2real_pick_place.gripper_spec import DEFAULT_GRIPPER, SUPPORTED_GRIPPERS, get_gripper_spec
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
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--mujoco-episodes", type=int, default=16)
    parser.add_argument("--seed", type=int, default=303)
    parser.add_argument("--dr", dest="dr", action="store_true", default=True)
    parser.add_argument("--no-dr", dest="dr", action="store_false")
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--video-keyframes-from", type=Path, default=None)
    parser.add_argument(
        "--allow-unverified-checkpoint",
        action="store_true",
        help="Offline-only: allow legacy checkpoint without .checkpoint_meta.json (still weights_only=True)",
    )
    return parser.parse_args()


def _export_video_keyframes(video_path: Path, out_png: Path) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"failed to open video: {video_path}")
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < 1:
        cap.release()
        raise RuntimeError(f"video has no frames: {video_path}")
    indices = sorted(set(np.linspace(0, total_frames - 1, 6, dtype=int).tolist()))
    tiles: list[np.ndarray] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        tile = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
        cv2.putText(tile, f"frame {idx}/{total_frames - 1}", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        tiles.append(tile)
    cap.release()
    while len(tiles) < 6:
        tiles.append(np.zeros((360, 640, 3), dtype=np.uint8))
    row0 = np.concatenate(tiles[:3], axis=1)
    row1 = np.concatenate(tiles[3:6], axis=1)
    sheet = np.concatenate([row0, row1], axis=0)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), sheet)
    return {"video_path": str(video_path.resolve()), "sheet_path": str(out_png.resolve()), "frame_indices": indices}


def _count_g2_reversals(gap_cmd_mm: np.ndarray, *, min_excursion_mm: float = 2.0) -> int:
    reversals = 0
    direction = 0  # +1 opening, -1 closing
    accum = 0.0
    for delta in np.diff(gap_cmd_mm):
        d = float(delta)
        if abs(d) < 1e-6:
            continue
        cur_dir = 1 if d > 0 else -1
        if direction == 0:
            accum += d
            if abs(accum) >= min_excursion_mm:
                direction = 1 if accum > 0 else -1
                accum = 0.0
        elif cur_dir != direction:
            accum += d
            if abs(accum) >= min_excursion_mm:
                reversals += 1
                direction = cur_dir
                accum = 0.0
        else:
            accum = 0.0
    return reversals


def _count_throttled_g2_cmds(gap_cmd_mm: np.ndarray, ctrl_dt: float, *, deadband_mm: float = 2.0) -> int:
    if gap_cmd_mm.size == 0:
        return 0
    last_mm = float(round(gap_cmd_mm[0]))
    last_t = 0.0
    count = 0
    for i in range(1, gap_cmd_mm.size):
        now = i * ctrl_dt
        tgt_mm = float(round(gap_cmd_mm[i]))
        if abs(tgt_mm - last_mm) >= deadband_mm and (now - last_t) >= 0.10 - 1e-9:
            count += 1
            last_mm = tgt_mm
            last_t = now
    return count


def _audit_mujoco_trajectories(
    trajs: list[dict[str, np.ndarray]],
    *,
    z_desk_m: float,
    z_flange_floor_m: float,
    gripper: str = DEFAULT_GRIPPER,
    camera: str = DEFAULT_CAMERA,
) -> dict[str, Any]:
    grip_spec = get_gripper_spec(gripper)
    spec = BoxTaskSpec.from_packaging_yaml()
    urdf_path = compose_calibrated_urdf(DEFAULT_EXPECTED_SN, gripper=grip_spec.name, camera=camera)
    backend = build_collision_backend(
        urdf_path,
        z_desk_m=z_desk_m,
        box_spec=spec,
        include_box=True,
        gripper_drive_rad=grip_spec.gap_m_to_sim_drive(spec.cube_size_m),
        gripper=grip_spec.name,
    )
    carry_min_mm = math.inf
    carry_pair = ""
    near_min_mm = math.inf
    near_pair = ""
    collision_eps = 0
    carry_collision_eps = 0
    threshold_z = z_flange_floor_m + 0.015

    for tr in trajs:
        qs = tr["q_arm"]
        ees = tr["ee_pos"]
        gaps = tr.get("g2_gap_m")
        cmds = tr.get("g2_cmd_m")
        ep_hit = False
        ep_carry_hit = False
        for i in range(qs.shape[0]):
            raw_gaps: list[float] = []
            if gaps is not None:
                raw_gaps.append(float(gaps[i].reshape(-1)[0]))
            if cmds is not None:
                raw_gaps.append(float(cmds[i].reshape(-1)[0]))
            unique_gaps = sample_gripper_clearance_gaps_m(*raw_gaps, gripper=grip_spec.name)
            if unique_gaps:
                step_results = [
                    backend.check(
                        np.asarray(qs[i], dtype=np.float64),
                        stage="audit",
                        gripper_drive=grip_spec.gap_m_to_sim_drive(g_m),
                    )
                    for g_m in unique_gaps
                ]
                res = min(step_results, key=lambda r: float(r.min_distance_m))
            else:
                res = backend.check(np.asarray(qs[i], dtype=np.float64), stage="audit")
            d_mm = float(res.min_distance_m) * 1000.0
            pair = f"{res.link_a}<->{res.link_b}"
            if float(ees[i, 2]) > threshold_z:
                if d_mm < carry_min_mm:
                    carry_min_mm = d_mm
                    carry_pair = pair
                if d_mm <= 0.0:
                    ep_carry_hit = True
            else:
                if d_mm < near_min_mm:
                    near_min_mm = d_mm
                    near_pair = pair
            if d_mm <= 0.0:
                ep_hit = True
        if ep_hit:
            collision_eps += 1
        if ep_carry_hit:
            carry_collision_eps += 1

    return {
        "audited_episodes": len(trajs),
        "carry_min_dist_mm": round(carry_min_mm, 2) if math.isfinite(carry_min_mm) else None,
        "carry_closest_pair": carry_pair,
        "near_desk_min_dist_mm": round(near_min_mm, 2) if math.isfinite(near_min_mm) else None,
        "near_desk_closest_pair": near_pair,
        "collision_episodes": collision_eps,
        "carry_collision_episodes": carry_collision_eps,
    }


def collect_audit_trajectories_fixed_quota(
    env: Any,
    policy: Any,
    *,
    target_eps: int,
    num_envs: int,
) -> tuple[list[dict[str, float]], list[dict[str, np.ndarray]]]:
    """Collect aligned post-step/pre-reset trajectories with fixed per-env quotas."""
    if target_eps < 1 or num_envs < 1:
        raise ValueError(f"target_eps and num_envs must be >= 1, got ({target_eps}, {num_envs})")
    obs, _ = env.reset()
    quotas = [target_eps // num_envs + (1 if i < target_eps % num_envs else 0) for i in range(num_envs)]
    collected = [0] * num_envs
    buffers: list[dict[str, list[np.ndarray]]] = [
        {"q_arm": [], "qd_arm": [], "ee_pos": [], "g2_gap_m": [], "g2_cmd_m": [], "caught": [], "act": []}
        for _ in range(num_envs)
    ]
    completed_trajs: list[dict[str, np.ndarray]] = []
    term_records: list[dict[str, float]] = []

    with torch.inference_mode():
        while len(term_records) < target_eps:
            actions = policy(obs["policy"])
            act_np = actions.detach().cpu().numpy()
            obs, _, terminated, truncated, extras = env.step(actions)
            if "step_state" not in extras:
                raise RuntimeError("env.step() must return extras['step_state'] for aligned trajectory audit")
            st = extras["step_state"]
            q_np = st["q_arm"].detach().cpu().numpy()
            qd_np = st["qd_arm"].detach().cpu().numpy()
            ee_np = st["ee_pos"].detach().cpu().numpy()
            gap_np = st["g2_gap_m"].detach().cpu().numpy()
            g2_cmd_np = st["g2_cmd_m"].detach().cpu().numpy()
            caught_np = st["caught"].detach().cpu().numpy()

            for i in range(num_envs):
                if collected[i] >= quotas[i]:
                    continue
                buf = buffers[i]
                buf["q_arm"].append(q_np[i].copy())
                buf["qd_arm"].append(qd_np[i].copy())
                buf["ee_pos"].append(ee_np[i].copy())
                buf["g2_gap_m"].append(np.array([gap_np[i]], dtype=np.float32))
                buf["g2_cmd_m"].append(np.array([g2_cmd_np[i]], dtype=np.float32))
                buf["caught"].append(np.array([caught_np[i]], dtype=np.float32))
                buf["act"].append(act_np[i].copy())

            if "terminal" in extras:
                term = extras["terminal"]
                if "env_ids" in term:
                    done_indices = [int(v.item()) for v in term["env_ids"].reshape(-1)]
                else:
                    done_mask = (terminated | truncated).detach().cpu().numpy()
                    done_indices = [int(i) for i in np.flatnonzero(done_mask)]
                for j, env_i in enumerate(done_indices):
                    buf = buffers[env_i]
                    if len(term_records) < target_eps and collected[env_i] < quotas[env_i]:
                        collected[env_i] += 1
                        term_records.append({k: float(v[j].item()) for k, v in term.items() if k != "env_ids"})
                        completed_trajs.append({k: np.stack(v, axis=0) for k, v in buf.items()})
                    for v in buf.values():
                        v.clear()
    return term_records, completed_trajs


def select_audit_subset(
    trajs: list[dict[str, np.ndarray]],
    max_episodes: int,
) -> list[dict[str, np.ndarray]]:
    """Deterministically select a length-stratified subset covering fastest through slowest episodes."""
    k = min(max(0, int(max_episodes)), len(trajs))
    if k == 0:
        return []
    if k >= len(trajs):
        return list(trajs)
    order = sorted(range(len(trajs)), key=lambda i: (int(trajs[i]["q_arm"].shape[0]), i))
    if k == 1:
        return [trajs[order[-1]]]
    picks = [order[round(idx * (len(order) - 1) / (k - 1))] for idx in range(k)]
    return [trajs[i] for i in picks]


def main() -> None:
    args = _parse_args()
    if int(args.episodes) < 1:
        raise SystemExit("--episodes must be >= 1")
    if int(args.num_envs) < 1:
        raise SystemExit("--num-envs must be >= 1")
    if int(args.mujoco_episodes) < 0:
        raise SystemExit("--mujoco-episodes must be >= 0")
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
    num_envs = max(1, min(int(args.num_envs), int(args.episodes)))

    resolved_gripper = args.gripper if args.gripper is not None else str(env_cfg.get("gripper", DEFAULT_GRIPPER))
    t0 = time.monotonic()
    env = Sim2RealBoxPickPlaceEnv(
        num_envs=num_envs,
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
    runner = OnPolicyRunner(vec_env, train_cfg, log_dir=None, device=str(env.device))
    runner.alg.load(payload, None, strict=True)
    actor = runner.get_inference_policy(device=str(env.device))
    policy = rsl_rl_inference_policy(actor, obs_key="policy")

    term_records, completed_trajs = collect_audit_trajectories_fixed_quota(
        env,
        policy,
        target_eps=int(args.episodes),
        num_envs=num_envs,
    )

    ctrl_dt = float(env.ctrl_dt)
    all_qd = np.concatenate([np.abs(tr["qd_arm"]) for tr in completed_trajs], axis=0)
    all_qdd = np.concatenate(
        [np.abs(np.diff(tr["qd_arm"], axis=0)) / ctrl_dt for tr in completed_trajs if tr["qd_arm"].shape[0] > 1],
        axis=0,
    )
    all_ee_v = np.concatenate(
        [
            np.linalg.norm(np.diff(tr["ee_pos"], axis=0), axis=-1) / ctrl_dt
            for tr in completed_trajs
            if tr["ee_pos"].shape[0] > 1
        ],
        axis=0,
    )
    all_q_deg = np.degrees(np.concatenate([tr["q_arm"] for tr in completed_trajs], axis=0))
    g2_revs = [_count_g2_reversals(tr["g2_cmd_m"].reshape(-1) * 1000.0) for tr in completed_trajs]
    g2_cmds = [_count_throttled_g2_cmds(tr["g2_cmd_m"].reshape(-1) * 1000.0, ctrl_dt) for tr in completed_trajs]

    mj_subset = select_audit_subset(completed_trajs, int(args.mujoco_episodes))
    mj_nominal = _audit_mujoco_trajectories(
        mj_subset,
        z_desk_m=float(env.z_desk_nominal),
        z_flange_floor_m=float(env.z_flange_floor_m),
        gripper=env.gripper_name,
        camera=env.camera_name,
    )

    def _mean(key: str) -> float:
        return round(float(np.mean([r[key] for r in term_records])), 4)

    summary: dict[str, Any] = {
        "checkpoint": str(ckpt_path),
        "gripper": env.gripper_name,
        "camera": env.camera_name,
        "episodes": len(term_records),
        "dr_enabled": bool(args.dr),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "task": {
            "success_rate": _mean("success"),
            "grasp_rate": _mean("ever_grasped"),
            "lift_rim_rate": _mean("ever_lifted_rim"),
            "over_box_rate": _mean("ever_over_box"),
            "drop_rate": _mean("dropped"),
            "timeout_rate": _mean("timeout"),
            "box_contact_any_rate": round(float(np.mean([r["box_contact_steps"] > 0 for r in term_records])), 4),
            "table_contact_any_rate": round(float(np.mean([r["table_contact_steps"] > 0 for r in term_records])), 4),
            "mean_ik_rejects": _mean("ik_rejects"),
            "mean_ep_len": _mean("ep_len"),
            "mean_cycle_s": round(float(np.mean([r["ep_len"] for r in term_records])) * ctrl_dt, 3),
        },
        "kinematics": {
            "max_abs_qd_rad_s": round(float(all_qd.max()), 3),
            "p95_abs_qd_rad_s": round(float(np.percentile(all_qd, 95)), 3),
            "max_abs_qdd_rad_s2": round(float(all_qdd.max()), 2),
            "max_ee_speed_mm_s": round(float(all_ee_v.max() * 1000.0), 1),
            "max_abs_j4_deg": round(float(np.abs(all_q_deg[:, 3]).max()), 2),
            "max_abs_j6_deg": round(float(np.abs(all_q_deg[:, 5]).max()), 2),
        },
        "g2_hygiene": {
            "mean_g2_reversals_per_ep": round(float(np.mean(g2_revs)), 2),
            "max_g2_reversals": int(np.max(g2_revs)),
            "mean_g2_cmds_per_ep": round(float(np.mean(g2_cmds)), 2),
        },
        "mujoco_nominal": mj_nominal,
    }

    if args.video_keyframes_from is not None:
        sheet_out = args.video_keyframes_from.with_name(f"{args.video_keyframes_from.stem}_keyframes.png")
        summary["keyframes"] = _export_video_keyframes(args.video_keyframes_from, sheet_out)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[AUDIT_DONE]", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
