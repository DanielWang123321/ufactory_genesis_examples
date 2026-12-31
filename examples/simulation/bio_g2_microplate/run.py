"""Standalone CLI for the Bio Gripper G2 SBS 96-well microplate pick-and-place simulation."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from ufactory.config import dump_robot_config, load_robot_config
from ufactory.manipulation.commands import (
    build_arm_controller,
    print_failure_summary,
    print_summary,
    print_trajectory_check_complete,
    print_trajectory_check_start,
    write_json,
)
from ufactory.robots.registry import get_robot_model, robot_cli_choices
from ufactory.simulation import override_simulation_backend
from ufactory.simulation.bio_g2_model import (
    MAX_SPEED_MM_S,
    MIN_SPEED_MM_S,
    bio_g2_speed_mm_s_from_percent,
    bounded,
    finger_force_n,
)
from ufactory.trajectory.execution import execute_sim
from ufactory.trajectory.trajectory_check import create_safety_checker

from examples.simulation.bio_g2_microplate import collision as bio_collision
from examples.simulation.bio_g2_microplate import replay
from examples.simulation.bio_g2_microplate.workstation import SUPPORTED_ROBOTS, BioG2TaskFrames


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="examples.simulation.bio_g2_microplate",
        allow_abbrev=False,
        description="Bio Gripper G2 SBS 96-well microplate pick-and-place workstation simulation.",
    )
    parser.add_argument(
        "--robot",
        choices=tuple(robot_cli_choices()),
        default="xarm6",
        help="Robot model key or short name (supports xarm5, xarm6, xarm7, uf850).",
    )
    parser.add_argument(
        "--executor",
        choices=replay.EXECUTORS,
        default="servo_cartesian",
        help="Trajectory executor mode (default: servo_cartesian).",
    )
    parser.add_argument(
        "--backend",
        choices=("cpu", "gpu"),
        default=None,
        help="Override simulation.backend for Genesis (use cpu without a supported GPU).",
    )
    parser.add_argument(
        "--visual",
        action="store_true",
        help="Open the Genesis viewer window (default: headless).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional strict partial override YAML.",
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="Print resolved runtime YAML and exit.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run offline MuJoCo workstation trajectory and collision check without starting Genesis.",
    )
    parser.add_argument(
        "--speed-mm-s",
        type=float,
        default=None,
        help=f"Single-finger gripper speed in mm/s [{MIN_SPEED_MM_S:.2f}, {MAX_SPEED_MM_S:.2f}] (default: {replay.DEFAULT_PICK_PLACE_SPEED_MM_S:.0f}).",
    )
    parser.add_argument(
        "--speed-percent",
        type=float,
        default=None,
        help="Gripper speed in (0, 100]%% (mutually exclusive with --speed-mm-s).",
    )
    parser.add_argument(
        "--transport-speed-mm-s",
        type=float,
        default=None,
        help=f"Arm transport cruise speed in mm/s (default: {replay.DEFAULT_TRANSPORT_SPEED_MM_S:.0f}).",
    )
    parser.add_argument(
        "--force-percent",
        type=float,
        default=None,
        help="Gripper force in [1, 100]%% (default: 50).",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=None,
        help="Optional trajectory check report output path (JSON).",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Optional per-step simulation samples output path (CSV).",
    )
    parser.add_argument(
        "--sim-report",
        type=Path,
        default=None,
        help="Optional simulation acceptance report output path (JSON; never falls back to --report).",
    )
    return parser


def _validate_options(parser: argparse.ArgumentParser, args: argparse.Namespace) -> dict[str, Any]:
    robot_name = str(get_robot_model(args.robot).robot_name)
    if robot_name not in SUPPORTED_ROBOTS:
        robot_list = f"{', '.join(SUPPORTED_ROBOTS[:-1])} or {SUPPORTED_ROBOTS[-1]}"
        parser.error(f"Bio Gripper G2 microplate simulation requires --robot {robot_list}")
    if args.dry_run and (args.visual or args.csv is not None or args.sim_report is not None):
        parser.error("--dry-run cannot be combined with --visual, --csv, or --sim-report")
    if args.speed_mm_s is not None and args.speed_percent is not None:
        parser.error("Provide at most one of --speed-mm-s or --speed-percent")

    speed_mm_s: float | None = None
    transport_speed_mm_s: float | None = None
    force_percent = 50.0 if args.force_percent is None else float(args.force_percent)
    try:
        if args.speed_mm_s is not None:
            speed_mm_s = bounded(args.speed_mm_s, MIN_SPEED_MM_S, MAX_SPEED_MM_S, "speed_mm_s")
        elif args.speed_percent is not None:
            if args.speed_percent <= 0:
                raise ValueError("automatic Bio Gripper G2 manipulation requires --speed-percent > 0")
            speed_mm_s = bio_g2_speed_mm_s_from_percent(args.speed_percent)
        finger_force_n(force_percent)
        if args.transport_speed_mm_s is not None:
            transport_speed_mm_s = float(args.transport_speed_mm_s)
            if not np.isfinite(transport_speed_mm_s) or transport_speed_mm_s <= 0:
                raise ValueError("transport_speed_mm_s must be finite and positive")
    except ValueError as exc:
        parser.error(str(exc))

    return {
        "robot_name": robot_name,
        "speed_mm_s": speed_mm_s,
        "transport_speed_mm_s": transport_speed_mm_s,
        "force_percent": force_percent,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    options = _validate_options(parser, args)

    try:
        config = load_robot_config(
            options["robot_name"],
            gripper="bio_gripper_g2",
            config_path=args.config,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.backend is not None:
        config = override_simulation_backend(config, args.backend)
    if args.print_config:
        print(dump_robot_config(config), end="")
        return 0

    executor = str(args.executor)
    speed_mm_s = replay.DEFAULT_PICK_PLACE_SPEED_MM_S if options["speed_mm_s"] is None else float(options["speed_mm_s"])
    transport_speed_mm_s = (
        replay.DEFAULT_TRANSPORT_SPEED_MM_S
        if options["transport_speed_mm_s"] is None
        else float(options["transport_speed_mm_s"])
    )
    substeps = int(config.simulation.substeps)
    force_percent = float(options["force_percent"])

    frames = BioG2TaskFrames.load(config.robot.robot_name, ft_sensor=config.robot.ft_sensor)
    phases = replay.default_phases(transport_speed_mm_s)
    safety_config = replay.bio_g2_safety_config(config, transport_speed_mm_s=transport_speed_mm_s)
    kinematics = build_arm_controller(safety_config, frames.urdf_path)
    collision_backend = bio_collision.BioG2WorkstationCollisionBackend(frames)
    program = replay.build_bio_g2_program(
        frames,
        phases,
        executor=executor,
        transport_speed_mm_s=transport_speed_mm_s,
        speed_mm_s=speed_mm_s,
        force_percent=force_percent,
        kinematics=kinematics,
        substeps=substeps,
    )
    checker = create_safety_checker(
        safety_config,
        kinematics=kinematics,
        collision=collision_backend,
        urdf_path=frames.urdf_path,
    )
    print_summary(safety_config)
    print_trajectory_check_start(program, safety_config)
    check_report = checker.check_trajectory(program, executor=executor)
    write_json(args.report, check_report.to_dict())
    print(f"trajectory_check={'PASS' if check_report.passed else 'FAIL'}")
    print_trajectory_check_complete(check_report)
    if not check_report.passed:
        print_failure_summary(check_report, args.report)
        return 1
    if args.dry_run:
        return 0

    checked_program = checker.prepare_sim(program, check_report)
    sim_ctx = replay.BioG2SimContext(
        backend=config.simulation.backend,
        headless=not (bool(args.visual) or bool(config.simulation.show_viewer)),
        has_ft_sensor=bool(getattr(config.robot, "has_ft_sensor", False)),
        ft_sensor=config.robot.ft_sensor,
    )
    sim_report = execute_sim(
        checked_program,
        lambda checked: replay.replay_bio_g2(
            checked,
            sim_ctx,
            csv_path=args.csv,
            sim_report_path=args.sim_report,
        ),
    )
    metrics = sim_report.acceptance.get("metrics", {})
    if "place_xy_error_mm" in metrics and "home_return_error_mm" in metrics:
        print(
            f"place_error_mm={metrics['place_xy_error_mm']:.3f} "
            f"home_drift_mm={metrics['home_return_error_mm']:.3f} "
            f"completed={sim_report.completed}"
        )
    return 0 if sim_report.completed else 1


if __name__ == "__main__":
    raise SystemExit(main())
