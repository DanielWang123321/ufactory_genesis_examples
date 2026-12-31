# Bio Gripper G2 microplate pick-and-place

[中文](README_zh.md) · [Simulation index](../README.md) · [Examples overview](../../README.md)

Multi-arm Genesis workstation simulation for picking and placing an ANSI/SLAS SBS 96-well microplate (`127.76 × 85.48 × 14.35 mm`, `0.100 kg`) with the UFACTORY Bio Gripper G2. Covers `xarm5`, `xarm6`, `xarm7`, and `uf850`, reusing device models, servo controllers, `ArmController`, and MuJoCo `SafetyChecker` from `ufactory-genesis`.

Run either as a module (`python -m examples.simulation.bio_g2_microplate ...`) or script (`python examples/simulation/bio_g2_microplate/run.py ...`).

## Flags

| Flag | Values / notes |
|------|----------------|
| `--robot` | Default `xarm6`; accepts `xarm5`, `xarm6`, `xarm7`, `uf850` (and variant keys such as `xarm6_1305`; rejects `lite6`) |
| `--executor` | `servo_cartesian` (default) or `servo_j` |
| `--backend` | Optional: `cpu` / `gpu`; overrides `simulation.backend` (use `cpu` without a supported GPU) |
| `--visual` | Open the Genesis viewer window (default: headless) |
| `--config` | Optional strict partial override YAML |
| `--print-config` | Print resolved base runtime YAML (with `--config` and `--backend`) and exit |
| `--dry-run` | Run offline MuJoCo workstation `SafetyChecker` trajectory and collision check without starting Genesis (cannot be combined with `--visual`, `--csv`, or `--sim-report`) |
| `--speed-mm-s` / `--speed-percent` | Single-finger gripper speed in mm/s (`41.67–333.33`, default `200`) or percentage in `(0, 100]` (mutually exclusive) |
| `--transport-speed-mm-s` | Arm transport cruise speed in mm/s (default `250`) |
| `--force-percent` | Gripper force percentage in `[1, 100]` (default `50`) |
| `--report` | Optional trajectory check report path (JSON) |
| `--csv` | Optional per-step simulation sample log (CSV) |
| `--sim-report` | Optional simulation acceptance report path (JSON; never falls back to `--report`) |

## Configuration override behavior

- `--print-config` emits the base resolved YAML after `--config` and `--backend`, without Bio G2 trajectory-check limit derivation.
- The physics simulator reads `simulation.backend`, `simulation.substeps` (default `2`), `simulation.show_viewer`, and F/T sensor assembly through `robot.urdf` (for example `assembly:bio_gripper_g2+ft_sensor_ai1500`; overriding `robot.ft_sensor` alone conflicts with the default `assembly:bio_gripper_g2` URDF).
- `bio_g2_safety_config()` absorbs remaining `safety.*`, `motion.*`, and `task.allowed_contacts` overrides from `--config`, floors the four joint/Cartesian speed and acceleration limits using `scale = max(1.0, transport_speed_mm_s / 250.0)` (`joint_speed >= 2.0*scale`, `joint_acc >= 50.0*scale^2`, `cartesian_speed >= 0.35*scale`, `cartesian_acc >= 14.0*scale^2`), and enforces `safety.min_collision_distance_m = 0.0005` (`0.5 mm`).

## Commands

```bash
# Print resolved configuration and exit
python -m examples.simulation.bio_g2_microplate --robot xarm6 --print-config

# Offline MuJoCo workstation trajectory and collision check (no Genesis)
python -m examples.simulation.bio_g2_microplate --robot xarm6 --dry-run

# xArm6 + Bio Gripper G2 physics simulation with viewer (servo_cartesian default)
python -m examples.simulation.bio_g2_microplate --robot xarm6 --visual

# xArm6 with precompiled servo_j executor and separate reports/CSV logs
python -m examples.simulation.bio_g2_microplate \
  --robot xarm6 --executor servo_j \
  --report outputs/bio_g2/check.json \
  --csv outputs/bio_g2/samples.csv \
  --sim-report outputs/bio_g2/sim_report.json

# UF850 on CPU backend (without a supported GPU)
python -m examples.simulation.bio_g2_microplate --robot uf850 --backend cpu
```

## Notes

- Assets under `assets/microplate/` include the ANSI/SLAS 96-well definition (`SBS_96_well_plate.json`, BSD-3-Clause), GLB visual, convex collision STL, and URDF. If any generated file is missing, `microplate.py` rebuilds it into the user cache directory (`default_urdf_cache_dir("microplate")`).
- Real-robot empty-grasp Bio Gripper G2 verification (`dry-run` / `sdk-sim` / `real`) remains in `ufactory-genesis` via `ufactory-pick-place --gripper bio_gripper_g2`.
