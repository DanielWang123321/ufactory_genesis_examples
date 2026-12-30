# Security policy

## Supported version

Only the current `0.1.1` release receives security fixes. This repository contains Alpha robotics examples and is not safety-certified.

## Reporting

Do not disclose a vulnerability publicly if it could enable unintended robot motion, checkpoint-metadata bypass, or credential/device-identifier exposure. Use GitHub's private security advisory workflow and omit real robot IP addresses, serial numbers, and proprietary calibration data.

## Trust boundaries and hardware safety

- Never auto-clear robot errors (`clean_error` / `clean_warn` must not be called by example scripts).
- Real-robot motion in `sim2real_pick_place` requires explicit `--ip`, `--expected-sn`, and `--confirm-motion`, plus staged rollout (`dry-run` -> `air-test` -> `live`).
- Operators remain responsible for physical guarding, payload validation, emergency-stop access, speed limits, and site-specific risk assessment.
- Treat YAML configs, URDFs, external checkpoints, and SDK feedback as untrusted. RSL-RL checkpoints load with `weights_only=True`; load SB3 `.zip` checkpoints only from trusted sources and never bypass checkpoint metadata checks.
