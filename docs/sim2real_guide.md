# Sim2Real 真机部署与安全预检手册

适用案例：`examples/rl/sim2real_pick_place/`（`xArm6` + `Gripper G2` + `RealSense D435`）。

## 安全约束

1. 严禁自动清错（`rl_runner.py` 不调用 `clean_error`/`clean_warn`）；遇故障人工确认后处理。
2. 必须逐级放行：`--mode dry-run`（只读）→ `--mode air-test --confirm-motion`（`+80 mm` 悬空）→ `--mode live --confirm-motion`。
3. 首次实机建议 `--speed-scale 0.6`，急停按钮可达，桌面清空。
4. 若未提供实机标定文件，默认使用 `ufactory-genesis` 资产仓中的 URDF + D435 外参；运动前会执行 MuJoCo 碰撞净距、工作空间、`|J4|≤65°`、`|J6|≤52°` 与单步跳变 `≤0.15 rad` 校验。

## 4 项真机加固机制（已内置于 `rl_runner.py`）

- **单步跳变护栏**：`max_step_jump_rad=0.15`，兼顾正常 25 Hz 伺服步长与异常跳变拦截。
- **臂/爪速度同步 + 高度门控**：未夹住前 `ee_z > floor + 25 mm` 时 G2 下限钳制在 `50 mm`；持物未过箱时抑制 `< g2_mm` 的重复收紧指令，避免 `st:2→1` 闪烁。
- **防误锁与防猛压**：`is_g2_object_caught(..., max_gap_mm=40.0)` 过滤大开口瞬时 `st=2`；夹紧或近桌连续 `2` 步停滞时锁止 `target_z >= ee_z`。
- **电流日志与复检消歧**：逐帧写入 `currents_a` / `efforts_nm`，并区分原位未取走与提前摆放到异位的新红块（`post_clear_reason`）。
