# Sim2Real 真机部署与安全预检手册

适用案例：`examples/rl/sim2real_pick_place/`（`xArm6` + `Gripper G2` + `RealSense D435`）。

## 安全约束

1. 严禁自动清错（`rl_runner.py` 不调用 `clean_error`/`clean_warn`）；遇故障人工确认后处理。
2. 必须逐级放行：`--mode dry-run`（只读）→ `--mode air-test --confirm-motion`（`+80 mm` 悬空）→ `--mode live --confirm-motion`。
3. 首次实机建议 `--speed-scale 0.6`，急停按钮可达，桌面清空。
4. 运动模式加载权重时强制要求同目录下存在配套 `resolved_config.yaml` 与 `*.checkpoint_manifest.json`（SHA-256 校验通过后才以 `weights_only=True` 加载 Actor）。
5. 标定文件绑定：传入 `--calib` 时强制校验相机型号为 `d435`、相机 SN 与实机一致、以及运动模式下包含且匹配机械臂 `robot_sn`，并按 `color` 参考流解析外参；未传 `--calib` 时默认使用 `ufactory-genesis` 资产仓中的 URDF + D435 外参。
6. 故障与护栏拒绝策略：身份预检通过前失败不会向设备发送 `set_state(4)`；进入运动会话后若发生读取/下发异常或任意 `guard_reject:*`（含插值中间点与 `NaN` 检查失败），执行器立即发送 `set_state(4)` 就地停机、不自动切模式/张爪/回扫描位、不继续下一轮并以非 0 退出码终止。
7. 验收判据边界：扫描位腕部 D435 无法直视箱底，`grasp_evidenced`（仅认硬件 `caught`）、`release_evidenced`（须全程在箱口内且高于箱沿释放并保持）与 `spawn_zone_cleared`（起始区有红块即判未清空）均为**代理信号**，`gate_20_95` 仅统计 `mode == "live"` 且仍须人工或箱内视角确认真实落箱。

## 4 项真机加固机制（已内置于 `rl_runner.py`）

- **单步跳变与插值逐点护栏**：`max_step_jump_rad=0.15`，并对实际发送的 4 个线性插值子步逐点校验限位与 MuJoCo 净距（拒绝 `NaN` IK 残差）。
- **臂/爪速度同步 + 高度门控**：未夹住前 `ee_z > floor + 25 mm` 时 G2 下限钳制在 `50 mm`；持物未过箱时抑制 `< g2_mm` 的重复收紧指令，避免 `st:2→1` 闪烁。
- **防误锁与防猛压**：`is_g2_object_caught(..., max_gap_mm=40.0)` 过滤大开口瞬时 `st=2`；夹紧或近桌连续 `2` 步停滞时锁止 `target_z >= ee_z`。
- **电流日志与严格原位复检**：逐帧写入 `currents_a` / `efforts_nm`，并严格将起始区残留红块判为未清空（`cube_still_at_origin` / `cube_still_in_spawn_zone`）。
