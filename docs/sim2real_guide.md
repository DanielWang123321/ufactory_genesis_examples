# Sim2Real 真机部署与安全预检手册

适用案例：`examples/rl/sim2real_pick_place/`（`xArm6` + `Gripper G2` + `RealSense D435`）。

## 安全约束

1. 严禁自动清错（`rl_runner.py` 不调用 `clean_error`/`clean_warn`）；遇故障人工确认后处理。
2. 必须逐级放行：`--mode dry-run`（只读；视觉定位失败或首步护栏拒绝均非 0 退出）→ `--mode air-test --confirm-motion`（`+80 mm` 悬空）→ `--mode live --confirm-motion`。
3. 首次实机建议 `--speed-scale 0.6`，急停按钮可达，桌面清空，红块放入安全抓区 `X∈[275,505], Y∈[-210,95] mm`。
4. 运动模式加载权重时强制要求同目录下存在配套 `resolved_config.yaml` 与 `*.checkpoint_manifest.json`（SHA-256 校验通过后才以 `weights_only=True` 加载 Actor）。
5. 标定文件绑定：传入 `--calib` 时强制校验相机型号为 `d435`、相机 SN 与实机一致、以及运动模式下包含且匹配机械臂 `robot_sn`，并按 `color` 参考流解析外参；未传 `--calib` 时默认使用 `ufactory-genesis` 资产仓中的 URDF + D435 外参。
6. 故障、护栏拒绝与持物超时策略：身份预检通过前失败不会向设备发送 `set_state(4)`；进入运动会话后若发生读取/下发异常、任意 `guard_reject:*`（含插值中间点与非有限 IK 检查失败），或超时结束时仍处于夹持/未确认松开（`live` 模式开度 `< 55 mm` 或读爪失败），执行器立即发送 `set_state(4)` 就地停机、不自动切模式/张爪/回扫描位、不继续下一轮并以非 0 退出码终止。
7. 验收判据边界：扫描位腕部 D435 无法直视箱底，`grasp_evidenced`（仅认硬件 `caught`）、`release_evidenced`（须持物进入箱口内且指垫中心高度 `>= rim_z` 后由夹持转为张开释放）与 `spawn_zone_cleared`（起始区有红块即判未清空）均为**代理信号**，`gate_20_95` 仅统计 `mode == "live"` 且仍须人工或箱内视角确认真实落箱。

## 4 项真机加固机制（已内置于 `rl_runner.py`）

- **单步跳变与动态开度逐点护栏**：`max_step_jump_rad=0.15`，按真实物理箱壁及当前/目标夹爪开度对实际发送的 4 个线性插值子步逐点校验限位与统一最小净距（`--min-clearance-mm`，默认 `3.0 mm`，拒绝 `NaN`/负值与非有限 IK 残差）。
- **臂/爪速度同步与夹持期防闪变拦截**：按 `speed_scale` 同步夹爪速度；持物状态（`caught_hw`）下拦截 `<= g2_mm + 2 mm` 的无效目标，避免 G2 固件在未松开时产生 `st:2→1` 闪烁；位控开合改用 SDK 原生 `wait=True` 与单次核验。
- **防误锁与防猛压**：`is_g2_object_caught(..., max_gap_mm=40.0)` 过滤大开口瞬时 `st=2`（不向策略观测泄漏）；持物状态下锁止 `target_z >= ee_z`。
- **安全区对齐、电流日志与严格原位复检**：安全抓取区统一对齐 `X∈[275,505], Y∈[-210,95] mm`，逐帧写入 `currents_a` / `efforts_nm`，并严格将起始区残留红块判为未清空（`cube_still_at_origin` / `cube_still_in_spawn_zone`）。
