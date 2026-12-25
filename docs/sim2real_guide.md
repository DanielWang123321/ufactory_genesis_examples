# Sim2Real 真机部署与安全预检手册

适用案例：`examples/rl/sim2real_pick_place/`（`xArm6` + `Gripper G2` + `RealSense D435`）。

## 安全约束

1. 严禁自动清错（`rl_runner.py` 不调用 `clean_error`/`clean_warn`）；遇故障人工确认后处理。
2. 必须逐级放行：`--mode dry-run`（只读；视觉定位失败或首步护栏拒绝均非 0 退出）→ `--mode air-test --confirm-motion`（`+80 mm` 悬空）→ `--mode live --confirm-motion`。
3. 首次实机建议 `--speed-scale 0.6`，急停按钮可达，桌面清空，红块放入安全抓区 `X∈[275,505], Y∈[-210,95] mm`。
4. 运动模式加载权重时强制要求同目录下存在配套 `resolved_config.yaml` 与 `*.checkpoint_manifest.json`（SHA-256 校验通过后才以 `weights_only=True` 加载 Actor）。
5. 标定文件绑定：传入 `--calib` 时强制校验相机型号为 `d435`、相机 SN 与实机一致、以及运动模式下包含且匹配机械臂 `robot_sn`，并按 `color` 参考流解析外参；未传 `--calib` 时默认使用 `ufactory-genesis` 资产仓中的 URDF + D435 外参。
6. 故障、护栏拒绝与持物超时策略：身份预检通过前失败不会向设备发送 `set_state(4)`；进入运动会话后若发生读取/下发异常、任意 `guard_reject:*`（含加速度限幅后目标、插值子步与非有限 IK 检查失败），或超时结束时仍处于夹持/未确认松开（`live` 模式开度 `< 55 mm` 或读爪失败），执行器立即发送 `set_state(4)` 就地停机、不自动切模式/张爪/回扫描位、不继续下一轮并以非 0 退出码终止。
7. 验收判据边界：扫描位腕部 D435 无法直视箱底，`grasp_evidenced`（仅认硬件 `caught`）、`release_evidenced`（须在合理持物开度或持续 `caught` 下进入箱口且指垫中心高度 `>= rim_z` 后由夹持转为张开释放；箱外/箱内空合至 `< 22 mm` 且未 `caught` 时立即清零 `carrying_cube`/`held_over_box`）与 `spawn_zone_cleared`（前置校验 RGB 曝光、有效深度覆盖、桌面平面拟合与 spawn ROI 可见性，黑帧/零深度统一判 `indeterminate`，起始区残留红块判未清空）均为**代理信号**，`gate_20_95` 仅统计 `mode == "live"` 且仍须人工或箱内视角确认真实落箱。

## 内置真机加固机制（`rl_runner.py` / `perception.py` / `box_geometry.py`）

- **统一动态开度、等比例加速度限幅与离散制动包络**：`max_step_jump_rad=0.15`，采用等比例缩放加速度限幅（保持多关节坐标比例不畸变）与临近工作区/法兰底面的离散制动包络（提前 1–2 拍平滑减速防过冲急停），并对限幅后的目标及全部 4 个线性插值子步逐点复核工作区、法兰下限、`block_descent`、关节加速度与最小净距（`--min-clearance-mm`，默认 `3.0 mm`，按真实物理箱壁及动态开度采样含 G2 四连杆 18 mm 纵向最伸长极值点；与离线 `audit_policy.py` 共用 `sample_g2_clearance_gaps_m`）。
- **实测桌高校验与障碍物实时同步**：动作前校验 D435 实测桌面平面质量与偏差（`reconcile_perceived_desk_z_m`），超安全裕度直接拒动，通过后通过 `sync_desk_height` 同步更新全部 6 个 MuJoCo 桌面/箱壁障碍物、法兰下限与释放高度。
- **全段实测开度 MoveJ 与原位张爪预检**：原位张爪前按当前实测关节角扫描 `[gap_now, target_gap]`（含 18 mm 极值点）全程净距（`_open_g2_checked` / `check_g2_gap_sweep_clearance`），全部 MoveJ 段（`start->scan`、`scan->policy_start`、`policy_end->scan`）均按确认实际开度预检；`dry-run` 与实机共用 `start->scan` / 开爪预检与首步状态（84 mm、`q_cmd_prev`、零 `dq_prev`）。
- **100 Hz 伺服节拍与夹持期防闪变拦截**：`_send_servo_substeps` 逐子步监控超时并在 RS485/子步延迟后按 `>= sub_dt` 重排，避免过期子步同刻连发；按 `speed_scale` 同步夹爪速度，持物状态（`caught_hw`）拦截 `<= g2_mm + 2 mm` 无效目标，位控开合使用 SDK 原生 `wait=True`。
- **防误锁与防猛压**：`is_g2_object_caught(..., max_gap_mm=40.0)` 过滤大开口瞬时 `st=2`（不向策略观测泄漏）；持物状态下锁止 `target_z >= ee_z`。
- **安全区对齐、电流日志与严格原位复检**：安全抓取区统一对齐 `X∈[275,505], Y∈[-210,95] mm`，逐帧写入 `currents_a` / `efforts_nm`，并严格区分“确认空场”与“观测质量不足（`indeterminate`）”。
