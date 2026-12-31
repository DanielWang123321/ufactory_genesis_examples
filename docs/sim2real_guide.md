# Sim2Real 真机部署与轨迹碰撞检查手册

适用案例：`examples/rl/sim2real_pick_place/`（`xArm6` + `Gripper G2` / `Robotiq 2F-85` + `RealSense D435` / `Orbbec Gemini 305`）。

## 安全约束

1. 严禁自动清错（`rl_runner.py` / `gripper_spec.py` 不调用 `clean_error` / `clean_warn` / `robotiq_reset`）；遇故障人工确认后处理。
2. 必须逐级放行：`--mode dry-run`（只读；视觉定位失败或首步护栏拒绝均非 0 退出）→ `--mode air-test --confirm-motion`（`+80 mm` 悬空）→ `--mode live --confirm-motion`。
3. 首次实机建议 `--speed-scale 0.6`，急停按钮可达，桌面清空，红块放入安全抓区 `X∈[275,505], Y∈[-210,95] mm`。
4. 运动模式加载权重时强制要求同目录下存在配套 `resolved_config.yaml` 与 `*.checkpoint_meta.json`（元数据校验通过后才以 `weights_only=True` 加载 Actor）。
5. 标定文件绑定：传入 `--calib` 时强制校验相机型号（`d435` 或 `gemini_305`）、相机 SN 与实机一致、以及运动模式下包含且匹配机械臂 `robot_sn`，并按对应参考流（`color` / `left`）解析外参；未传 `--calib` 时默认使用 `ufactory-genesis` 内置资产中的 URDF + 相机 CAD 外参（推荐优先使用并核验 `dry-run` 桌面高度偏差在 `±3 mm` 内）。
6. 故障、护栏拒绝与持物超时策略：设备身份校验通过前失败不会向设备发送 `set_state(4)`；进入运动流程后若发生读取/下发异常、任意 `guard_reject:*`（含加速度限幅后目标、插值子步与非有限 IK 检查失败），或超时结束时仍处于夹持/未确认松开（`live` 模式开度 `< 55 mm` 或读爪失败），执行器立即发送 `set_state(4)` 就地停机、不自动切模式/张爪/回扫描位、不继续下一轮并以非 0 退出码终止。
7. 验收判据边界：扫描位腕部 D435 无法直视箱底，`grasp_detected`（仅认硬件 `caught`）、`release_detected`（须在合理持物开度或持续 `caught` 下进入箱口且指垫中心高度 `>= rim_z` 后由夹持转为张开释放；箱外/箱内空合至 `< 22 mm` 且未 `caught` 时立即清零 `carrying_cube`/`held_over_box`）与 `spawn_zone_cleared`（前置校验 RGB 曝光、有效深度覆盖、桌面平面拟合与 spawn ROI 可见性，黑帧/零深度统一判 `indeterminate`，起始区残留红块判未清空）均为**代理信号**，`passed_20_95` 仅统计 `mode == "live"` 且仍须人工或箱内视角确认真实落箱。

## 内置真机加固机制（`rl_runner.py` / `gripper_spec.py` / `perception.py` / `box_geometry.py`）

- **统一动态开度、等比例加速度限幅与离散制动包络**：`max_step_jump_rad=0.15`，采用等比例缩放加速度限幅（保持多关节坐标比例不畸变）与临近工作区/法兰底面的离散制动包络（提前 1–2 拍平滑减速防过冲急停），并对限幅后的目标及全部 4 个线性插值子步逐点复核工作区、法兰下限、`block_descent`、关节加速度与最小净距（`--min-clearance-mm`，默认 `3.0 mm`，按真实物理箱壁及动态开度采样含四连杆纵向最伸长极值点：G2 `18.0 mm`、2F-85 `10.71 mm`；与离线 `audit_policy.py` 共用 `sample_gripper_clearance_gaps_m`）。
- **实测桌高校验与障碍物实时同步**：动作前校验 D435 实测桌面平面质量与偏差（`reconcile_perceived_desk_z_m`），超安全裕度直接拒动，通过后通过 `sync_desk_height` 同步更新全部 6 个 MuJoCo 桌面/箱壁障碍物、法兰下限与释放高度。
- **全段实测开度 MoveJ 与原位张爪净距检查**：原位张爪前按当前实测关节角扫描 `[gap_now, target_gap]`（含极值点）全程净距（`_open_g2_checked` / `check_gripper_gap_sweep_clearance`），全部 MoveJ 段（`start->scan`、`scan->policy_start`、`policy_end->scan`）均按确认实际开度做轨迹净距检查；`dry-run` 与实机共用 `start->scan` / 开爪净距检查与首步状态（84 mm、`q_cmd_prev`、零 `dq_prev`）。
- **100 Hz 伺服节拍与夹持期防闪变拦截**：`_send_servo_substeps` 逐子步监控超时并在 RS485/子步延迟后按 `>= sub_dt` 重排，避免过期子步同刻连发；按 `speed_scale` 同步夹爪速度，持物状态（`caught_hw`）拦截 `<= g2_mm + 2 mm` 无效目标，位控开合支持 G2 原生 `wait=True` 与 2F-85 寄存器回显稳定等待。
- **防误锁与防猛压**：`is_g2_object_caught(..., max_gap_mm=40.0)` / `GripperStatus.is_caught_valid()` 过滤大开口瞬时夹持标志（不向策略观测泄漏）；持物状态下锁止 `target_z >= ee_z`。
- **安全区对齐、电流日志与严格原位复检**：安全抓取区统一对齐 `X∈[275,505], Y∈[-210,95] mm`，逐帧写入 `currents_a` / `efforts_nm`，并严格区分“确认空场”与“观测质量不足（`indeterminate`）”。

## Robotiq 2F-85 专项说明（`--gripper robotiq_2f_85`）

- **零样本复用条件**：装配 `camera_stand`（`3 mm`）+ `robotiq_mounting`（`11 mm`）+ `2F-85` 时，30 mm 夹持位指垫中心距法兰 `157.24 mm`（较 G2 短 `2.03 mm`）、指尖距法兰 `176.25 mm`（较 G2 短 `3.02 mm`）、D435 相机外参完全不变，可直接零样本复用 G2 训练权重（`model_1200.pt`），无需重训。
- **负载与碰撞灵敏度**：更换至 2F-85 后，工具总负载由 G2 组合的 `0.874 kg` 变为 `1.162 kg`，质心 `[5.6, -0.1, 53.1] mm`；首次运动可通过 `--apply-controller-params --collision-sensitivity 3`（需配合 `--mode air-test --confirm-motion` 与 `--expected-sn`）一次性写入并保存至控制器。
- **激活与低力保护**：`dry-run` 绝不激活或运动 2F-85；若 `gSTA != 3`，仅在运动模式到达扫描位并通过 `[0, 85 mm]` 全行程 MuJoCo 净距检查后才执行 `robotiq_set_activate(wait=True, check_baud=False)`。默认夹持力为 `15%`（约 `50 N`，可通过 `--gripper-force-pct` 调整），防止过大力压损轻质方块。
- **状态映射与瞬态 `gFLT=0x09`**：25 Hz 伺服环调用 `robotiq_get_status(number_of_registers=3, check_baud=False)`（单次 `~3.5 ms`），将 `gOBJ=2` 且开度 `<= 40 mm` 映射为策略夹持信号；超过 1 秒未通信后首次读取常见的瞬态 `gFLT=0x09` 会在重读清零后放行，持续 `gFLT=0x09` 或任意其他故障码立即按硬件故障停机；如需按实机开闭寄存器微调线性映射，可传 `--robotiq-gpo-open` / `--robotiq-gpo-closed`。

## Orbbec Gemini 305 专项说明（`--camera gemini_305`）

- **依赖与资产前提**：运行环境需安装可选依赖 `pip install -e ".[rl,real,orbbec]"`（`pyorbbecsdk2>=2.1.2`）。因上游厂商 CAD 缺乏开源再分发许可，`gemini_305` 网格资产未打包进 PyPI wheel，需使用 `ufactory-genesis` 源码 editable 安装。
- **分辨率与外参**：默认分辨率与 D435 统一为 **`848×480 @ 30 fps`**（亦可通过 `--camera-res` 切换 `1280×720` / `640×480` / `1280×800`）；默认直接复用 URDF CAD 外参 `[67.496, -8.997, 22.020] mm, RPY=[0°, 0°, 90°]`（`gemini_305_left_optical_frame`），实测经 8 参数有理畸变重映射后无需单机标定。
- **负载与零样本复用**：Gemini 305（`68 g`）较 D435（`75 g`）轻 `7 g`，`--apply-controller-params` 下组合总负载自动调整为 `0.867 kg`（G2）/ `1.155 kg`（2F-85）；RL Actor 仅接收基座系 3D 位姿，可直接免重训复用 `model_1200.pt`。
- **曝光与感知预设**：默认启用彩色自动曝光参考（`ae_reference=1`），并在 `camera_spec.py` 中配置适配其色彩与被动双目噪声特性的 `red_sat_min=95`、`ransac_thresh_m=0.006 m`、`min_depth_m=0.08 m`、`scan_flange_pos_m=(0.300, 0.000, 0.325)`、`scan_warmup_frames=28` 及 `desk_z_nominal_m=-0.0080`（可通过 `--desk-z-mm` 覆盖）；`capture_and_detect()` 在 `warmup` 前调用 `flush_frames()` 清空 `pyorbbecsdk` 10 帧内部 FIFO 队列以杜绝回程/等待后的陈旧帧。
