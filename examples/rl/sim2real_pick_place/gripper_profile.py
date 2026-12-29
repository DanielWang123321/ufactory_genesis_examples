"""Gripper geometry profiles and real-hardware I/O adapters for ``sim2real_pick_place``.

Strictly Genesis-free and dependency-minimal so ``rl_runner.py`` and offline
safety/planning modules can share one source of truth across Gripper G2 and
Robotiq 2F-85 without duplicating per-gripper conditionals.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from ufactory.grippers.g2 import (
    G2_LINKAGE_GEOMETRY,
    G2_STATUS_CAUGHT,
    G2_STATUS_STOPPED,
    G2LinkageGeometry,
    g2_gripper_defaults,
    gripper_g2_gap_m_to_sim_drive,
    gripper_g2_sim_drive_to_gap_m,
    is_g2_object_caught,
)
from ufactory.grippers.robotiq import (
    RobotiqLinkageGeometry,
    get_robotiq_spec,
    robotiq_percent_to_register,
)

_G2_DEFAULTS = g2_gripper_defaults()
_ROBOTIQ_2F_85_SPEC = get_robotiq_spec("robotiq_2f_85")

DEFAULT_GRIPPER = "gripper_g2"
SUPPORTED_GRIPPERS: tuple[str, ...] = ("gripper_g2", "robotiq_2f_85")

# Robotiq 2F-85 part-URDF constants (verified by unit test against MuJoCo collision mesh vertices).
ROBOTIQ_2F_85_BASE_JOINT_Z_M = 0.05490452
ROBOTIQ_2F_85_PAD_TIP_Z_M = 0.051020
ROBOTIQ_2F_85_MAX_REACH_GAP_M = 0.01071

# Robotiq 2F-85 status register (gOBJ) values.
ROBOTIQ_OBJ_MOVING = 0
ROBOTIQ_OBJ_DETECTED_OPEN = 1
ROBOTIQ_OBJ_DETECTED_CLOSE = 2
ROBOTIQ_OBJ_AT_REQUESTED = 3
ROBOTIQ_COMM_TIMEOUT_FAULT = 0x09


@dataclass(frozen=True)
class Sim2RealGripperSpec:
    """Geometry, clearance, payload, and conversion profile for one supported gripper."""

    name: str
    display_name: str
    base_link: str
    drive_joint: str
    left_finger_link: str
    right_finger_link: str
    base_joint_z_m: float
    pad_tip_z_m: float
    open_gap_m: float
    policy_open_gap_m: float
    max_reach_gap_m: float
    sim_open_drive: float
    gap_quantization_mm: float
    default_speed_percent: float
    default_force_percent: float
    combined_tool_load_kg: float
    combined_tool_com_mm: tuple[float, float, float]
    linkage: G2LinkageGeometry | RobotiqLinkageGeometry

    @property
    def open_gap_mm(self) -> float:
        return self.open_gap_m * 1000.0

    @property
    def policy_open_gap_mm(self) -> float:
        return self.policy_open_gap_m * 1000.0

    def clamp_gap_m(self, gap_m: float) -> float:
        val = float(gap_m)
        if not math.isfinite(val):
            raise ValueError(f"non-finite {self.name} gap: {gap_m!r}")
        return max(0.0, min(self.open_gap_m, val))

    def gap_m_to_sim_drive(self, gap_m: float) -> float:
        clamped = self.clamp_gap_m(gap_m)
        if self.name == "gripper_g2":
            return gripper_g2_gap_m_to_sim_drive(clamped)
        return _ROBOTIQ_2F_85_SPEC.gap_m_to_sim_drive(clamped)

    def sim_drive_to_gap_m(self, drive_rad: float) -> float:
        if self.name == "gripper_g2":
            return gripper_g2_sim_drive_to_gap_m(drive_rad)
        return _ROBOTIQ_2F_85_SPEC.sim_drive_to_gap_m(drive_rad)

    def pad_heights_below_link6_m(
        self,
        gap_m: float,
        *,
        drive_z_from_link6_m: float,
    ) -> tuple[float, float]:
        """Return ``(pad_center_below_link6_m, pad_tip_below_link6_m)`` at parallel ``gap_m``."""
        q = self.gap_m_to_sim_drive(gap_m)
        fj_z = self.linkage.finger_joint_z_m * math.cos(q) + self.linkage.finger_joint_y_m * math.sin(q)
        pad_ctr = float(drive_z_from_link6_m) + fj_z + self.linkage.pad_center_z_m
        pad_tip = float(drive_z_from_link6_m) + fj_z + self.pad_tip_z_m
        return pad_ctr, pad_tip

    def sample_clearance_gaps_m(
        self,
        *gaps_m: float | None,
        dedup_tol_m: float = 1e-4,
    ) -> list[float]:
        """Return deduplicated gaps spanning inputs, injecting the linkage max-reach peak."""
        raw: list[float] = []
        for g_opt in gaps_m:
            if g_opt is None:
                continue
            raw.append(self.clamp_gap_m(g_opt))
        if not raw:
            return []
        min_g, max_g = min(raw), max(raw)
        if min_g < self.max_reach_gap_m < max_g:
            raw.append(self.max_reach_gap_m)
        unique: list[float] = []
        for g_val in raw:
            if all(abs(g_val - prev) > float(dedup_tol_m) for prev in unique):
                unique.append(g_val)
        return unique


G2_GRIPPER_SPEC = Sim2RealGripperSpec(
    name="gripper_g2",
    display_name="Gripper G2",
    base_link="xarm_gripper_base_link",
    drive_joint="drive_joint",
    left_finger_link="left_finger",
    right_finger_link="right_finger",
    base_joint_z_m=G2_LINKAGE_GEOMETRY.base_joint_z_m,
    pad_tip_z_m=G2_LINKAGE_GEOMETRY.pad_tip_z_m,
    open_gap_m=_G2_DEFAULTS.open_gap_m,
    policy_open_gap_m=_G2_DEFAULTS.open_gap_m,
    max_reach_gap_m=0.018,
    sim_open_drive=_G2_DEFAULTS.open_drive,
    gap_quantization_mm=1.0,
    default_speed_percent=50.0,
    default_force_percent=50.0,
    combined_tool_load_kg=0.874,
    combined_tool_com_mm=(7.0, -1.2, 62.2),
    linkage=G2_LINKAGE_GEOMETRY,
)

ROBOTIQ_2F_85_GRIPPER_SPEC = Sim2RealGripperSpec(
    name="robotiq_2f_85",
    display_name="Robotiq 2F-85",
    base_link="robotiq_2f_85_base_link",
    drive_joint="robotiq_2f_85_drive_joint",
    left_finger_link="robotiq_2f_85_left_finger",
    right_finger_link="robotiq_2f_85_right_finger",
    base_joint_z_m=ROBOTIQ_2F_85_BASE_JOINT_Z_M,
    pad_tip_z_m=ROBOTIQ_2F_85_PAD_TIP_Z_M,
    open_gap_m=_ROBOTIQ_2F_85_SPEC.open_gap_m,
    policy_open_gap_m=_G2_DEFAULTS.open_gap_m,
    max_reach_gap_m=ROBOTIQ_2F_85_MAX_REACH_GAP_M,
    sim_open_drive=_ROBOTIQ_2F_85_SPEC.linkage.drive_lower_rad,
    gap_quantization_mm=85.0 / 255.0,
    default_speed_percent=50.0,
    default_force_percent=15.0,
    combined_tool_load_kg=1.162,
    combined_tool_com_mm=(5.6, -0.1, 53.1),
    linkage=_ROBOTIQ_2F_85_SPEC.linkage,
)

_SPECS: dict[str, Sim2RealGripperSpec] = {
    "gripper_g2": G2_GRIPPER_SPEC,
    "robotiq_2f_85": ROBOTIQ_2F_85_GRIPPER_SPEC,
}


def get_gripper_spec(gripper: str = DEFAULT_GRIPPER) -> Sim2RealGripperSpec:
    """Resolve canonical Sim2Real gripper spec for ``gripper_g2`` or ``robotiq_2f_85``."""
    key = str(gripper).strip()
    if key == "g2":
        key = "gripper_g2"
    try:
        return _SPECS[key]
    except KeyError as exc:
        raise ValueError(f"unsupported gripper {gripper!r}; expected one of {SUPPORTED_GRIPPERS}") from exc


@dataclass(frozen=True)
class GripperStatus:
    """Normalized gripper telemetry shared by dry-run, Stage A, and 25 Hz RL control."""

    gap_mm: float
    raw_status: int
    caught_raw: bool
    stopped: bool
    fault: int
    activated: bool
    raw_register: int | None = None

    def is_caught_valid(self, *, max_caught_gap_mm: float = 40.0) -> bool:
        return bool(self.caught_raw and self.gap_mm <= float(max_caught_gap_mm))

    def to_policy_g2_status(self, *, max_caught_gap_mm: float = 40.0) -> int:
        """Map into the G2 status code expected by ``build_policy_obs``."""
        if self.is_caught_valid(max_caught_gap_mm=max_caught_gap_mm):
            return G2_STATUS_CAUGHT
        return G2_STATUS_STOPPED


class Sim2RealGripperIO(Protocol):
    """Real-hardware protocol decoupling G2 and Robotiq 2F-85 SDK specifics."""

    spec: Sim2RealGripperSpec

    def read_status_readonly(self, arm: Any) -> GripperStatus: ...

    def read_poll_step(self, arm: Any) -> tuple[int, GripperStatus | None]: ...

    def prepare_for_motion(
        self,
        arm: Any,
        *,
        preflight_full_stroke_cb: Callable[[], None] | None = None,
    ) -> None: ...

    def send_gap_async(
        self,
        arm: Any,
        gap_mm: float,
        *,
        speed_percent: float,
        force_percent: float,
    ) -> int: ...

    def move_gap_blocking(
        self,
        arm: Any,
        *,
        pos_mm: float,
        speed_percent: float,
        force_percent: float,
        timeout_s: float = 3.0,
        require_reached: bool = False,
        pos_tol_mm: float = 5.0,
    ) -> dict[str, Any]: ...


class G2HardwareIO:
    """Hardware I/O for UFACTORY Gripper G2 over xArm RS-485."""

    def __init__(self, spec: Sim2RealGripperSpec = G2_GRIPPER_SPEC) -> None:
        self.spec = spec

    @staticmethod
    def _speed_pct_to_mm_s(speed_percent: float) -> int:
        pct = max(0.0, min(100.0, float(speed_percent)))
        return max(15, min(225, int(round(225.0 * pct / 100.0))))

    def read_status_readonly(self, arm: Any) -> GripperStatus:
        err_code, err = arm.get_gripper_err_code(check_baud=False)
        if int(err_code) != 0 or int(err) != 0:
            raise RuntimeError(f"Gripper G2 error: code={err_code}, err={err}; recover manually")
        g_code, g_pos = arm.get_gripper_g2_position(check_baud=False)
        if int(g_code) != 0:
            raise RuntimeError(f"get_gripper_g2_position failed: {g_code}")
        gs_code, g_status = arm.get_gripper_status()
        if int(gs_code) != 0:
            raise RuntimeError(
                f"get_gripper_status failed: code={gs_code}; verify G2 RS485 baudrate manually without automatic switching"
            )
        gap_mm = float(g_pos)
        if not math.isfinite(gap_mm):
            raise RuntimeError(f"non-finite G2 gap: {g_pos!r}")
        st = int(g_status)
        state = st & 0x03
        return GripperStatus(
            gap_mm=max(0.0, min(self.spec.open_gap_mm, gap_mm)),
            raw_status=st,
            caught_raw=is_g2_object_caught(st),
            stopped=(state == G2_STATUS_STOPPED),
            fault=int(err),
            activated=True,
        )

    def read_poll_step(self, arm: Any) -> tuple[int, GripperStatus | None]:
        g_code, g_mm = arm.get_gripper_g2_position(check_baud=False)
        gs_code, g_status = arm.get_gripper_status()
        if int(g_code) != 0 or int(gs_code) != 0:
            return (int(g_code) if int(g_code) != 0 else int(gs_code)), None
        try:
            gap_mm = float(g_mm)
        except (TypeError, ValueError):
            return -1, None
        if not math.isfinite(gap_mm):
            return -1, None
        st = int(g_status)
        state = st & 0x03
        return 0, GripperStatus(
            gap_mm=max(0.0, min(self.spec.open_gap_mm, gap_mm)),
            raw_status=st,
            caught_raw=is_g2_object_caught(st),
            stopped=(state == G2_STATUS_STOPPED),
            fault=0,
            activated=True,
        )

    def prepare_for_motion(
        self,
        arm: Any,
        *,
        preflight_full_stroke_cb: Callable[[], None] | None = None,
    ) -> None:
        del preflight_full_stroke_cb
        g_prep = int(arm.set_gripper_enable(True, check_baud=False))
        if g_prep != 0:
            raise RuntimeError(f"set_gripper_enable failed: {g_prep}")
        g_mode = int(arm.set_gripper_mode(0, check_baud=False))
        if g_mode != 0:
            raise RuntimeError(f"set_gripper_mode failed: {g_mode}")
        gs_code, _ = arm.get_gripper_status()
        if int(gs_code) != 0:
            raise RuntimeError(f"get_gripper_status failed: code={gs_code}")
        if not bool(getattr(getattr(arm, "_arm", None), "gripper_is_support_status", False)):
            raise RuntimeError("Connected G2 gripper does not report status support")

    def send_gap_async(
        self,
        arm: Any,
        gap_mm: float,
        *,
        speed_percent: float,
        force_percent: float,
    ) -> int:
        return int(
            arm.set_gripper_g2_position(
                int(round(float(gap_mm))),
                speed=self._speed_pct_to_mm_s(speed_percent),
                force=max(1, min(100, int(round(float(force_percent))))),
                wait=False,
                wait_motion=False,
                check_baud=False,
            )
        )

    def move_gap_blocking(
        self,
        arm: Any,
        *,
        pos_mm: float,
        speed_percent: float,
        force_percent: float,
        timeout_s: float = 3.0,
        require_reached: bool = False,
        pos_tol_mm: float = 5.0,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        speed_mm_s = self._speed_pct_to_mm_s(speed_percent)
        force = max(1, min(100, int(round(float(force_percent)))))
        code = int(
            arm.set_gripper_g2_position(
                pos=float(pos_mm),
                speed=speed_mm_s,
                force=force,
                wait=True,
                timeout=float(timeout_s),
                wait_motion=False,
                check_baud=False,
            )
        )
        if code != 0:
            raise RuntimeError(f"set_gripper_g2_position({pos_mm}) failed: code={code}")
        sc, status = arm.get_gripper_status()
        gc, gp = arm.get_gripper_g2_position(check_baud=False)
        if int(sc) != 0 or int(gc) != 0:
            raise RuntimeError(f"G2 feedback failed after move to {pos_mm} mm: status_code={sc}, pos_code={gc}")
        final_status = int(status)
        final_state = final_status & 0x03
        final_pos = int(gp)
        if require_reached and (final_state != G2_STATUS_STOPPED or abs(final_pos - float(pos_mm)) > float(pos_tol_mm)):
            raise RuntimeError(
                f"G2 did not reach target {pos_mm:.1f} mm: final_mm={final_pos}, "
                f"g_state={final_state}, status={final_status}"
            )
        return {
            "cmd_mm": float(pos_mm),
            "speed_mm_s": speed_mm_s,
            "force": force,
            "final_mm": final_pos,
            "final_status": final_status,
            "g_state": final_state,
            "object_caught": final_state == G2_STATUS_CAUGHT,
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }


class Robotiq2F85HardwareIO:
    """Hardware I/O for Robotiq 2F-85 over xArm RS-485 Modbus (115200 bps).

    Safety invariants:
    - Never calls ``robotiq_reset()``; raises on any persistent non-zero ``gFLT``.
    - Handles idle transient ``gFLT == 0x09`` via read-only retries.
    - Before activating an unactivated gripper (``gSTA != 3``), requires a full-stroke
      collision preflight callback because activation physically cycles the fingers.
    - Blocking moves verify ``gPR == target_register`` and ``gPO`` stability rather than
      relying on SDK ``robotiq_wait_motion_completed()``, which does not check ``gPR``.
    """

    COMM_TIMEOUT_REREADS = 3
    COMM_TIMEOUT_REREAD_S = 0.10
    POLL_INTERVAL_S = 0.05
    STILL_POLLS = 3
    MIN_MOVE_S = 0.25

    def __init__(
        self,
        spec: Sim2RealGripperSpec = ROBOTIQ_2F_85_GRIPPER_SPEC,
        *,
        gpo_open: int | None = None,
        gpo_closed: int | None = None,
    ) -> None:
        if (gpo_open is None) != (gpo_closed is None):
            raise ValueError("gpo_open and gpo_closed must be provided together or both omitted")
        if gpo_open is not None and gpo_closed is not None:
            o_reg, c_reg = int(gpo_open), int(gpo_closed)
            if not (0 <= o_reg < c_reg <= 255):
                raise ValueError(f"invalid Robotiq calibration registers: gpo_open={o_reg}, gpo_closed={c_reg}")
            self.gpo_open: int | None = o_reg
            self.gpo_closed: int | None = c_reg
        else:
            self.gpo_open = None
            self.gpo_closed = None
        self.spec = spec

    def register_to_gap_mm(self, reg: int) -> float:
        r = max(0, min(255, int(reg)))
        if self.gpo_open is not None and self.gpo_closed is not None:
            span = float(self.gpo_closed - self.gpo_open)
            ratio_open = max(0.0, min(1.0, float(self.gpo_closed - r) / span))
            return ratio_open * self.spec.open_gap_mm
        return _ROBOTIQ_2F_85_SPEC.register_to_gap_m(r) * 1000.0

    def gap_mm_to_register(self, gap_mm: float) -> int:
        val = float(gap_mm)
        if not math.isfinite(val):
            raise ValueError(f"non-finite Robotiq gap_mm: {gap_mm!r}")
        clamped = max(0.0, min(self.spec.open_gap_mm, val))
        if self.gpo_open is not None and self.gpo_closed is not None:
            ratio_closed = 1.0 - clamped / self.spec.open_gap_mm
            return max(0, min(255, int(round(self.gpo_open + ratio_closed * (self.gpo_closed - self.gpo_open)))))
        return _ROBOTIQ_2F_85_SPEC.gap_m_to_register(clamped / 1000.0)

    @staticmethod
    def _read_raw_status(arm: Any) -> tuple[int, dict[str, Any], int]:
        code, _raw = arm.robotiq_get_status(number_of_registers=3, check_baud=False)
        status_raw = getattr(arm, "robotiq_status", {}) or {}
        status: dict[str, Any] = dict(status_raw) if isinstance(status_raw, dict) else {}
        fault = int(status.get("gFLT", getattr(arm, "robotiq_error_code", 0)))
        return int(code), status, fault

    def _status_from_dict(self, status: dict[str, Any], fault: int) -> GripperStatus:
        gpo = int(status.get("gPO", -1))
        if not (0 <= gpo <= 255):
            raise RuntimeError(f"invalid Robotiq gPO register: {status.get('gPO')!r}")
        gobj = int(status.get("gOBJ", 0))
        gsta = int(status.get("gSTA", 0))
        gap_mm = self.register_to_gap_mm(gpo)
        return GripperStatus(
            gap_mm=gap_mm,
            raw_status=gobj,
            caught_raw=(gobj == ROBOTIQ_OBJ_DETECTED_CLOSE),
            stopped=(gobj == ROBOTIQ_OBJ_AT_REQUESTED),
            fault=int(fault),
            activated=(gsta == 3),
            raw_register=gpo,
        )

    def _read_status_clearing_comm_timeout(
        self,
        arm: Any,
        *,
        sleep_s: float,
    ) -> tuple[int, dict[str, Any], int]:
        """Read status, re-reading if transient gFLT=0x09 (>1 s idle) self-clears."""
        code, status, fault = self._read_raw_status(arm)
        for _ in range(self.COMM_TIMEOUT_REREADS):
            if code != 0 or fault != ROBOTIQ_COMM_TIMEOUT_FAULT:
                break
            if sleep_s > 0.0:
                time.sleep(sleep_s)
            code, status, fault = self._read_raw_status(arm)
        return code, status, fault

    def read_status_readonly(self, arm: Any) -> GripperStatus:
        code, status, fault = self._read_status_clearing_comm_timeout(arm, sleep_s=self.COMM_TIMEOUT_REREAD_S)
        if code != 0:
            raise RuntimeError(
                f"robotiq_get_status failed: code={code}; verify Robotiq RS485 baudrate (115200) manually"
            )
        if fault != 0:
            raise RuntimeError(f"Robotiq 2F-85 has fault gFLT={fault}; recover manually before motion")
        return self._status_from_dict(status, fault)

    def read_poll_step(self, arm: Any) -> tuple[int, GripperStatus | None]:
        code, status, fault = self._read_status_clearing_comm_timeout(arm, sleep_s=0.005)
        if code != 0:
            return code, None
        if fault != 0:
            return -100 - int(fault), None
        gpo = status.get("gPO")
        if gpo is None or not (0 <= int(gpo) <= 255):
            return -1, None
        return 0, self._status_from_dict(status, fault)

    def prepare_for_motion(
        self,
        arm: Any,
        *,
        preflight_full_stroke_cb: Callable[[], None] | None = None,
    ) -> None:
        st = self.read_status_readonly(arm)
        if st.activated:
            return
        # Activation physically sweeps the jaws across the full stroke [0, 85 mm].
        if preflight_full_stroke_cb is None:
            raise RuntimeError("Robotiq 2F-85 activation requires a full-stroke clearance preflight callback")
        preflight_full_stroke_cb()
        act_res = arm.robotiq_set_activate(wait=True, check_baud=False)
        act_code = int(act_res[0]) if isinstance(act_res, tuple) else int(act_res)
        if act_code != 0:
            raise RuntimeError(f"robotiq_set_activate failed: code={act_code}")
        st_after = self.read_status_readonly(arm)
        if not st_after.activated:
            raise RuntimeError(f"Robotiq 2F-85 did not report activated (gSTA=3) after activation: {st_after}")

    def send_gap_async(
        self,
        arm: Any,
        gap_mm: float,
        *,
        speed_percent: float,
        force_percent: float,
    ) -> int:
        pos_reg = self.gap_mm_to_register(gap_mm)
        spd_reg = robotiq_percent_to_register(speed_percent)
        frc_reg = robotiq_percent_to_register(force_percent)
        res = arm.robotiq_set_position(
            pos_reg,
            speed=spd_reg,
            force=frc_reg,
            wait=False,
            wait_motion=False,
            auto_enable=False,
        )
        return int(res[0]) if isinstance(res, tuple) else int(res)

    def move_gap_blocking(
        self,
        arm: Any,
        *,
        pos_mm: float,
        speed_percent: float,
        force_percent: float,
        timeout_s: float = 4.0,
        require_reached: bool = False,
        pos_tol_mm: float = 5.0,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        target_reg = self.gap_mm_to_register(pos_mm)
        spd_reg = robotiq_percent_to_register(speed_percent)
        frc_reg = robotiq_percent_to_register(force_percent)
        res = arm.robotiq_set_position(
            target_reg,
            speed=spd_reg,
            force=frc_reg,
            wait=False,
            wait_motion=False,
            auto_enable=False,
        )
        send_code = int(res[0]) if isinstance(res, tuple) else int(res)
        if send_code != 0:
            raise RuntimeError(f"robotiq_set_position({target_reg}) failed: code={send_code}")

        recent_gpo: list[int] = []
        deadline = time.perf_counter() + max(0.5, float(timeout_s))
        last_status: dict[str, Any] = {}
        while True:
            time.sleep(self.POLL_INTERVAL_S)
            code, status, fault = self._read_status_clearing_comm_timeout(arm, sleep_s=self.COMM_TIMEOUT_REREAD_S)
            if code != 0:
                raise RuntimeError(f"Robotiq feedback failed after move to {pos_mm:.1f} mm: code={code}")
            if fault != 0:
                raise RuntimeError(f"Robotiq fault during move to {pos_mm:.1f} mm: gFLT={fault}")
            last_status = status
            gpo = int(status.get("gPO", -1))
            gpr = int(status.get("gPR", -1))
            gobj = int(status.get("gOBJ", 0))
            recent_gpo.append(gpo)
            if len(recent_gpo) > self.STILL_POLLS:
                recent_gpo.pop(0)
            still = len(recent_gpo) == self.STILL_POLLS and len(set(recent_gpo)) == 1
            elapsed = time.perf_counter() - t0
            if (
                gpr == target_reg
                and gobj in (ROBOTIQ_OBJ_DETECTED_OPEN, ROBOTIQ_OBJ_DETECTED_CLOSE, ROBOTIQ_OBJ_AT_REQUESTED)
                and still
                and elapsed >= self.MIN_MOVE_S
            ):
                break
            if time.perf_counter() >= deadline:
                raise RuntimeError(
                    f"Robotiq move to {pos_mm:.1f} mm (reg={target_reg}) timed out after {timeout_s:.1f}s "
                    f"(gPR={gpr}, gPO={gpo}, gOBJ={gobj})"
                )

        final_gpo = int(last_status.get("gPO", -1))
        final_gobj = int(last_status.get("gOBJ", 0))
        final_mm = self.register_to_gap_mm(final_gpo)
        if require_reached and (
            final_gobj != ROBOTIQ_OBJ_AT_REQUESTED or abs(final_mm - float(pos_mm)) > float(pos_tol_mm)
        ):
            raise RuntimeError(
                f"Robotiq 2F-85 did not reach target {pos_mm:.1f} mm: final_mm={final_mm:.2f}, "
                f"gPO={final_gpo}, gOBJ={final_gobj}"
            )
        return {
            "cmd_mm": float(pos_mm),
            "cmd_register": target_reg,
            "speed_register": spd_reg,
            "force_register": frc_reg,
            "final_mm": round(final_mm, 2),
            "final_gpo": final_gpo,
            "final_status": final_gobj,
            "g_state": final_gobj,
            "object_caught": final_gobj == ROBOTIQ_OBJ_DETECTED_CLOSE,
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }


def create_gripper_io(
    gripper: str = DEFAULT_GRIPPER,
    *,
    robotiq_gpo_open: int | None = None,
    robotiq_gpo_closed: int | None = None,
) -> Sim2RealGripperIO:
    """Construct the hardware I/O adapter for ``gripper_g2`` or ``robotiq_2f_85``."""
    spec = get_gripper_spec(gripper)
    if spec.name == "gripper_g2":
        return G2HardwareIO(spec)
    return Robotiq2F85HardwareIO(spec, gpo_open=robotiq_gpo_open, gpo_closed=robotiq_gpo_closed)
