"""Force-free Asymmetric PPO Sim2Real environment for xArm6 + Gripper G2 box pick-and-place.

Kept decoupled from cross-task ``examples.*`` modules (only imports
``examples.rl.sim2real_pick_place.*``). The Actor receives only deployable observations
(``obs["policy"]``, 33 dims: zero force/tactile inputs and frozen noisy initial
cube scan); the Critic receives privileged truth and DR parameters
(``obs["critic"]``, 52 dims).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import yaml
from ufactory.config import load_robot_config
from ufactory.manipulation.packaging.scene import (
    BLOCK_COLOR,
    CARDBOARD_COLOR,
    CARDBOARD_FRICTION,
    FINGER_FRICTION_MU,
    TABLE_TOP_COLOR,
    color_rough,
)
from ufactory.robots.params import get_robot_params
from ufactory.simulation import (
    JointServoDrive,
    add_contact_force_sensor,
    add_contact_sensor,
    configure_g2_mimic_constraints,
    make_rigid_options,
    reset_scene_sensors,
    robot_base_link,
    step_batched_arm_firmware_subticks,
    validate_g2_contact_substeps,
)
from ufactory.simulation.collision import apply_collision_geometry_filters
from ufactory.simulation.g2_adapter import apply_batch_control, configure_g2_drive, pad_centers
from ufactory.simulation.g2_controller import G2Controller
from ufactory.simulation.g2_model import G2Model
from ufactory.simulation.linkage_gripper import linkage_pad_gap_m
from ufactory.simulation.robotiq_adapter import (
    apply_robotiq_batch_control,
    configure_robotiq_drive,
    configure_robotiq_mimic_constraints,
    robotiq_pad_centers,
    validate_robotiq_contact_substeps,
)
from ufactory.simulation.robotiq_controller import RobotiqController
from ufactory.simulation.robotiq_model import RobotiqModel
from ufactory.trajectory.scene import gripper_dof_multipliers
from ufactory.visualization.glb import glb_pbr_surfaces, glb_view_surface
from ufactory.visualization.viewer import prime_visual_states, start_deferred_viewer

from examples.rl.sim2real_pick_place.box_geometry import (
    DEFAULT_EXPECTED_SN,
    JOINT_NAMES_6,
    BoxTaskSpec,
    choose_symmetric_yaw_deg,
    compose_calibrated_urdf,
    gripper_pad_heights_below_link6_m,
    urdf_drive_joint_z_from_link6,
)
from examples.rl.sim2real_pick_place.camera_spec import DEFAULT_CAMERA, get_camera_spec
from examples.rl.sim2real_pick_place.gripper_spec import DEFAULT_GRIPPER, get_gripper_spec

NUM_POLICY_OBS = 33
NUM_CRITIC_OBS = 52
NUM_ACTIONS = 4
DEFAULT_TRAIN_CONFIG_PATH = Path(__file__).with_name("train_config.yaml")


def _wrap180_torch(deg: torch.Tensor) -> torch.Tensor:
    return torch.remainder(deg + 180.0, 360.0) - 180.0


def _yaw_deg_to_down_quat_wxyz(yaw_deg: torch.Tensor) -> torch.Tensor:
    """Gripper-down quaternion for extrinsic XYZ Euler ``(pi, 0, yaw_deg)`` in ``(w, x, y, z)``."""
    half = 0.5 * torch.deg2rad(yaw_deg)
    zeros = torch.zeros_like(half)
    return torch.stack([zeros, torch.cos(half), torch.sin(half), zeros], dim=-1)


class Sim2RealBoxPickPlaceEnv:
    """Batched Genesis 1.7.0 environment implementing ``BatchedEnvProtocol``."""

    def __init__(
        self,
        *,
        num_envs: int | None = None,
        train_config_path: str | Path = DEFAULT_TRAIN_CONFIG_PATH,
        env_cfg: Mapping[str, Any] | None = None,
        reward_cfg: Mapping[str, Any] | None = None,
        gripper: str | None = None,
        camera: str | None = None,
        gripper_speed_percent: float | None = None,
        gripper_force_percent: float | None = None,
        dr_enabled: bool | None = None,
        show_viewer: bool = False,
        high_fidelity: bool = False,
        capture: bool = False,
        device: str | None = None,
        seed: int = 1,
    ) -> None:
        import genesis as gs

        self._gs = gs
        raw_cfg = yaml.safe_load(Path(train_config_path).read_text(encoding="utf-8"))
        base_env_cfg = dict(raw_cfg["environment"])
        if env_cfg is not None:
            base_env_cfg.update(dict(env_cfg))
        self.cfg: dict[str, Any] = base_env_cfg
        self.reward_cfg: dict[str, Any] = dict(reward_cfg if reward_cfg is not None else raw_cfg["reward"])
        self.dr_cfg: dict[str, Any] = dict(self.cfg.get("dr", {}))
        self.dr_enabled = bool(self.dr_cfg.get("enabled", True) if dr_enabled is None else dr_enabled)

        resolved_gripper = gripper if gripper is not None else str(self.cfg.get("gripper", DEFAULT_GRIPPER))
        self.gripper_spec = get_gripper_spec(resolved_gripper)
        self.gripper_name = self.gripper_spec.name
        resolved_camera = camera if camera is not None else str(self.cfg.get("camera", DEFAULT_CAMERA))
        self.camera_spec = get_camera_spec(resolved_camera)
        self.camera_name = self.camera_spec.name

        self.num_envs = int(num_envs if num_envs is not None else self.cfg["num_envs"])
        self.num_obs = NUM_POLICY_OBS
        self.num_privileged_obs = NUM_CRITIC_OBS
        self.num_actions = NUM_ACTIONS
        self.ctrl_dt = float(self.cfg.get("ctrl_dt", 0.04))
        self.sim_rate_hz = int(self.cfg.get("sim_rate_hz", 250))
        self.sim_dt = 1.0 / float(self.sim_rate_hz)
        self.substeps = int(self.cfg.get("substeps", 2))
        self.n_phys_steps = max(1, int(round(self.ctrl_dt / self.sim_dt)))
        self.max_episode_length = int(round(float(self.cfg.get("episode_length_s", 8.0)) / self.ctrl_dt))
        if self.gripper_name == "gripper_g2":
            validate_g2_contact_substeps(dt=self.sim_dt, substeps=self.substeps)
        else:
            validate_robotiq_contact_substeps(dt=self.sim_dt, substeps=self.substeps, variant=self.gripper_name)

        self.high_fidelity = bool(high_fidelity or capture)
        self.show_viewer = bool(show_viewer)
        self.capture = bool(capture)

        if not getattr(gs, "_initialized", False):
            backend = gs.cpu if device == "cpu" else gs.gpu
            try:
                gs.init(backend=backend, precision="32", logging_level="warning", seed=int(seed))
            except Exception:
                gs.init(backend=gs.cpu, precision="32", logging_level="warning", seed=int(seed))
        self.device = torch.device(gs.device)
        self.dtype = gs.tc_float
        torch.manual_seed(int(seed))

        self.robot_config = load_robot_config("xarm6", gripper=self.gripper_name, task="packaging")
        self.box_spec = BoxTaskSpec.from_packaging_yaml()
        self.urdf_path = compose_calibrated_urdf(
            DEFAULT_EXPECTED_SN, gripper=self.gripper_name, camera=self.camera_name
        )
        self.z_desk_nominal = float(self.cfg.get("z_desk_m", -0.0061))
        self.cube_size = float(self.box_spec.cube_size_m)
        self.cube_mass_nominal = float(self.box_spec.cube_mass_kg)
        self.box_cx, self.box_cy = self.box_spec.box_center_xy_m
        self.box_ox, self.box_oy, self.box_oz = self.box_spec.box_outer_size_m
        self.box_wall_t = float(self.box_spec.box_wall_thickness_m)
        self.box_floor_h = float(self.box_spec.box_floor_top_z_m)
        self.rim_z_nominal = self.z_desk_nominal + self.box_floor_h + self.box_oz

        drive_z = urdf_drive_joint_z_from_link6(self.urdf_path, gripper=self.gripper_name)
        self.pad_center_below_link6_m, self.tip_below_cube_m = gripper_pad_heights_below_link6_m(
            self.cube_size, drive_z_from_link6_m=drive_z, gripper=self.gripper_name
        )
        self.cube_tip_clearance_m = float(self.cfg.get("cube_tip_clearance_m", 0.005))
        self.rim_clearance_m = float(self.cfg.get("rim_clearance_m", 0.040))
        self.z_flange_floor_m = self.z_desk_nominal + self.cube_tip_clearance_m + self.tip_below_cube_m
        self.z_release_flange_m = max(
            self.rim_z_nominal + self.box_spec.release_bottom_clearance_m + self.tip_below_cube_m + 0.005,
            0.385,
        )
        self.z_release_tip_m = self.z_release_flange_m - self.pad_center_below_link6_m

        self.pre_grasp_gap_m = float(self.cfg.get("pre_grasp_gap_m", self.gripper_spec.policy_open_gap_m))
        self.close_floor_gap_m = float(self.cfg.get("close_floor_gap_m", 0.015))
        self.release_gap_m = float(self.cfg.get("release_gap_m", 0.055))
        self.action_scale_xyz = float(self.cfg.get("action_scale_xyz_m", 0.012))
        self.action_scale_gap = float(self.cfg.get("action_scale_gap_m", 0.008))
        self.action_clip = float(self.cfg.get("action_clip", 1.0))
        self.setpoint_leash_m = float(self.cfg.get("setpoint_leash_m", 0.030))
        if gripper_speed_percent is not None:
            self.gripper_speed_percent = float(gripper_speed_percent)
        elif "gripper_speed_percent" in self.cfg:
            self.gripper_speed_percent = float(self.cfg["gripper_speed_percent"])
        elif self.gripper_name == "gripper_g2":
            self.gripper_speed_percent = float(
                self.cfg.get("g2_speed_percent", self.gripper_spec.default_speed_percent)
            )
        else:
            self.gripper_speed_percent = float(self.gripper_spec.default_speed_percent)
        if gripper_force_percent is not None:
            self.gripper_force_percent = float(gripper_force_percent)
        elif "gripper_force_percent" in self.cfg:
            self.gripper_force_percent = float(self.cfg["gripper_force_percent"])
        elif self.gripper_name == "gripper_g2":
            self.gripper_force_percent = float(
                self.cfg.get("g2_force_percent", self.gripper_spec.default_force_percent)
            )
        else:
            self.gripper_force_percent = float(self.gripper_spec.default_force_percent)
        self.g2_speed_percent = self.gripper_speed_percent
        self.g2_force_percent = self.gripper_force_percent
        self.carry_j6_clamp_deg = float(self.cfg.get("carry_j6_clamp_deg", 35.0))
        self.success_hold_steps = int(self.cfg.get("success_hold_steps", 5))
        self.g2_caught_force_thr_n = float(self.cfg.get("g2_caught_force_threshold_n", 0.5))
        self.g2_caught_gap_min_m = float(self.cfg.get("g2_caught_gap_min_m", 0.015))
        self.g2_caught_gap_max_m = float(self.cfg.get("g2_caught_gap_max_m", 0.042))
        self.ws_x = tuple(float(v) for v in self.cfg.get("workspace_x_m", [0.220, 0.540]))
        self.ws_y = tuple(float(v) for v in self.cfg.get("workspace_y_m", [-0.250, 0.350]))
        self.ws_z_max = float(self.cfg.get("workspace_z_max_m", 0.440))
        self.spawn_x = tuple(float(v) for v in self.cfg.get("spawn_x_range_m", [0.275, 0.505]))
        self.spawn_y = tuple(float(v) for v in self.cfg.get("spawn_y_range_m", [-0.210, 0.095]))
        self.spawn_yaw = tuple(float(v) for v in self.cfg.get("spawn_yaw_range_deg", [-45.0, 45.0]))
        self.scan_flange_pos = tuple(float(v) for v in self.cfg.get("scan_flange_pos_m", [0.320, 0.000, 0.380]))

        self.gripper_model: Any = (
            G2Model.load() if self.gripper_name == "gripper_g2" else RobotiqModel.load(self.gripper_name)
        )
        self.g2_model = self.gripper_model
        self._build_scene()
        self._init_buffers()
        self.reset()
        if self.show_viewer:
            prime_visual_states(self.scene)
            start_deferred_viewer(self.scene)

    def _build_scene(self) -> None:
        gs = self._gs
        constraint_timeconst = max(0.005, 2.0 * self.sim_dt / self.substeps)
        self.scene = gs.Scene(
            show_viewer=False,
            sim_options=gs.options.SimOptions(dt=self.sim_dt, substeps=self.substeps),
            rigid_options=make_rigid_options(
                gs,
                constraint_solver="newton",
                friction_cone="pyramidal",
                contact_resolution="convex",
                enable_collision=True,
                enable_joint_limit=True,
                batch_dofs_info=True,
                batch_links_info=True,
                iterations=50,
                constraint_timeconst=float(constraint_timeconst),
                use_gjk_collision=True,
            ),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(1.40, -0.80, 0.72),
                camera_lookat=(0.30, 0.10, 0.22),
                camera_fov=38,
                refresh_rate=60,
            ),
            vis_options=gs.options.VisOptions(show_world_frame=False, plane_reflection=False),
        )

        self.table = self.scene.add_entity(
            gs.morphs.Box(size=(1.2, 1.2, 0.040), pos=(0.32, 0.08, self.z_desk_nominal - 0.020), fixed=True),
            material=gs.materials.Rigid(friction=0.9),
            surface=color_rough(TABLE_TOP_COLOR),
        )

        bx, by = self.box_cx, self.box_cy
        ox, oy, oz = self.box_ox, self.box_oy, self.box_oz
        tw, fh = self.box_wall_t, self.box_floor_h
        iz0 = self.z_desk_nominal + fh
        panel_specs = (
            ((ox, oy, fh), (bx, by, self.z_desk_nominal + fh * 0.5)),
            ((ox, tw, oz), (bx, by - oy * 0.5 + tw * 0.5, iz0 + oz * 0.5)),
            ((ox, tw, oz), (bx, by + oy * 0.5 - tw * 0.5, iz0 + oz * 0.5)),
            ((tw, oy - 2.0 * tw, oz), (bx - ox * 0.5 + tw * 0.5, by, iz0 + oz * 0.5)),
            ((tw, oy - 2.0 * tw, oz), (bx + ox * 0.5 - tw * 0.5, by, iz0 + oz * 0.5)),
        )
        self.box_panels = [
            self.scene.add_entity(
                gs.morphs.Box(size=sz, pos=pos, fixed=True),
                material=gs.materials.Rigid(friction=CARDBOARD_FRICTION),
                surface=color_rough(CARDBOARD_COLOR),
            )
            for sz, pos in panel_specs
        ]

        if self.high_fidelity:
            with glb_pbr_surfaces():
                self.robot = self.scene.add_entity(
                    gs.morphs.URDF(file=str(self.urdf_path), pos=(0.0, 0.0, 0.0), fixed=True),
                    surface=glb_view_surface(),
                )
        else:
            self.robot = self.scene.add_entity(
                gs.morphs.URDF(file=str(self.urdf_path), pos=(0.0, 0.0, 0.0), fixed=True)
            )

        self.obj = self.scene.add_entity(
            gs.morphs.Box(
                size=(self.cube_size, self.cube_size, self.cube_size),
                pos=(0.35, -0.05, self.z_desk_nominal + self.cube_size * 0.5),
                fixed=False,
            ),
            surface=color_rough(BLOCK_COLOR),
        )

        # Only add offscreen cameras when headless (prevents pyrender 4:3 viewer stretch).
        self.camera = None
        if self.capture and not self.show_viewer:
            self.camera = self.scene.add_camera(
                res=(1280, 720),
                pos=(1.35, -0.78, 0.72),
                lookat=(0.28, 0.08, 0.24),
                fov=42,
            )

        apply_collision_geometry_filters(self.robot, self.robot_config.gripper.excluded_geometry_pairs)
        self.left_finger_link = self.robot.get_link(self.gripper_spec.left_finger_link)
        self.right_finger_link = self.robot.get_link(self.gripper_spec.right_finger_link)
        self.ee_link = self.robot.get_link("link6")
        base_link = robot_base_link(self.robot)

        self.left_contact_sensor = add_contact_force_sensor(
            self.scene, self.left_finger_link, keep_entities=(self.obj,), gs_module=gs
        )
        self.right_contact_sensor = add_contact_force_sensor(
            self.scene, self.right_finger_link, keep_entities=(self.obj,), gs_module=gs
        )
        self.table_robot_contact_sensor = add_contact_sensor(
            self.scene, self.table.links[0], keep_entities=(self.robot,), exclude_links=(base_link,), gs_module=gs
        )
        self.box_robot_contact_sensors = [
            add_contact_sensor(
                self.scene, panel.links[0], keep_entities=(self.robot,), exclude_links=(base_link,), gs_module=gs
            )
            for panel in self.box_panels
        ]

        self.scene.build(n_envs=self.num_envs)
        if self.gripper_name == "gripper_g2":
            configure_g2_mimic_constraints(self.robot)
        else:
            configure_robotiq_mimic_constraints(self.robot, self.gripper_name)

        self.arm_dof_idx = [self.robot.get_joint(n).dofs_idx_local[0] for n in JOINT_NAMES_6]
        JointServoDrive.configure_entity(self.robot, self.arm_dof_idx, robot_params=self.robot_config)
        self.left_finger_link.set_friction(float(FINGER_FRICTION_MU))
        self.right_finger_link.set_friction(float(FINGER_FRICTION_MU))
        if self.gripper_name == "gripper_g2":
            self.gripper_dof_idx, self.all_gripper_dof_idx = configure_g2_drive(
                self.robot,
                damping=float(self.robot_config.gripper.damping),
                frictionloss=float(self.robot_config.gripper.frictionloss),
            )
        else:
            self.gripper_dof_idx, self.all_gripper_dof_idx = configure_robotiq_drive(
                self.robot,
                self.gripper_name,
                damping=float(self.robot_config.gripper.damping),
                frictionloss=float(self.robot_config.gripper.frictionloss),
            )
        self.grip_dof_idx = self.all_gripper_dof_idx
        self.grip_mults = gripper_dof_multipliers(get_robot_params("xarm6", gripper=self.gripper_name).gripper)
        self.obj.set_friction(1.0)
        self.obj.set_links_mass(
            torch.full((self.num_envs, 1), self.cube_mass_nominal, device=self.device, dtype=self.dtype),
            links_idx_local=[0],
        )

        lows_t, highs_t = self.robot.get_dofs_limit(self.arm_dof_idx)
        self.joint_lower = (lows_t[0] if lows_t.ndim == 2 else lows_t).to(device=self.device, dtype=self.dtype)
        self.joint_upper = (highs_t[0] if highs_t.ndim == 2 else highs_t).to(device=self.device, dtype=self.dtype)

        if self.gripper_name == "gripper_g2":
            self.gripper_controller: Any = G2Controller(
                self.gripper_model,
                num_envs=self.num_envs,
                device=self.device,
                dtype=self.dtype,
                initial_position_mm=self.pre_grasp_gap_m * 1000.0,
            )
        else:
            self.gripper_controller = RobotiqController(
                self.gripper_model,
                num_envs=self.num_envs,
                device=self.device,
                dtype=self.dtype,
                initial_position_mm=self.pre_grasp_gap_m * 1000.0,
            )
        self.g2_controller = self.gripper_controller
        self.arm_servo = JointServoDrive.from_robot_params(
            self.robot_config,
            enable_delay=False,
            enable_integral=True,
            num_envs=self.num_envs,
            device=self.device,
            dtype=self.dtype,
        )

        # Reference home seed matching Stage A SCAN pose.
        self._scan_pos_t = torch.tensor([self.scan_flange_pos], device=self.device, dtype=self.dtype).expand(
            self.num_envs, 3
        )
        q_seed = torch.tensor([[0.0, -0.35, -0.95, 0.0, 1.30, 0.0]], device=self.device, dtype=self.dtype).expand(
            self.num_envs, 6
        )
        full_seed = self.robot.get_qpos().detach().clone()
        full_seed[:, self.arm_dof_idx] = q_seed
        q_home_sol = self.robot.inverse_kinematics(
            link=self.ee_link,
            pos=self._scan_pos_t,
            quat=_yaw_deg_to_down_quat_wxyz(torch.zeros(self.num_envs, device=self.device, dtype=self.dtype)),
            dofs_idx_local=self.arm_dof_idx,
            init_qpos=full_seed,
            damping=0.01,
            respect_joint_limit=True,
            max_samples=1,
        )
        self.scan_q_seed = q_home_sol[0, self.arm_dof_idx].detach().clone()

    def _init_buffers(self) -> None:
        b, dev, dt = self.num_envs, self.device, self.dtype
        self.episode_length_buf = torch.zeros(b, device=dev, dtype=torch.long)
        self.total_env_steps = 0
        self.ep_return = torch.zeros(b, device=dev, dtype=dt)
        self.prev_actions = torch.zeros(b, NUM_ACTIONS, device=dev, dtype=dt)

        self.ee_setpoint = self._scan_pos_t.clone()
        self.q_target = self.scan_q_seed.unsqueeze(0).repeat(b, 1)
        self.gap_cmd = torch.full((b,), self.pre_grasp_gap_m, device=dev, dtype=dt)

        delay_range = self.dr_cfg.get("g2_delay_steps_range", [2, 3])
        self._max_g2_delay = max(1, int(delay_range[1]))
        self._g2_cmd_fifo = torch.full((b, self._max_g2_delay + 1), self.pre_grasp_gap_m, device=dev, dtype=dt)
        self.g2_delay_steps = torch.zeros(b, device=dev, dtype=torch.long)

        # Privileged contact signals (kept separate from Actor observations).
        self.left_contact_force = torch.zeros(b, device=dev, dtype=dt)
        self.right_contact_force = torch.zeros(b, device=dev, dtype=dt)
        self.robot_box_contact = torch.zeros(b, device=dev, dtype=torch.bool)
        self.robot_table_contact = torch.zeros(b, device=dev, dtype=torch.bool)
        # Latched binary hardware-like G2 caught bit (updated only in step/reset).
        self.g2_caught_bit = torch.zeros(b, device=dev, dtype=dt)

        # Frozen initial D435 scan observations & per-env DR parameters.
        self.cube_xy_obs = torch.zeros(b, 2, device=dev, dtype=dt)
        self.cube_top_z_obs = torch.full((b,), self.z_desk_nominal + self.cube_size, device=dev, dtype=dt)
        self.aligned_yaw_deg = torch.zeros(b, device=dev, dtype=dt)
        self.box_yaw_deg = torch.zeros(b, device=dev, dtype=dt)
        self.box_xy_obs = torch.tensor([[self.box_cx, self.box_cy]], device=dev, dtype=dt).repeat(b, 1)
        self.z_desk_true = torch.full((b,), self.z_desk_nominal, device=dev, dtype=dt)
        self.dr_cube_mass_kg = torch.full((b,), self.cube_mass_nominal, device=dev, dtype=dt)
        self.dr_cube_friction = torch.full((b,), 1.0, device=dev, dtype=dt)
        self.dr_g2_pad_comp_m = torch.zeros(b, device=dev, dtype=dt)

        # Stage flags & episode stats.
        self.ever_grasped = torch.zeros(b, device=dev, dtype=torch.bool)
        self.ever_lifted_rim = torch.zeros(b, device=dev, dtype=torch.bool)
        self.ever_over_box = torch.zeros(b, device=dev, dtype=torch.bool)
        self.hold_steps = torch.zeros(b, device=dev, dtype=torch.long)
        self.ik_rejects = torch.zeros(b, device=dev, dtype=dt)
        self.box_contact_steps = torch.zeros(b, device=dev, dtype=dt)
        self.table_contact_steps = torch.zeros(b, device=dev, dtype=dt)
        self.extras: dict[str, Any] = {}

    def measured_gap_m(self) -> torch.Tensor:
        drive_q = self.robot.get_dofs_position(self.gripper_dof_idx).reshape(self.num_envs)
        return linkage_pad_gap_m(drive_q, self.gripper_spec.linkage).clamp(0.0, self.gripper_spec.open_gap_m)

    def _pad_centers(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.gripper_name == "gripper_g2":
            return pad_centers(self.gripper_model, self.left_finger_link, self.right_finger_link)
        return robotiq_pad_centers(self.gripper_model, self.left_finger_link, self.right_finger_link)

    def _scheduled_yaw_deg(self, target_xy: torch.Tensor) -> torch.Tensor:
        j1_deg = torch.rad2deg(torch.atan2(target_xy[:, 1], target_xy[:, 0]))
        t = ((target_xy[:, 1] - self.spawn_y[1]) / max(1e-6, self.box_cy - self.spawn_y[1])).clamp(0.0, 1.0)
        yaw_raw = self.aligned_yaw_deg + t * _wrap180_torch(self.box_yaw_deg - self.aligned_yaw_deg)
        j6_clamped = _wrap180_torch(j1_deg - yaw_raw).clamp(-45.0, 45.0)
        return j1_deg - j6_clamped

    def _cube_in_box_mask(self, cube_pos: torch.Tensor) -> torch.Tensor:
        half_in_x = self.box_ox * 0.5 - self.box_wall_t - 0.015
        half_in_y = self.box_oy * 0.5 - self.box_wall_t - 0.015
        in_x = (cube_pos[:, 0] - self.box_cx).abs() <= half_in_x
        in_y = (cube_pos[:, 1] - self.box_cy).abs() <= half_in_y
        bottom_z = cube_pos[:, 2] - self.cube_size * 0.5
        floor_z = self.z_desk_nominal + self.box_floor_h
        return in_x & in_y & (bottom_z >= floor_z - 0.015) & (bottom_z <= self.rim_z_nominal + 0.010)

    def _cube_over_box_xy_mask(self, cube_pos: torch.Tensor) -> torch.Tensor:
        half_in_x = self.box_ox * 0.5 - self.box_wall_t - 0.020
        half_in_y = self.box_oy * 0.5 - self.box_wall_t - 0.020
        in_x = (cube_pos[:, 0] - self.box_cx).abs() <= half_in_x
        in_y = (cube_pos[:, 1] - self.box_cy).abs() <= half_in_y
        bottom_z = cube_pos[:, 2] - self.cube_size * 0.5
        return in_x & in_y & (bottom_z >= self.rim_z_nominal - 0.010)

    def _sample_reset_state(self, envs_idx: torch.Tensor) -> None:
        n = int(envs_idx.numel())
        if n == 0:
            return
        dev, dt = self.device, self.dtype

        u_xy = torch.rand(n, 2, device=dev, dtype=dt)
        cx = self.spawn_x[0] + u_xy[:, 0] * (self.spawn_x[1] - self.spawn_x[0])
        cy = self.spawn_y[0] + u_xy[:, 1] * (self.spawn_y[1] - self.spawn_y[0])
        yaw_deg = self.spawn_yaw[0] + torch.rand(n, device=dev, dtype=dt) * (self.spawn_yaw[1] - self.spawn_yaw[0])

        if self.dr_enabled:
            z_err = float(self.dr_cfg.get("z_desk_err_m", 0.002))
            xy_noise = float(self.dr_cfg.get("cube_xy_noise_m", 0.0025))
            z_noise = float(self.dr_cfg.get("cube_z_noise_m", 0.0015))
            yaw_err = float(self.dr_cfg.get("cube_yaw_err_deg", 8.0))
            m_lo, m_hi = [float(v) for v in self.dr_cfg.get("cube_mass_range_kg", [0.012, 0.030])]
            f_lo, f_hi = [float(v) for v in self.dr_cfg.get("cube_friction_range", [0.7, 1.3])]
            d_lo, d_hi = [int(v) for v in self.dr_cfg.get("g2_delay_steps_range", [2, 3])]
            p_lo, p_hi = [float(v) for v in self.dr_cfg.get("g2_pad_comp_range_m", [0.0, 0.0025])]
            box_err = float(self.dr_cfg.get("box_xy_err_m", 0.010))

            # Keep physical cube resting flush on the fixed collision desk; randomize perceived desk height.
            z_desk_obs = self.z_desk_nominal + (torch.rand(n, device=dev, dtype=dt) * 2.0 - 1.0) * z_err
            cx_obs = cx + (torch.rand(n, device=dev, dtype=dt) * 2.0 - 1.0) * xy_noise
            cy_obs = cy + (torch.rand(n, device=dev, dtype=dt) * 2.0 - 1.0) * xy_noise
            z_top_obs = z_desk_obs + self.cube_size + (torch.rand(n, device=dev, dtype=dt) * 2.0 - 1.0) * z_noise
            yaw_obs = yaw_deg + (torch.rand(n, device=dev, dtype=dt) * 2.0 - 1.0) * yaw_err
            mass = m_lo + torch.rand(n, device=dev, dtype=dt) * (m_hi - m_lo)
            fric = f_lo + torch.rand(n, device=dev, dtype=dt) * (f_hi - f_lo)
            delay = torch.randint(d_lo, d_hi + 1, (n,), device=dev, dtype=torch.long)
            pad_comp = p_lo + torch.rand(n, device=dev, dtype=dt) * (p_hi - p_lo)
            b_err = (torch.rand(n, 2, device=dev, dtype=dt) * 2.0 - 1.0) * box_err
        else:
            cx_obs = cx
            cy_obs = cy
            z_top_obs = torch.full((n,), self.z_desk_nominal + self.cube_size, device=dev, dtype=dt)
            yaw_obs = yaw_deg
            mass = torch.full((n,), self.cube_mass_nominal, device=dev, dtype=dt)
            fric = torch.full((n,), 1.0, device=dev, dtype=dt)
            delay = torch.zeros(n, device=dev, dtype=torch.long)
            pad_comp = torch.zeros(n, device=dev, dtype=dt)
            b_err = torch.zeros(n, 2, device=dev, dtype=dt)

        self.cube_xy_obs[envs_idx] = torch.stack([cx_obs, cy_obs], dim=-1)
        self.cube_top_z_obs[envs_idx] = z_top_obs
        self.dr_cube_mass_kg[envs_idx] = mass
        self.dr_cube_friction[envs_idx] = fric
        self.g2_delay_steps[envs_idx] = delay
        self.dr_g2_pad_comp_m[envs_idx] = pad_comp
        self.box_xy_obs[envs_idx] = torch.tensor([self.box_cx, self.box_cy], device=dev, dtype=dt) + b_err
        self.z_desk_true[envs_idx] = self.z_desk_nominal

        aligned_list = [
            choose_symmetric_yaw_deg(float(y), (float(x), float(yv)))
            for x, yv, y in zip(cx_obs.cpu().tolist(), cy_obs.cpu().tolist(), yaw_obs.cpu().tolist(), strict=True)
        ]
        aligned_t = torch.tensor(aligned_list, device=dev, dtype=dt)
        self.aligned_yaw_deg[envs_idx] = aligned_t
        j1_cube = torch.rad2deg(torch.atan2(cy_obs, cx_obs))
        j6_pick = (j1_cube - aligned_t).clamp(-self.carry_j6_clamp_deg, self.carry_j6_clamp_deg)
        box_j1_deg = math.degrees(math.atan2(self.box_cy, self.box_cx))
        self.box_yaw_deg[envs_idx] = box_j1_deg - j6_pick

        # Solve deployable starting pose (SCAN XYZ with cable-safe clamped aligned_yaw_deg).
        q_arm_init = self.scan_q_seed.unsqueeze(0).repeat(n, 1)
        j6_init_delta = torch.deg2rad(_wrap180_torch(0.0 - aligned_t).clamp(-45.0, 45.0))
        q_arm_init[:, 5] = (q_arm_init[:, 5] + j6_init_delta).clamp(self.joint_lower[5], self.joint_upper[5])

        open_drive = self.gripper_spec.gap_m_to_sim_drive(self.pre_grasp_gap_m)
        q_grip_init = (
            torch.tensor([open_drive * m for m in self.grip_mults], device=dev, dtype=dt).unsqueeze(0).repeat(n, 1)
        )
        self.robot.set_dofs_position(q_arm_init, self.arm_dof_idx, envs_idx=envs_idx, zero_velocity=True)
        self.robot.set_dofs_position(q_grip_init, self.grip_dof_idx, envs_idx=envs_idx, zero_velocity=True)
        self.arm_servo.reset(envs_idx=envs_idx, initial_q=q_arm_init)
        self.gripper_controller.reset(envs_idx=envs_idx, position_mm=self.pre_grasp_gap_m * 1000.0)

        # Apply per-env cube mass and friction ratio.
        self.obj.set_links_mass(mass.unsqueeze(-1), links_idx_local=[0], envs_idx=envs_idx)
        self.obj.set_friction_ratio(fric.unsqueeze(-1), links_idx_local=[0], envs_idx=envs_idx)

        cube_pos = torch.stack([cx, cy, torch.full_like(cx, self.z_desk_nominal + self.cube_size * 0.5)], dim=-1)
        half_yaw = 0.5 * torch.deg2rad(yaw_deg)
        cube_quat = torch.stack(
            [torch.cos(half_yaw), torch.zeros_like(half_yaw), torch.zeros_like(half_yaw), torch.sin(half_yaw)], dim=-1
        )
        self.obj.set_pos(cube_pos, envs_idx=envs_idx, zero_velocity=True)
        self.obj.set_quat(cube_quat, envs_idx=envs_idx, zero_velocity=True)

        self.q_target[envs_idx] = q_arm_init
        self.ee_setpoint[envs_idx] = self.ee_link.get_pos()[envs_idx]
        self.gap_cmd[envs_idx] = self.pre_grasp_gap_m
        self._g2_cmd_fifo[envs_idx] = self.pre_grasp_gap_m
        self.prev_actions[envs_idx] = 0.0
        self.episode_length_buf[envs_idx] = 0
        self.ep_return[envs_idx] = 0.0
        self.left_contact_force[envs_idx] = 0.0
        self.right_contact_force[envs_idx] = 0.0
        self.robot_box_contact[envs_idx] = False
        self.robot_table_contact[envs_idx] = False
        self.g2_caught_bit[envs_idx] = 0.0
        self.ever_grasped[envs_idx] = False
        self.ever_lifted_rim[envs_idx] = False
        self.ever_over_box[envs_idx] = False
        self.hold_steps[envs_idx] = 0
        self.ik_rejects[envs_idx] = 0.0
        self.box_contact_steps[envs_idx] = 0.0
        self.table_contact_steps[envs_idx] = 0.0
        reset_scene_sensors(self.scene, envs_idx)

    def _compute_obs(self) -> dict[str, torch.Tensor]:
        q_arm = self.robot.get_dofs_position(self.arm_dof_idx)
        qd_arm = self.robot.get_dofs_velocity(self.arm_dof_idx)
        ee_pos = self.ee_link.get_pos()
        ee_vel = self.ee_link.get_vel()
        meas_gap = self.measured_gap_m()

        if self.dr_enabled:
            q_n = float(self.dr_cfg.get("joint_pos_noise_rad", 0.002))
            qd_n = float(self.dr_cfg.get("joint_vel_noise_rad_s", 0.02))
            ep_n = float(self.dr_cfg.get("ee_pos_noise_m", 0.0015))
            ev_n = float(self.dr_cfg.get("ee_vel_noise_m_s", 0.01))
            q_obs = q_arm + torch.randn_like(q_arm) * q_n
            qd_obs = qd_arm + torch.randn_like(qd_arm) * qd_n
            ee_pos_obs = ee_pos + torch.randn_like(ee_pos) * ep_n
            ee_vel_obs = ee_vel + torch.randn_like(ee_vel) * ev_n
        else:
            q_obs, qd_obs, ee_pos_obs, ee_vel_obs = q_arm, qd_arm, ee_pos, ee_vel

        # Quantize gap at hardware resolution and clamp to policy input ceiling (84 mm).
        raw_gap_comp = (meas_gap - self.dr_g2_pad_comp_m * self.g2_caught_bit).clamp(
            0.0, self.gripper_spec.policy_open_gap_m
        )
        q_step = self.gripper_spec.gap_quantization_mm
        g2_gap_1mm = torch.round((raw_gap_comp * 1000.0) / q_step) * q_step / 1000.0

        tip_pos_obs = ee_pos_obs.clone()
        tip_pos_obs[:, 2] = ee_pos_obs[:, 2] - self.pad_center_below_link6_m
        cube_obs_center = torch.cat(
            [self.cube_xy_obs, (self.cube_top_z_obs - self.cube_size * 0.5).unsqueeze(-1)], dim=-1
        )
        rel_tip_to_cube_obs = cube_obs_center - tip_pos_obs
        box_rel_obs = torch.cat(
            [
                self.box_xy_obs,
                torch.full((self.num_envs, 1), self.z_release_tip_m, device=self.device, dtype=self.dtype),
            ],
            dim=-1,
        )
        rel_tip_to_box_release = box_rel_obs - tip_pos_obs

        # Strictly force-free deployable Actor observation (33 dims).
        policy_obs = torch.cat(
            [
                q_obs,  # 6
                qd_obs,  # 6
                ee_pos_obs,  # 3
                ee_vel_obs,  # 3
                g2_gap_1mm.unsqueeze(-1),  # 1
                self.g2_caught_bit.unsqueeze(-1),  # 1 (latched HW-style bit, never reads live force tensor)
                self.cube_xy_obs,  # 2 (frozen noisy initial scan)
                self.cube_top_z_obs.unsqueeze(-1),  # 1 (frozen noisy initial scan)
                rel_tip_to_cube_obs,  # 3
                rel_tip_to_box_release,  # 3
                self.prev_actions,  # 4
            ],
            dim=-1,
        )

        # Privileged Critic observation (52 dims).
        true_cube_pos = self.obj.get_pos()
        true_cube_vel = self.obj.get_vel()
        left_p, right_p = self._pad_centers()
        true_tip_pos = 0.5 * (left_p + right_p)
        true_rel_tip_to_cube = true_cube_pos - true_tip_pos
        true_cube_height = (true_cube_pos[:, 2] - self.z_desk_true - self.cube_size * 0.5).clamp(min=0.0)
        true_finger_forces = torch.stack([self.left_contact_force, self.right_contact_force], dim=-1)
        true_in_box = self._cube_in_box_mask(true_cube_pos).float().unsqueeze(-1)
        true_dr_params = torch.stack(
            [
                self.dr_cube_mass_kg,
                self.dr_cube_friction,
                self.dr_g2_pad_comp_m,
                self.g2_delay_steps.to(dtype=self.dtype) / float(self._max_g2_delay),
            ],
            dim=-1,
        )
        critic_obs = torch.cat(
            [
                policy_obs,  # 33
                true_cube_pos,  # 3
                true_cube_vel,  # 3
                true_rel_tip_to_cube,  # 3
                true_cube_height.unsqueeze(-1),  # 1
                true_finger_forces,  # 2
                self.robot_box_contact.float().unsqueeze(-1),  # 1
                self.robot_table_contact.float().unsqueeze(-1),  # 1
                true_in_box,  # 1
                true_dr_params,  # 4
            ],
            dim=-1,
        )
        return {"policy": policy_obs, "critic": critic_obs}

    def get_observations(self) -> dict[str, torch.Tensor]:
        return self._compute_obs()

    def get_privileged_observations(self) -> torch.Tensor:
        return self._compute_obs()["critic"]

    def reset(self) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        all_idx = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        self._sample_reset_state(all_idx)
        return self._compute_obs(), {}

    def _potential(self) -> torch.Tensor:
        cube_pos = self.obj.get_pos()
        left_p, right_p = self._pad_centers()
        pad_mid = 0.5 * (left_p + right_p)
        dist = torch.linalg.vector_norm(pad_mid - cube_pos, dim=-1)
        xy_err = torch.linalg.vector_norm((pad_mid - cube_pos)[:, :2], dim=-1)
        z_err = (pad_mid[:, 2] - cube_pos[:, 2]).abs()
        cube_bottom = (cube_pos[:, 2] - self.z_desk_true - self.cube_size * 0.5).clamp(min=0.0)
        meas_gap = self.measured_gap_m()

        caught = self.g2_caught_bit > 0.5
        rim_h = self.box_floor_h + self.box_oz + self.rim_clearance_m
        lift_frac = (cube_bottom / max(0.05, rim_h)).clamp(0.0, 1.0)

        in_box = self._cube_in_box_mask(cube_pos)
        over_box = self._cube_over_box_xy_mask(cube_pos)
        releasing_or_placed = self.ever_over_box & (over_box | in_box)

        # Lock pre-release potentials only once over/in box (never on ever_lifted_rim alone)
        # so diving back down before transit incurs a potential drop and opening over box is free.
        reach_term = torch.where(releasing_or_placed, torch.ones_like(dist), torch.exp(-dist / 0.08))
        align_term = torch.where(
            releasing_or_placed,
            torch.ones_like(dist),
            torch.exp(-xy_err / 0.03) * torch.exp(-z_err / 0.04),
        )
        grasp_term = torch.where(
            releasing_or_placed,
            torch.ones_like(dist),
            caught.float() * torch.exp(-dist / 0.03),
        )
        lift_term = torch.where(releasing_or_placed, torch.ones_like(lift_frac), caught.float() * lift_frac)
        transit_gate = torch.where(
            releasing_or_placed,
            torch.ones_like(lift_frac),
            caught.float() * ((lift_frac - 0.65) / 0.35).clamp(0.0, 1.0),
        )
        rel_target = torch.tensor(
            [self.box_cx, self.box_cy, self.rim_z_nominal + 0.050 + self.cube_size * 0.5],
            device=self.device,
            dtype=self.dtype,
        )
        d_rel_3d = torch.linalg.vector_norm(cube_pos - rel_target, dim=-1)
        transit_val = torch.where(
            releasing_or_placed,
            torch.full_like(d_rel_3d, 1.5),
            (1.0 - (d_rel_3d / 0.65).clamp(0.0, 1.0)) + 0.5 * torch.exp(-d_rel_3d / 0.12),
        )

        release_open = ((meas_gap - 0.030) / max(1e-4, self.release_gap_m - 0.030)).clamp(0.0, 1.0)
        release_term = releasing_or_placed.float() * release_open
        in_box_settle = in_box.float() * (~caught).float()

        r = self.reward_cfg
        return (
            float(r.get("reach_potential", 10.0)) * reach_term
            + float(r.get("descend_align_potential", 6.0)) * align_term
            + float(r.get("grasp_potential", 6.0)) * grasp_term
            + float(r.get("lift_potential", 35.0)) * lift_term
            + float(r.get("transit_potential", 35.0)) * transit_gate * transit_val
            + float(r.get("release_potential", 12.0)) * release_term
            + float(r.get("in_box_settle_potential", 10.0)) * in_box_settle
        )

    def _solve_batched_ik(
        self, target_pos: torch.Tensor, target_quat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        full_q = self.robot.get_qpos().detach().clone()
        full_q[:, self.arm_dof_idx] = self.q_target
        sol, error = self.robot.inverse_kinematics(
            link=self.ee_link,
            pos=target_pos,
            quat=target_quat,
            dofs_idx_local=self.arm_dof_idx,
            init_qpos=full_q,
            damping=0.01,
            respect_joint_limit=True,
            return_error=True,
            max_samples=1,
        )
        q = sol[:, self.arm_dof_idx]
        err = error.reshape(self.num_envs, -1)
        reject = (
            (~torch.isfinite(q).all(-1))
            | (~torch.isfinite(err).all(-1))
            | ((q - self.q_target).abs().amax(-1) > 0.5)
            | (q < self.joint_lower - 1e-4).any(-1)
            | (q > self.joint_upper + 1e-4).any(-1)
            | (torch.linalg.vector_norm(err[:, :3], dim=-1) > 0.002)
            | (torch.linalg.vector_norm(err[:, 3:], dim=-1) > 0.020)
        )
        return torch.where(reject[:, None], self.q_target, q), reject

    @torch.inference_mode(False)
    @torch.no_grad()
    def step(
        self, actions: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        if actions.shape != (self.num_envs, NUM_ACTIONS) or not torch.isfinite(actions).all():
            raise ValueError(f"actions must be finite with shape ({self.num_envs}, {NUM_ACTIONS})")
        raw_actions = actions.to(device=self.device, dtype=self.dtype)
        actions = raw_actions.clamp(-self.action_clip, self.action_clip)
        action_excess = (raw_actions - actions).clamp(-5.0, 5.0)
        old_pot = self._potential()

        ee_pos = self.ee_link.get_pos()
        target = self.ee_setpoint + actions[:, :3] * self.action_scale_xyz
        target[:, 0] = target[:, 0].clamp(self.ws_x[0], self.ws_x[1])
        target[:, 1] = target[:, 1].clamp(self.ws_y[0], self.ws_y[1])
        target[:, 2] = target[:, 2].clamp(self.z_flange_floor_m, self.ws_z_max)

        # Leash setpoint to avoid windup against obstacles or limits.
        delta = target - ee_pos
        d_norm = torch.linalg.vector_norm(delta, dim=-1, keepdim=True).clamp(min=1e-6)
        target = torch.where(d_norm > self.setpoint_leash_m, ee_pos + delta * (self.setpoint_leash_m / d_norm), target)

        yaw_cmd_deg = self._scheduled_yaw_deg(target[:, :2])
        quat_cmd = _yaw_deg_to_down_quat_wxyz(yaw_cmd_deg)
        q_next, ik_reject = self._solve_batched_ik(target, quat_cmd)
        self.ik_rejects += ik_reject.float()
        accepted = ~ik_reject
        self.ee_setpoint = torch.where(accepted[:, None], target, self.ee_setpoint)
        q_prev = self.q_target.clone()
        self.q_target = torch.where(accepted[:, None], q_next, self.q_target)

        # Update gripper command & FIFO delay buffer.
        self.gap_cmd = (self.gap_cmd + actions[:, 3] * self.action_scale_gap).clamp(
            self.close_floor_gap_m, self.gripper_spec.policy_open_gap_m
        )
        self._g2_cmd_fifo = torch.roll(self._g2_cmd_fifo, shifts=1, dims=1)
        self._g2_cmd_fifo[:, 0] = self.gap_cmd
        env_rows = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        delayed_gap_m = self._g2_cmd_fifo[env_rows, self.g2_delay_steps]
        self.gripper_controller.command(delayed_gap_m * 1000.0, self.gripper_speed_percent, self.gripper_force_percent)

        target_qd = (self.q_target - q_prev) / self.ctrl_dt
        apply_fn = apply_batch_control if self.gripper_name == "gripper_g2" else apply_robotiq_batch_control
        step_batched_arm_firmware_subticks(
            self.scene,
            self.robot,
            self.arm_dof_idx,
            q_prev=q_prev,
            q_target=self.q_target,
            target_qd=target_qd,
            n_phys=self.n_phys_steps,
            sim_dt=self.sim_dt,
            arm_servo=self.arm_servo,
            actuator_step=lambda dt_s: apply_fn(
                self.robot,
                self.gripper_controller,
                self.gripper_dof_idx,
                self.measured_gap_m() * 1000.0,
                dt_s,
            ),
            update_visualizer=self.show_viewer,
        )

        # Update privileged contact states and latched hardware-like caught bit.
        fl = torch.linalg.vector_norm(self.left_contact_sensor.read(), dim=-1).to(device=self.device, dtype=self.dtype)
        fr = torch.linalg.vector_norm(self.right_contact_sensor.read(), dim=-1).to(device=self.device, dtype=self.dtype)
        self.left_contact_force = fl
        self.right_contact_force = fr
        self.robot_table_contact = (
            self.table_robot_contact_sensor.read().reshape(self.num_envs).to(device=self.device, dtype=torch.bool)
        )
        box_hit = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        for sensor in self.box_robot_contact_sensors:
            box_hit |= sensor.read().reshape(self.num_envs).to(device=self.device, dtype=torch.bool)
        self.robot_box_contact = box_hit

        meas_gap = self.measured_gap_m()
        caught_now = (
            (fl >= self.g2_caught_force_thr_n)
            & (fr >= self.g2_caught_force_thr_n)
            & (meas_gap >= self.g2_caught_gap_min_m)
            & (meas_gap <= self.g2_caught_gap_max_m)
        )
        self.g2_caught_bit = caught_now.to(dtype=self.dtype)

        cube_pos = self.obj.get_pos()
        cube_vel = self.obj.get_vel()
        cube_bottom = cube_pos[:, 2] - self.cube_size * 0.5
        cube_speed = torch.linalg.vector_norm(cube_vel, dim=-1)
        in_box = self._cube_in_box_mask(cube_pos)
        over_box = self._cube_over_box_xy_mask(cube_pos)
        lifted_rim_now = caught_now & (cube_bottom >= self.rim_z_nominal + 0.020)
        resting_in_box = in_box & (cube_speed < 0.10) & (meas_gap >= self.release_gap_m) & (~caught_now)
        self.hold_steps = torch.where(resting_in_box, self.hold_steps + 1, torch.zeros_like(self.hold_steps))

        first_grasp = caught_now & (~self.ever_grasped)
        first_lift_rim = lifted_rim_now & (~self.ever_lifted_rim)
        first_over_box = (over_box & caught_now) & (~self.ever_over_box)
        self.ever_grasped |= caught_now
        self.ever_lifted_rim |= lifted_rim_now
        self.ever_over_box |= over_box & caught_now

        self.box_contact_steps += self.robot_box_contact.float()
        self.table_contact_steps += self.robot_table_contact.float()

        self.episode_length_buf += 1
        self.total_env_steps += self.num_envs

        success = self.hold_steps >= self.success_hold_steps
        out_of_ws = (
            (cube_pos[:, 2] < self.z_desk_nominal - 0.05)
            | ((cube_pos[:, 0] - 0.38).abs() > 0.45)
            | ((cube_pos[:, 1] - 0.05).abs() > 0.55)
        )
        dropped = (
            self.ever_lifted_rim
            & (cube_pos[:, 2] < self.z_desk_nominal + self.cube_size * 0.5 + 0.020)
            & (~in_box)
            & (~caught_now)
        ) | out_of_ws
        high_release = (
            self.ever_over_box
            & (meas_gap >= self.release_gap_m)
            & (cube_bottom > self.rim_z_nominal + 0.18)
            & (~caught_now)
        )

        new_pot = self._potential()
        r = self.reward_cfg
        action_diff = actions - self.prev_actions
        reward = (
            (new_pot - old_pot)
            + float(r.get("first_grasp", 3.0)) * first_grasp.float()
            + float(r.get("first_lift_rim", 6.0)) * first_lift_rim.float()
            + float(r.get("first_over_box", 8.0)) * first_over_box.float()
            + float(r.get("success", 40.0)) * success.float()
            - float(r.get("box_contact_penalty", 1.5)) * self.robot_box_contact.float()
            - float(r.get("table_contact_penalty", 1.0)) * self.robot_table_contact.float()
            - float(r.get("drop_penalty", 10.0)) * dropped.float()
            - float(r.get("high_release_penalty", 6.0)) * high_release.float()
            - float(r.get("action_rate_penalty", 0.02)) * action_diff.square().sum(dim=-1)
            - float(r.get("action_penalty", 0.002)) * actions.square().sum(dim=-1)
            - float(r.get("action_saturation_penalty", 0.05)) * action_excess.square().sum(dim=-1)
            - float(r.get("ik_reject_penalty", 0.5)) * ik_reject.float()
            - float(r.get("step_penalty", 0.01))
        )
        self.ep_return += reward
        self.prev_actions = actions.clone()

        terminated = success | dropped
        truncated = (self.episode_length_buf >= self.max_episode_length) & (~terminated)
        done = terminated | truncated
        done_idx = done.nonzero(as_tuple=False).squeeze(-1)

        # Capture post-step, pre-reset state so offline audits never mix pre-step poses with reset gap_cmd.
        step_state = {
            "q_arm": self.robot.get_dofs_position(self.arm_dof_idx).detach().clone(),
            "qd_arm": self.robot.get_dofs_velocity(self.arm_dof_idx).detach().clone(),
            "ee_pos": self.ee_link.get_pos().detach().clone(),
            "g2_gap_m": meas_gap.detach().clone(),
            "g2_cmd_m": self.gap_cmd.detach().clone(),
            "caught": self.g2_caught_bit.detach().clone(),
        }

        extras: dict[str, Any] = {
            "step_state": step_state,
            "log": {
                "success_rate": float(success.float().mean().item()),
                "grasp_rate": float(self.ever_grasped.float().mean().item()),
                "lift_rim_rate": float(self.ever_lifted_rim.float().mean().item()),
                "over_box_rate": float(self.ever_over_box.float().mean().item()),
                "drop_rate": float(dropped.float().mean().item()),
                "box_contact_rate": float(self.robot_box_contact.float().mean().item()),
                "table_contact_rate": float(self.robot_table_contact.float().mean().item()),
                "ik_reject_rate": float(ik_reject.float().mean().item()),
            },
        }
        if done_idx.numel() > 0:
            extras["terminal"] = {
                "env_ids": done_idx.detach().clone(),
                "success": success[done_idx].detach().clone(),
                "dropped": dropped[done_idx].detach().clone(),
                "timeout": truncated[done_idx].detach().clone(),
                "ever_grasped": self.ever_grasped[done_idx].detach().clone(),
                "ever_lifted_rim": self.ever_lifted_rim[done_idx].detach().clone(),
                "ever_over_box": self.ever_over_box[done_idx].detach().clone(),
                "box_contact_steps": self.box_contact_steps[done_idx].detach().clone(),
                "table_contact_steps": self.table_contact_steps[done_idx].detach().clone(),
                "ik_rejects": self.ik_rejects[done_idx].detach().clone(),
                "ep_return": self.ep_return[done_idx].detach().clone(),
                "ep_len": self.episode_length_buf[done_idx].detach().clone(),
            }
            extras["log"]["done_success_rate"] = float(success[done_idx].float().mean().item())
            extras["log"]["done_grasp_rate"] = float(self.ever_grasped[done_idx].float().mean().item())
            extras["log"]["done_lift_rim_rate"] = float(self.ever_lifted_rim[done_idx].float().mean().item())
            extras["log"]["done_over_box_rate"] = float(self.ever_over_box[done_idx].float().mean().item())
            extras["log"]["done_drop_rate"] = float(dropped[done_idx].float().mean().item())
            extras["log"]["done_box_contact_rate"] = float((self.box_contact_steps[done_idx] > 0).float().mean().item())
            extras["log"]["done_return"] = float(self.ep_return[done_idx].mean().item())
            extras["log"]["done_ep_len"] = float(self.episode_length_buf[done_idx].float().mean().item())
            self._sample_reset_state(done_idx)

        self.extras = extras
        return self._compute_obs(), reward, terminated, truncated, extras

    def close(self) -> None:
        pass
