"""Full flange/TCP transforms, gripping-plane geometry, and workstation constants for the Bio G2 simulation."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt
from ufactory.kinematics.orientation import (
    matrix_to_rpy,
    quat_angle_rad,
    quat_slerp,
    quat_wxyz_to_rotation,
    rotation_to_quat_wxyz,
    rpy_matrix,
)
from ufactory.robots.assembly import compose_robot_urdf
from ufactory.robots.params import RobotParams, get_robot_params
from ufactory.simulation.bio_g2_model import GRASP_OFFSET_IN_BASE_LINK
from ufactory.types import FloatArray

rotation_error_rad = quat_angle_rad
quaternion_slerp = quat_slerp
rotation_quaternion = rotation_to_quat_wxyz
quaternion_rotation = quat_wxyz_to_rotation

DOWN_QUAT_WXYZ: Final[FloatArray] = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)

SUPPORTED_ROBOTS: Final[tuple[str, ...]] = ("xarm5", "xarm6", "xarm7", "uf850")
# Home grasp-point pose in the robot base frame (the scene translates the base by +400 mm Z). The flange home
# follows from the Bio G2 mount, which is the same on every supported robot.
HOME_GRASP_XYZ_M: Final[tuple[float, float, float]] = (0.36, 0.0, 0.148)
HOME_GRASP_RPY_DEG: Final[tuple[float, float, float]] = (180.0, 0.0, 0.0)
TRANSITION_DURATION_S: Final[float] = 0.4
HOME_POSITION_TOL_MM: Final[float] = 0.5
HOME_ROTATION_TOL_RAD: Final[float] = 1e-3

# Workstation layout & physical geometry (world metres).
TABLE_TOP_Z: Final[float] = 0.40
ROBOT_BASE_POS: Final[tuple[float, float, float]] = (0.0, 0.0, TABLE_TOP_Z)
NEST_SIZE_M: Final[tuple[float, float, float]] = (0.070, 0.070, 0.030)
NEST_TOP_Z: Final[float] = TABLE_TOP_Z + NEST_SIZE_M[2]
REAGENT_KIT_MASS_KG: Final[float] = 0.10
PICK_XY: Final[tuple[float, float]] = (0.38, -0.12)
PLACE_XY: Final[tuple[float, float]] = (0.38, 0.12)
TASK_START_TCP_WORLD_M: Final[tuple[float, float, float]] = (0.36, 0.0, 0.548)
TRANSPORT_Z: Final[float] = 0.523


def origin_transform(node: ET.Element | None) -> FloatArray:
    """Convert a URDF ``<origin xyz="..." rpy="..."/>`` element to a 4x4 homogeneous transform."""
    result: FloatArray = np.eye(4, dtype=np.float64)
    if node is not None:
        result[:3, 3] = np.fromstring(node.get("xyz", "0 0 0"), sep=" ")
        roll, pitch, yaw = np.fromstring(node.get("rpy", "0 0 0"), sep=" ")
        result[:3, :3] = rpy_matrix(float(roll), float(pitch), float(yaw))
    return result


def collision_gripping_planes(path: str | Path) -> tuple[tuple[FloatArray, FloatArray], ...]:
    """Read the retained planar rod faces from the first ``<collision>`` of each Bio G2 finger link."""
    import trimesh

    urdf_path = Path(path)
    root = ET.parse(urdf_path).getroot()
    planes: list[tuple[FloatArray, FloatArray]] = []
    for side, direction in (("left", 1.0), ("right", -1.0)):
        collision = root.find(f"link[@name='bio_gripper_g2_{side}_finger']/collision")
        if collision is None:
            raise ValueError(f"Missing collision node for bio_gripper_g2_{side}_finger")
        mesh = collision.find("geometry/mesh")
        if mesh is None or mesh.get("filename") is None:
            raise ValueError(f"Missing collision mesh filename for bio_gripper_g2_{side}_finger")
        loaded: Any = trimesh.load((urdf_path.parent / str(mesh.get("filename"))).resolve(), force="mesh")
        vertices = np.asarray(loaded.vertices, dtype=np.float64).copy()
        vertices *= np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
        transform = origin_transform(collision.find("origin"))
        vertices = vertices @ transform[:3, :3].T + transform[:3, 3]
        extreme = vertices[:, 1].max() if direction > 0 else vertices[:, 1].min()
        face = vertices[np.abs(vertices[:, 1] - extreme) < 1e-8]
        if len(face) < 3:
            raise ValueError(f"Missing planar collision gripping face: {side}")
        planes.append((face.mean(axis=0), np.array([0.0, direction, 0.0], dtype=np.float64)))
    return tuple(planes)


def signed_plate_gaps_mm(
    planes: Sequence[tuple[npt.NDArray[Any], npt.NDArray[Any]]],
    finger_poses: Sequence[tuple[npt.NDArray[Any], npt.NDArray[Any]]],
    plate_pos: npt.NDArray[Any],
    plate_quat: npt.NDArray[Any],
    size: npt.NDArray[Any],
) -> FloatArray:
    """Minimum signed distances from oriented microplate box corners to inward finger planes (mm)."""
    corners = np.array([(x, y, z) for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)]) * np.asarray(
        size, dtype=np.float64
    )
    corners = corners @ quaternion_rotation(plate_quat).T + np.asarray(plate_pos, dtype=np.float64)
    gaps: list[float] = []
    for (point, normal), (position, quat) in zip(planes, finger_poses, strict=True):
        rotation = quaternion_rotation(quat)
        world_point = rotation @ point + position
        gaps.append(float(np.min((corners - world_point) @ (rotation @ normal))) * 1000.0)
    return np.asarray(gaps, dtype=np.float64)


def base_link_xyz_to_grasp_xyz(base_xyz: npt.NDArray[Any], base_quat_wxyz: npt.NDArray[Any]) -> FloatArray:
    """Compute actual world grasp-center XYZ from ``bio_gripper_g2_base_link`` pose."""
    rot = quaternion_rotation(base_quat_wxyz)
    return np.asarray(
        np.asarray(base_xyz, dtype=np.float64).reshape(3)
        + rot @ np.asarray(GRASP_OFFSET_IN_BASE_LINK, dtype=np.float64),
        dtype=np.float64,
    )


def pose_matrix(xyz: Sequence[float] | npt.NDArray[Any], quat: Sequence[float] | npt.NDArray[Any]) -> FloatArray:
    """Build a 4x4 homogeneous transform from finite XYZ and WXYZ quaternion."""
    xyz_arr, quat_arr = np.asarray(xyz, dtype=np.float64), np.asarray(quat, dtype=np.float64)
    if xyz_arr.shape != (3,) or quat_arr.shape != (4,) or not np.all(np.isfinite(np.r_[xyz_arr, quat_arr])):
        raise ValueError("pose must contain finite XYZ and WXYZ quaternion")
    if np.linalg.norm(quat_arr) < 1e-12:
        raise ValueError("pose quaternion must have nonzero norm")
    result: FloatArray = np.eye(4, dtype=np.float64)
    result[:3, :3], result[:3, 3] = quaternion_rotation(quat_arr), xyz_arr
    return result


def pose_components(matrix: npt.NDArray[Any]) -> tuple[FloatArray, FloatArray]:
    """Extract ``(xyz_m, quat_wxyz)`` from a 4x4 homogeneous transform."""
    return np.asarray(matrix[:3, 3], dtype=np.float64).copy(), rotation_quaternion(matrix[:3, :3])


def pose_report(matrix: npt.NDArray[Any], frame: str) -> dict[str, Any]:
    """Format a 4x4 homogeneous transform into report metadata."""
    xyz, quat = pose_components(matrix)
    return {
        "frame": frame,
        "xyz_mm": (xyz * 1000).tolist(),
        "quaternion_wxyz": quat.tolist(),
        "rpy_deg": np.degrees(matrix_to_rpy(matrix[:3, :3])).tolist(),
    }


@dataclass(frozen=True)
class BioG2TaskFrames:
    """Flange/gripper/TCP transforms and runtime metadata for Bio G2 simulation."""

    robot_params: RobotParams
    urdf_path: Path
    flange_to_gripper: FloatArray
    flange_to_tcp: FloatArray
    ft_sensor: str | None = None

    @classmethod
    def load(cls, robot: str = "xarm6", *, ft_sensor: str | None = None) -> BioG2TaskFrames:
        resolved_ft_sensor: str | None = None
        if ft_sensor is not None:
            if not isinstance(ft_sensor, str) or not ft_sensor.strip():
                raise ValueError("ft_sensor must be a non-empty string or None")
            resolved_ft_sensor = ft_sensor.strip()
        runtime = get_robot_params(robot)
        if runtime.model.robot_name not in SUPPORTED_ROBOTS:
            raise ValueError(f"Bio G2 simulation robot must be one of {SUPPORTED_ROBOTS}")
        path = Path(compose_robot_urdf(runtime.model.key, "bio_gripper_g2", ft_sensor=resolved_ft_sensor))
        root = ET.parse(path).getroot()
        attach = root.find("joint[@name='bio_gripper_g2_attach']")
        parent_elem = attach.find("parent") if attach is not None else None
        child_elem = attach.find("child") if attach is not None else None
        if (
            attach is None
            or attach.get("type") != "fixed"
            or parent_elem is None
            or child_elem is None
            or child_elem.get("link") != "bio_gripper_g2_base_link"
        ):
            raise ValueError("Bio G2 URDF must attach bio_gripper_g2_base_link via a fixed joint")
        if resolved_ft_sensor is None and parent_elem.get("link") != runtime.arm.ee_link:
            raise ValueError("Bio G2 URDF must attach the gripper directly to the configured flange")

        by_child: dict[str, tuple[str, ET.Element]] = {}
        for joint in root.findall("joint"):
            j_parent = joint.find("parent")
            j_child = joint.find("child")
            if j_parent is not None and j_child is not None:
                p_name = j_parent.get("link") or ""
                c_name = j_child.get("link") or ""
                if p_name and c_name:
                    by_child[c_name] = (p_name, joint)

        chain_joints: list[ET.Element] = []
        visited: set[str] = set()
        cur_link = "bio_gripper_g2_base_link"
        saw_ft_link = False
        while cur_link != runtime.arm.ee_link:
            if cur_link in visited or cur_link not in by_child:
                raise ValueError(
                    f"Bio G2 URDF must attach {cur_link!r} to flange {runtime.arm.ee_link!r} through fixed joints"
                )
            visited.add(cur_link)
            parent_link, joint = by_child[cur_link]
            if joint.get("type") != "fixed":
                raise ValueError(
                    f"Bio G2 URDF mounting joint {joint.get('name')!r} must be fixed, got {joint.get('type')!r}"
                )
            chain_joints.append(joint)
            if resolved_ft_sensor is not None and (
                parent_link == resolved_ft_sensor or parent_link.startswith(f"{resolved_ft_sensor}_")
            ):
                saw_ft_link = True
            cur_link = parent_link
        if resolved_ft_sensor is not None and not saw_ft_link:
            raise ValueError(f"Bio G2 URDF flange-to-gripper chain does not traverse ft_sensor {resolved_ft_sensor!r}")

        mounting = np.eye(4, dtype=np.float64)
        for joint in reversed(chain_joints):
            mounting = mounting @ origin_transform(joint.find("origin"))
        offset = np.eye(4, dtype=np.float64)
        offset[:3, 3] = GRASP_OFFSET_IN_BASE_LINK
        return cls(runtime, path, mounting, mounting @ offset, ft_sensor=resolved_ft_sensor)

    @property
    def ik_seed(self) -> FloatArray:
        if self.robot_params.model.robot_name == "xarm7":
            return np.array([0, 0, 0, 0.5, -math.pi, -0.5, math.pi], dtype=np.float64)
        return np.asarray(self.robot_params.arm.default_qpos, dtype=np.float64)

    def home_flange(self, base_xyz: Sequence[float] | npt.NDArray[Any] = (0, 0, 0)) -> FloatArray:
        grasp = np.eye(4, dtype=np.float64)
        grasp[:3, 3] = np.asarray(HOME_GRASP_XYZ_M, dtype=np.float64) + base_xyz
        grasp[:3, :3] = rpy_matrix(*np.radians(HOME_GRASP_RPY_DEG))
        return self.tcp_to_flange(grasp)

    def tcp_to_flange(self, tcp_pose: npt.NDArray[Any]) -> FloatArray:
        return np.asarray(tcp_pose @ np.linalg.inv(self.flange_to_tcp), dtype=np.float64)

    def flange_to_tcp_pose(self, flange_pose: npt.NDArray[Any]) -> FloatArray:
        return np.asarray(flange_pose @ self.flange_to_tcp, dtype=np.float64)
