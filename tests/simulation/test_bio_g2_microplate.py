"""SBS 96-well microplate geometry, gripping-plane gap math, cache routing, and import purity tests."""

from __future__ import annotations

import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from ufactory.kinematics.orientation import axis_angle_matrix
from ufactory.robots.assembly import compose_robot_urdf
from ufactory.robots.asset_root import default_urdf_cache_dir

from examples.simulation.bio_g2_microplate import microplate
from examples.simulation.bio_g2_microplate.workstation import (
    collision_gripping_planes,
    signed_plate_gaps_mm,
)

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("offset_mm", [0, 1.445, -2.0, 35.0])
@pytest.mark.parametrize("down", [False, True])
def test_signed_gaps_use_collision_planes_and_world_poses(offset_mm: float, down: bool) -> None:
    pytest.importorskip("trimesh")
    combo_urdf = Path(compose_robot_urdf("xarm6_1305", "bio_gripper_g2"))
    planes = collision_gripping_planes(combo_urdf)
    rotation = axis_angle_matrix([1, 0, 0], np.pi if down else 0)
    quat = [0.0, 1.0, 0.0, 0.0] if down else [1.0, 0.0, 0.0, 0.0]
    translation = np.array([0.38, -0.12, 0.44])
    q = (150 - 71) / 2000
    poses = [(rotation @ np.array([0.059, sign * q, 0.027]) + translation, quat) for sign in (-1, 1)]
    plate_pos = rotation @ np.array([0.128, offset_mm / 1000, 0.050]) + translation
    gaps = signed_plate_gaps_mm(planes, poses, plate_pos, quat, np.asarray(microplate.plate_size_m()))
    expected = (150 - 85.48) / 2 + np.array([offset_mm, -offset_mm])
    np.testing.assert_allclose(gaps, expected, atol=1e-5)


def test_plate_yaw_changes_projected_width_and_detects_penetration() -> None:
    planes = [
        (np.array([0.0, -0.05, 0.0]), np.array([0.0, 1.0, 0.0])),
        (np.array([0.0, 0.05, 0.0]), np.array([0.0, -1.0, 0.0])),
    ]
    angle = 0.2
    size = np.asarray(microplate.plate_size_m())
    quat = [np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)]
    poses = [(np.zeros(3), [1.0, 0.0, 0.0, 0.0])] * 2
    gaps = signed_plate_gaps_mm(planes, poses, np.zeros(3), quat, size)
    expected = (100 - (size[0] * np.sin(angle) + size[1] * np.cos(angle)) * 1000) / 2
    np.testing.assert_allclose(gaps, expected, atol=1e-12)
    assert gaps.max() < 0


@pytest.fixture(scope="module")
def plate() -> dict:
    return microplate.build_microplate()


def test_plate_dimensions_mass_inertia_and_convex_grip_faces(plate: dict) -> None:
    trimesh = pytest.importorskip("trimesh")

    size = np.array([0.12776, 0.08548, 0.01435])
    for filename in ("sbs_96_well.glb", "sbs_96_well_convex.stl"):
        mesh = trimesh.load(microplate.ASSET_DIR / filename, force="mesh")
        np.testing.assert_allclose(mesh.extents, size, atol=2e-8)
        np.testing.assert_allclose(mesh.bounds.mean(axis=0), 0.0, atol=1e-8)
    collision = trimesh.load(microplate.ASSET_DIR / "sbs_96_well_convex.stl", force="mesh")
    assert collision.is_convex and collision.is_watertight
    assert np.count_nonzero(np.abs(collision.face_normals[:, 1]) > 0.99) == 4
    root = ET.parse(microplate.PLATE_URDF).getroot()
    assert float(root.find("link/inertial/mass").get("value")) == 0.1
    inertia = root.find("link/inertial/inertia")
    expected = (
        0.1 / 12 * np.array([size[1] ** 2 + size[2] ** 2, size[0] ** 2 + size[2] ** 2, size[0] ** 2 + size[1] ** 2])
    )
    np.testing.assert_allclose([float(inertia.get(key)) for key in ("ixx", "iyy", "izz")], expected)
    assert plate["assumptions"]["skirt_wall_m"] == 0.00127


def test_visual_has_96_open_wells_on_9mm_pitch(plate: dict) -> None:
    trimesh = pytest.importorskip("trimesh")

    mesh = trimesh.load(microplate.ASSET_DIR / "sbs_96_well.glb", force="mesh")
    triangles = mesh.triangles
    triangles = triangles[np.all(np.abs(triangles[:, :, 2] - 0.01435 / 2) < 1e-8, axis=1), :, :2]

    def covered(point: np.ndarray) -> bool:
        edges = np.roll(triangles, -1, axis=1) - triangles
        delta = np.asarray(point) - triangles
        cross = edges[:, :, 0] * delta[:, :, 1] - edges[:, :, 1] * delta[:, :, 0]
        return bool(np.any(np.all(cross >= -1e-12, axis=1) | np.all(cross <= 1e-12, axis=1)))

    for row in range(8):
        for column in range(12):
            center = np.array([-0.0495 + column * 0.009, 0.0315 - row * 0.009])
            assert not covered(center)
            assert covered(center + [0.004, 0])
    assert plate["source"]["license"] == "BSD-3-Clause"
    assert (
        json.loads((microplate.ASSET_DIR / "SBS_96_well_plate.json").read_text(encoding="utf-8"))["number_of_wells"]
        == 96
    )


def test_microplate_routes_missing_prebuilt_to_user_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("UFACTORY_CACHE_DIR", str(tmp_path / "ucache"))
    plate_info = microplate.build_microplate()
    assert plate_info["mass_kg"] == pytest.approx(microplate.PLATE_MASS_KG)

    orig_exists = microplate._has_complete_assets
    monkeypatch.setattr(
        microplate,
        "_has_complete_assets",
        lambda d, *, export_stl=False: False if d == microplate.ASSET_DIR else orig_exists(d, export_stl=export_stl),
    )
    pytest.importorskip("trimesh")
    expected_dir = default_urdf_cache_dir("microplate")
    assert not expected_dir.exists()
    out_urdf = microplate.microplate_urdf_path()
    assert out_urdf == expected_dir / "sbs_96_well.urdf"
    assert out_urdf.is_file()


def test_microplate_modules_do_no_asset_reads_or_writes_on_import(tmp_path: Path) -> None:
    code = """
import builtins
import io
import os
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
TMP = Path(sys.argv[2]).resolve()
ASSET_DIR = (ROOT / "examples" / "simulation" / "bio_g2_microplate" / "assets").resolve()
os.environ["UFACTORY_CACHE_DIR"] = str(TMP / "cache")

reads_in_assets = []
writes = []

orig_open = builtins.open
orig_write_bytes = Path.write_bytes
orig_write_text = Path.write_text
orig_mkdir = Path.mkdir

def _is_write_mode(mode: object) -> bool:
    return isinstance(mode, str) and any(ch in mode for ch in ("w", "a", "x", "+"))

def _guard_open(file, mode="r", *args, **kwargs):
    if _is_write_mode(mode):
        writes.append(f"open:{file}:{mode}")
        raise AssertionError(f"import-time write via open: {file}")
    p = Path(os.fspath(file)).resolve()
    if p.is_relative_to(ASSET_DIR):
        reads_in_assets.append(str(p))
        raise AssertionError(f"import-time asset read via open: {p}")
    return orig_open(file, mode, *args, **kwargs)

def _guard_write_bytes(self, *args, **kwargs):
    writes.append(f"write_bytes:{self}")
    raise AssertionError(f"import-time write_bytes: {self}")

def _guard_write_text(self, *args, **kwargs):
    writes.append(f"write_text:{self}")
    raise AssertionError(f"import-time write_text: {self}")

def _guard_mkdir(self, *args, **kwargs):
    writes.append(f"mkdir:{self}")
    raise AssertionError(f"import-time mkdir: {self}")

builtins.open = _guard_open
io.open = _guard_open
Path.write_bytes = _guard_write_bytes
Path.write_text = _guard_write_text
Path.mkdir = _guard_mkdir

import examples.simulation.bio_g2_microplate
import examples.simulation.bio_g2_microplate.microplate
import examples.simulation.bio_g2_microplate.workstation
import examples.simulation.bio_g2_microplate.collision
import examples.simulation.bio_g2_microplate.replay
import examples.simulation.bio_g2_microplate.run

assert not reads_in_assets, reads_in_assets
assert not writes, writes
assert not (TMP / "cache").exists()
"""
    proc = subprocess.run(
        [sys.executable, "-c", code, str(ROOT), str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
