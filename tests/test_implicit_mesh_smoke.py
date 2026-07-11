from __future__ import annotations
import numpy as np
from rigging_engine.implicit_mesh import (
    build_implicit_mesh,
    _bone_segments,
    eval_sdf,
    _bone_point_sdf,
    _compute_normals,
    _auto_skin_simple,
)


_SKELETON = {
    "Hips": (0.0, 0.0, 0.0),
    "Spine": (0.0, 0.3, 0.0),
    "Chest": (0.0, 0.6, 0.0),
    "Neck": (0.0, 0.9, 0.0),
    "Head": (0.0, 1.1, 0.0),
    "LeftShoulder": (-0.15, 0.6, 0.0),
    "LeftUpperArm": (-0.3, 0.5, 0.0),
    "LeftLowerArm": (-0.3, 0.2, 0.0),
    "LeftHand": (-0.3, 0.0, 0.0),
    "RightShoulder": (0.15, 0.6, 0.0),
    "RightUpperArm": (0.3, 0.5, 0.0),
    "RightLowerArm": (0.3, 0.2, 0.0),
    "RightHand": (0.3, 0.0, 0.0),
    "LeftUpperLeg": (-0.1, -0.3, 0.0),
    "LeftLowerLeg": (-0.1, -0.7, 0.0),
    "LeftFoot": (-0.1, -1.0, 0.0),
    "RightUpperLeg": (0.1, -0.3, 0.0),
    "RightLowerLeg": (0.1, -0.7, 0.0),
    "RightFoot": (0.1, -1.0, 0.0),
}


def test_bone_segments_extracts_valid_count():
    segs = _bone_segments(_SKELETON)
    assert len(segs) > 0
    for a, b, r in segs:
        assert r > 0


def test_sdf_inside_is_negative():
    segs = _bone_segments(_SKELETON)
    d = eval_sdf(np.array([0.0, 0.0, 0.0]), segs)
    assert d < 0, "Hips should be inside body"


def test_sdf_far_away_is_positive():
    segs = _bone_segments(_SKELETON)
    d = eval_sdf(np.array([100.0, 100.0, 100.0]), segs)
    assert d > 0, "Far point should be outside body"


def test_bone_point_sdf_at_center():
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([0.0, 1.0, 0.0])
    d = _bone_point_sdf(np.array([0.0, 0.5, 0.0]), a, b, 0.1)
    assert abs(d - (-0.1)) < 0.001


def test_bone_point_sdf_at_end():
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([0.0, 1.0, 0.0])
    d = _bone_point_sdf(np.array([0.2, 1.0, 0.0]), a, b, 0.1)
    assert abs(d - 0.1) < 0.001


def test_compute_normals():
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=float)
    faces = np.array([[0, 1, 2]], dtype=int)
    norms = _compute_normals(verts, faces)
    assert norms.shape == (3, 3)
    assert abs(np.linalg.norm(norms[0]) - 1.0) < 0.01


def test_auto_skin_simple_returns_valid():
    verts = np.array([[0.0, 0.0, 0.0]], dtype=float)
    joints, weights = _auto_skin_simple(verts, _SKELETON)
    assert len(joints) == 4
    assert len(weights) == 4
    assert abs(sum(weights) - 1.0) < 0.01


def test_build_implicit_mesh_smoke():
    result = build_implicit_mesh(_SKELETON, grid_resolution=16)
    assert result is not None
    assert result["num_verts"] > 0
    assert result["num_faces"] > 0
    assert len(result["positions"]) == result["num_verts"] * 3
    assert len(result["normals"]) == result["num_verts"] * 3
    assert len(result["joints"]) == result["num_verts"] * 4
    assert len(result["weights"]) == result["num_verts"] * 4
