from __future__ import annotations
import numpy as np
from rigging_engine.triposr_bridge import (
    auto_skin_mesh,
    retarget_skeleton,
    _distance_to_segment,
)
from rigging_engine.gltf_exporter import BONE_HIERARCHY, MECANIM_REQUIRED_15


def _sample_skeleton():
    return {
        "Hips": (0.0, 0.0, 0.0),
        "Spine": (0.0, 0.2, 0.0),
        "Chest": (0.0, 0.4, 0.0),
        "Neck": (0.0, 0.55, 0.0),
        "Head": (0.0, 0.7, 0.0),
        "LeftShoulder": (-0.15, 0.42, 0.0),
        "LeftUpperArm": (-0.25, 0.3, 0.0),
        "LeftLowerArm": (-0.25, 0.1, 0.0),
        "LeftHand": (-0.25, -0.05, 0.0),
        "RightShoulder": (0.15, 0.42, 0.0),
        "RightUpperArm": (0.25, 0.3, 0.0),
        "RightLowerArm": (0.25, 0.1, 0.0),
        "RightHand": (0.25, -0.05, 0.0),
        "LeftUpperLeg": (-0.08, -0.2, 0.0),
        "LeftLowerLeg": (-0.08, -0.5, 0.0),
        "LeftFoot": (-0.08, -0.75, 0.0),
        "RightUpperLeg": (0.08, -0.2, 0.0),
        "RightLowerLeg": (0.08, -0.5, 0.0),
        "RightFoot": (0.08, -0.75, 0.0),
    }


def test_distance_to_segment():
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    p = np.array([0.5, 0.5, 0.0])
    dist, t, closest = _distance_to_segment(p, a, b)
    assert abs(dist - 0.5) < 0.01
    assert abs(t - 0.5) < 0.01


def test_distance_to_segment_at_endpoint():
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    p = np.array([2.0, 0.0, 0.0])
    dist, t, closest = _distance_to_segment(p, a, b)
    assert abs(t - 1.0) < 0.01
    assert abs(closest[0] - 1.0) < 0.01


def test_auto_skin_returns_correct_count():
    skel = _sample_skeleton()
    verts = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [-0.1, -0.3, 0.0]], dtype=float)
    joints, weights = auto_skin_mesh(verts, skel)
    assert len(joints) == 3 * 4
    assert len(weights) == 3 * 4


def test_retarget_scales_to_mesh():
    """Skeleton should be scaled up to match larger mesh."""
    skel = _sample_skeleton()
    # tall mesh (height 10.0) - skeleton (height ~1.45) should scale up
    verts = np.array([
        [-0.5, -5.0, -0.3],
        [0.5, 5.0, 0.3],
    ], dtype=float)
    result = retarget_skeleton(skel, verts)
    # Height of retargeted skeleton should roughly match mesh height
    skeleton_height = max(v[1] for v in result.values()) - min(v[1] for v in result.values())
    assert 9.0 < skeleton_height < 11.0


def test_retarget_preserves_all_bones():
    skel = _sample_skeleton()
    verts = np.array([[-0.5, -1.0, -0.3], [0.5, 1.0, 0.3]], dtype=float)
    result = retarget_skeleton(skel, verts)
    for bn in MECANIM_REQUIRED_15:
        assert bn in result


def test_auto_skin_with_two_vertices():
    skel = _sample_skeleton()
    verts = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=float)
    joints, weights = auto_skin_mesh(verts, skel)
    assert len(joints) == 2 * 4
    assert len(weights) == 2 * 4
