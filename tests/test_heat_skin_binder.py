from __future__ import annotations
import math
import numpy as np
import pytest

from rigging_engine.heat_skin_binder import (
    _distance_to_segment,
    build_segments,
    compute_volumetric_joints,
    compute_heat_weights,
    enforce_max_four_bones,
    bind_heat_skinning,
)
from rigging_engine.gltf_exporter import BONE_HIERARCHY


def _sample_skeleton() -> dict[str, tuple[float, float, float]]:
    return {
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


def _make_capsule_mesh(
    skel: dict,
    segments: list,
    n_rings: int = 6,
    n_slices: int = 8,
    radius: float = 0.08,
) -> tuple[np.ndarray, np.ndarray]:
    verts: list[np.ndarray] = []
    tris: list[int] = []
    for parent, child, a, b in segments:
        ab = b - a
        length = float(np.linalg.norm(ab))
        if length < 1e-8:
            continue
        direction = ab / length
        up = np.array([0.0, 0.0, 1.0], dtype=float)
        if abs(np.dot(direction, up)) > 0.99:
            up = np.array([1.0, 0.0, 0.0], dtype=float)
        right = np.cross(direction, up)
        right = right / max(float(np.linalg.norm(right)), 1e-12)
        forward = np.cross(right, direction)

        base = len(verts)

        for ring in range(n_rings):
            t = ring / max(n_rings - 1, 1)
            center = a + t * ab
            for sl in range(n_slices):
                theta = 2.0 * np.pi * sl / n_slices
                offset = (
                    right * (radius * math.cos(theta))
                    + forward * (radius * math.sin(theta))
                )
                verts.append(center + offset)

        verts.append(a - direction * radius)
        verts.append(b + direction * radius)

        cap_a_idx = len(verts) - 2
        cap_b_idx = len(verts) - 1

        for ring in range(n_rings - 1):
            for sl in range(n_slices):
                a0 = base + ring * n_slices + sl
                a1 = base + ring * n_slices + (sl + 1) % n_slices
                b0 = base + (ring + 1) * n_slices + sl
                b1 = base + (ring + 1) * n_slices + (sl + 1) % n_slices
                tris.extend([a0, a1, b1, a0, b1, b0])

        for sl in range(n_slices):
            a0 = base + sl
            a1 = base + (sl + 1) % n_slices
            tris.extend([a0, cap_a_idx, a1])

            b0 = base + (n_rings - 1) * n_slices + sl
            b1 = base + (n_rings - 1) * n_slices + (sl + 1) % n_slices
            tris.extend([b0, b1, cap_b_idx])

    tris_arr = np.array(tris, dtype=int)
    if tris_arr.ndim == 1 and tris_arr.shape[0] > 0:
        tris_arr = tris_arr.reshape(-1, 3)
    return np.array(verts, dtype=float), tris_arr


def test_distance_to_segment_returns_float():
    p = np.array([0.0, 0.15, 0.0])
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([0.0, 0.3, 0.0])
    dist, t = _distance_to_segment(p, a, b)
    assert isinstance(dist, float)
    assert isinstance(t, float)
    assert abs(dist) < 0.01
    assert 0.4 < t < 0.6


def test_distance_to_segment_far_point():
    p = np.array([10.0, 10.0, 10.0])
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([0.0, 0.3, 0.0])
    dist, t = _distance_to_segment(p, a, b)
    assert dist > 15.0
    assert 0.0 <= t <= 1.0


def test_build_segments_returns_valid():
    skel = _sample_skeleton()
    segs = build_segments(skel, BONE_HIERARCHY)
    assert len(segs) > 0
    for parent, child, a, b in segs:
        assert parent in skel
        assert child in skel
        assert a.shape == (3,)
        assert b.shape == (3,)
        assert float(np.linalg.norm(b - a)) > 1e-8


def test_compute_volumetric_joints_preserves_keys():
    skel = _sample_skeleton()
    segs = build_segments(skel, BONE_HIERARCHY)
    verts, tris = _make_capsule_mesh(skel, segs, n_rings=4, n_slices=6)
    result = compute_volumetric_joints(verts, skel, BONE_HIERARCHY)
    assert isinstance(result, dict)
    for bone in skel:
        assert bone in result
        x, y, z = result[bone]
        assert isinstance(x, float)
        assert isinstance(y, float)
        assert isinstance(z, float)


def test_compute_heat_weights_returns_valid():
    skel = _sample_skeleton()
    segs = build_segments(skel, BONE_HIERARCHY)
    verts, tris = _make_capsule_mesh(skel, segs, n_rings=4, n_slices=6)
    per_vertex, field_map = compute_heat_weights(verts, tris, skel, BONE_HIERARCHY)
    assert len(per_vertex) == verts.shape[0]
    assert len(field_map) > 0
    for vi, entries in enumerate(per_vertex):
        assert len(entries) > 0
        for bi, w in entries:
            assert isinstance(bi, int)
            assert isinstance(w, float)
            assert w >= 0.0


def test_weights_sum_to_one():
    skel = _sample_skeleton()
    segs = build_segments(skel, BONE_HIERARCHY)
    verts, tris = _make_capsule_mesh(skel, segs, n_rings=4, n_slices=6)
    per_vertex, _ = compute_heat_weights(verts, tris, skel, BONE_HIERARCHY)
    for vi in range(verts.shape[0]):
        entries = per_vertex[vi]
        total = sum(w for _, w in entries)
        assert abs(total - 1.0) < 0.01


def test_enforce_max_four_bones_limits():
    per_vertex: list[list[tuple[int, float]]] = [
        [(0, 0.5), (1, 0.3), (2, 0.1), (3, 0.05), (4, 0.03), (5, 0.02)],
        [(0, 1.0)],
        [(3, 0.4), (7, 0.6)],
    ]
    joints, weights = enforce_max_four_bones(per_vertex)
    assert len(joints) == 3 * 4
    assert len(weights) == 3 * 4

    for vi in range(3):
        wsum = sum(weights[vi * 4 : vi * 4 + 4])
        assert abs(wsum - 1.0) < 0.01
        nonzero = sum(1 for k in range(4) if weights[vi * 4 + k] > 0)
        assert nonzero <= 4


def test_enforce_max_four_bones_all_zero():
    per_vertex: list[list[tuple[int, float]]] = [
        [],
        [],
    ]
    joints, weights = enforce_max_four_bones(per_vertex)
    assert len(joints) == 2 * 4
    assert len(weights) == 2 * 4


def test_bind_heat_skinning_returns_dict():
    skel = _sample_skeleton()
    segs = build_segments(skel, BONE_HIERARCHY)
    verts, tris = _make_capsule_mesh(skel, segs, n_rings=4, n_slices=6)
    n_verts = verts.shape[0]

    pos = list(verts.flatten())
    nrm = list(np.zeros_like(verts).flatten())
    idx = list(tris.flatten())

    result = bind_heat_skinning(pos, nrm, idx, skel)
    assert isinstance(result, dict)
    assert "all_pos" in result
    assert "all_jnt" in result
    assert "all_wgt" in result
    assert "skeleton" in result

    assert len(result["all_jnt"]) == n_verts * 4
    assert len(result["all_wgt"]) == n_verts * 4

    for vi in range(n_verts):
        wsum = sum(result["all_wgt"][vi * 4 : vi * 4 + 4])
        assert abs(wsum - 1.0) < 0.01


def test_bind_heat_skinning_no_triangles():
    skel = _sample_skeleton()
    verts = np.array([[0.0, 0.0, 0.0], [0.0, 0.3, 0.0]], dtype=float)
    pos = list(verts.flatten())
    nrm = [0.0] * 6
    idx: list[int] = []

    result = bind_heat_skinning(pos, nrm, idx, skel)
    assert "all_jnt" in result
    assert "all_wgt" in result


def test_bind_heat_skinning_single_tetrahedron():
    skel = {"Spine": (0.0, 0.1, 0.0), "Hips": (0.0, 0.0, 0.0)}
    verts = np.array([
        [0.0, 0.0, 0.0],
        [0.1, 0.0, 0.0],
        [0.0, 0.1, 0.0],
        [0.0, 0.0, 0.1],
    ], dtype=float)
    tris = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]], dtype=int)
    pos = list(verts.flatten())
    nrm = list(np.zeros_like(verts).flatten())
    idx = list(tris.flatten())

    result = bind_heat_skinning(pos, nrm, idx, skel)
    n_verts = verts.shape[0]
    assert len(result["all_jnt"]) == n_verts * 4
    assert len(result["all_wgt"]) == n_verts * 4
    for vi in range(n_verts):
        assert abs(sum(result["all_wgt"][vi * 4 : vi * 4 + 4]) - 1.0) < 0.01
