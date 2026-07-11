from __future__ import annotations
import numpy as np
from rigging_engine.uv_unwrapper import (
    unwrap_mesh,
    unwrap_cylindrical,
    _assign_primary_bones,
    _cluster_axis,
    _pack_islands,
)


def test_unwrap_empty():
    assert unwrap_mesh([]) == []


def test_unwrap_cylindrical_single_vertex():
    pos = np.array([[0.0, 0.0, 0.0]])
    uvs = unwrap_cylindrical(pos)
    assert uvs.shape == (1, 2)
    assert 0.0 <= uvs[0, 0] <= 1.0
    assert 0.0 <= uvs[0, 1] <= 1.0


def test_unwrap_cylindrical_four_verts():
    pos = np.array([
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [1.0, -1.0, 0.0],
        [-1.0, -1.0, 0.0],
    ])
    uvs = unwrap_cylindrical(pos)
    assert uvs.shape == (4, 2)
    for i in range(4):
        assert 0.0 <= uvs[i, 0] <= 1.0
        assert 0.0 <= uvs[i, 1] <= 1.0


def test_unwrap_mesh_flat():
    positions = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    uvs = unwrap_mesh(positions)
    assert len(uvs) == 6
    assert all(0.0 <= u <= 1.0 for u in uvs)


def test_unwrap_mesh_with_bone_weights():
    positions = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0]
    joints = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]
    weights = [1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0, 0, 0, 0, 1.0, 0, 0, 0]
    uvs = unwrap_mesh(positions, joints=joints, weights=weights)
    assert len(uvs) == 8
    assert all(0.0 <= u <= 1.0 for u in uvs)


def test_assign_primary_bones():
    joints = [0, 0, 0, 0, 1, 1, 1, 1]
    weights = [0.8, 0.1, 0.05, 0.05, 0.6, 0.3, 0.05, 0.05]
    bones = _assign_primary_bones(2, joints, weights)
    assert bones == [0, 1]


def test_cluster_axis_returns_unit_vector():
    points = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 2.0, 0.0],
    ])
    axis = _cluster_axis(points)
    assert abs(np.linalg.norm(axis) - 1.0) < 1e-6
    assert axis[1] > 0


def test_cluster_axis_primary_is_vertical():
    points = np.array([
        [0.1, 0.0, 0.1],
        [0.0, 1.0, 0.0],
        [-0.1, 2.0, -0.1],
    ])
    axis = _cluster_axis(points)
    assert abs(axis[1]) > abs(axis[0])
    assert abs(axis[1]) > abs(axis[2])


def test_pack_islands():
    nv = 6
    uvs1 = np.full((nv, 2), -1.0, dtype=float)
    uvs2 = np.full((nv, 2), -1.0, dtype=float)
    uvs1[[0, 1], :] = [[0.1, 0.2], [0.3, 0.4]]
    uvs2[[2, 3], :] = [[0.5, 0.6], [0.7, 0.8]]
    packed = _pack_islands([uvs1, uvs2], nv)
    assert len(packed) == nv * 2
    for i in range(0, len(packed), 2):
        assert 0.0 <= packed[i] <= 1.0
        assert 0.0 <= packed[i + 1] <= 1.0
