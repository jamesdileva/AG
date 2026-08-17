from __future__ import annotations
import math
from rigging_engine.mesh_builder import subdivide_mesh


def _tri():
    pos = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    nrm = [0.0, 0.0, 1.0] * 3
    idx = [0, 1, 2]
    return pos, nrm, idx


def test_subdivide_zero_levels_is_noop():
    pos, nrm, idx = _tri()
    p, n, i, j, w = subdivide_mesh(pos, nrm, idx, levels=0)
    assert p == pos
    assert i == idx


def test_subdivide_one_level_splits_each_triangle_into_four():
    pos, nrm, idx = _tri()
    p, n, i, j, w = subdivide_mesh(pos, nrm, idx, levels=1)
    assert len(i) // 3 == 4
    assert len(p) // 3 == 6


def test_subdivide_two_levels():
    pos, nrm, idx = _tri()
    p, n, i, _, _ = subdivide_mesh(pos, nrm, idx, levels=2)
    assert len(i) // 3 == 16


def test_subdivide_preserves_skin_alignment():
    pos, nrm, idx = _tri()
    joints = [3, 0, 0, 0] * 3
    weights = [1.0, 0.0, 0.0, 0.0] * 3
    p, n, i, j, w = subdivide_mesh(pos, nrm, idx, joints, weights, levels=1)
    nv = len(p) // 3
    assert len(j) == nv * 4
    assert len(w) == nv * 4
    assert all(val == 3 for val in j[::4])


def test_subdivide_midpoint_positions():
    pos, nrm, idx = _tri()
    p, n, i, _, _ = subdivide_mesh(pos, nrm, idx, levels=1)
    midpoints = [tuple(p[k*3:k*3+3]) for k in range(3, 6)]
    assert (0.5, 0.0, 0.0) in midpoints
    assert (0.5, 0.5, 0.0) in midpoints
    assert (0.0, 0.5, 0.0) in midpoints


def test_subdivide_normals_unit_length():
    pos, nrm, idx = _tri()
    p, n, i, _, _ = subdivide_mesh(pos, nrm, idx, levels=1)
    for k in range(len(n) // 3):
        nx, ny, nz = n[k*3], n[k*3+1], n[k*3+2]
        assert abs(math.sqrt(nx*nx + ny*ny + nz*nz) - 1.0) < 1e-6
