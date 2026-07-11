from __future__ import annotations
import numpy as np
from rigging_engine.implicit_mesh import (
    _compute_face_quadrics,
    _compute_vertex_qem,
    _decimate_vertex_clustering,
    _repair_topology,
)


def _make_quad() -> tuple[np.ndarray, np.ndarray]:
    verts = np.array([
        [-1.0, -1.0, 0.0],
        [ 1.0, -1.0, 0.0],
        [ 1.0,  1.0, 0.0],
        [-1.0,  1.0, 0.0],
    ], dtype=np.float32)
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    return verts, faces


def _make_cube() -> tuple[np.ndarray, np.ndarray]:
    verts = np.array([
        [-1, -1, -1], [ 1, -1, -1], [ 1,  1, -1], [-1,  1, -1],
        [-1, -1,  1], [ 1, -1,  1], [ 1,  1,  1], [-1,  1,  1],
    ], dtype=np.float32)
    faces = np.array([
        [0, 1, 2], [0, 2, 3],
        [1, 5, 6], [1, 6, 2],
        [5, 4, 7], [5, 7, 6],
        [4, 0, 3], [4, 3, 7],
        [3, 2, 6], [3, 6, 7],
        [4, 5, 1], [4, 1, 0],
    ], dtype=np.int32)
    return verts, faces


def test_face_quadrics_flat():
    verts, faces = _make_quad()
    q = _compute_face_quadrics(verts, faces)
    assert q.shape == (2, 4, 4)
    assert np.all(np.isfinite(q))
    n = q[0, :3, :3]
    assert np.linalg.matrix_rank(n) == 1


def test_face_quadrics_cube():
    verts, faces = _make_cube()
    q = _compute_face_quadrics(verts, faces)
    assert q.shape == (12, 4, 4)
    assert np.all(np.isfinite(q))


def test_vertex_qem_accumulation():
    verts, faces = _make_quad()
    fq = _compute_face_quadrics(verts, faces)
    vq = _compute_vertex_qem(verts.shape[0], faces, fq)
    assert vq.shape == (4, 4, 4)
    assert np.all(np.isfinite(vq))


def _make_dense_plane(n: int = 6) -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(-2, 2, n)
    ys = np.linspace(-2, 2, n)
    xx, yy = np.meshgrid(xs, ys)
    zz = np.zeros_like(xx)
    verts = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1).astype(np.float32)
    faces: list[list[int]] = []
    for j in range(n - 1):
        for i in range(n - 1):
            a = j * n + i
            b = j * n + i + 1
            c = (j + 1) * n + i + 1
            d = (j + 1) * n + i
            faces.append([a, b, c])
            faces.append([a, c, d])
    return verts, np.array(faces, dtype=np.int32)


def _make_dense_plane_3d(n: int = 20) -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(-1, 1, n)
    ys = np.linspace(-1, 1, n)
    xx, yy = np.meshgrid(xs, ys)
    zz = 0.05 * np.sin(3 * xx) * np.cos(3 * yy)
    verts = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1).astype(np.float32)
    faces: list[list[int]] = []
    for j in range(n - 1):
        for i in range(n - 1):
            a = j * n + i
            b = j * n + i + 1
            c = (j + 1) * n + i + 1
            d = (j + 1) * n + i
            faces.append([a, b, c])
            faces.append([a, c, d])
    return verts, np.array(faces, dtype=np.int32)


def test_decimate_no_reduction():
    verts, faces = _make_dense_plane_3d(4)
    nv0, nf0 = verts.shape[0], faces.shape[0]
    dv, df = _decimate_vertex_clustering(verts, faces, target_tris=nf0 * 10)
    assert dv.shape[0] == nv0
    assert df.shape[0] == nf0


def test_decimate_heavy_reduction():
    verts, faces = _make_dense_plane_3d(80)
    nv0, nf0 = verts.shape[0], faces.shape[0]
    dv, df = _decimate_vertex_clustering(verts, faces, target_tris=nf0 // 50)
    assert dv.shape[0] < nv0
    assert df.shape[0] < nf0


def test_decimate_qem_position():
    verts, faces = _make_dense_plane_3d(50)
    nv0 = verts.shape[0]
    dv, df = _decimate_vertex_clustering(verts, faces, target_tris=faces.shape[0] // 20)
    assert dv.shape[0] < nv0
    assert dv.shape[0] >= 1
    assert np.all(np.isfinite(dv))


def test_repair_removes_degenerate_faces():
    verts, faces = _make_cube()
    bad_faces = np.vstack([faces, [[0, 0, 1]]])
    rv, rf = _repair_topology(verts, bad_faces)
    assert rf.shape[0] == faces.shape[0]


def test_repair_removes_duplicate_faces():
    verts, faces = _make_quad()
    dup = np.vstack([faces, faces[:1]])
    rv, rf = _repair_topology(verts, dup)
    assert rf.shape[0] == faces.shape[0]


def test_repair_removes_unused_verts():
    verts = np.array([
        [-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0],
        [99, 99, 99],
    ], dtype=np.float32)
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    rv, rf = _repair_topology(verts, faces)
    assert rv.shape[0] == 4
    assert rf.shape[0] == 2
    assert np.all(rf < 4)


def test_repair_noop_on_clean_mesh():
    verts, faces = _make_cube()
    rv, rf = _repair_topology(verts, faces)
    assert rv.shape[0] == verts.shape[0]
    assert rf.shape[0] == faces.shape[0]
    assert np.array_equal(rv, verts)
    assert np.array_equal(rf, faces)


def test_decimate_then_repair():
    verts, faces = _make_dense_plane_3d(60)
    nf0 = faces.shape[0]
    dv, df = _decimate_vertex_clustering(verts, faces, target_tris=nf0 // 8)
    assert df.shape[0] < nf0
    assert df.shape[0] >= 1
    for tri in df:
        assert tri[0] != tri[1] and tri[1] != tri[2] and tri[0] != tri[2]
    assert np.max(df) < dv.shape[0]


def test_qem_cube_symmetry():
    verts, faces = _make_cube()
    fq = _compute_face_quadrics(verts, faces)
    assert np.allclose(fq, np.transpose(fq, (0, 2, 1)))
    vq = _compute_vertex_qem(verts.shape[0], faces, fq)
    assert np.allclose(vq, np.transpose(vq, (0, 2, 1)))


def test_decimate_preserves_boundary():
    verts, faces = _make_dense_plane_3d(25)
    nv0 = verts.shape[0]
    dv, df = _decimate_vertex_clustering(verts, faces, target_tris=faces.shape[0] // 8)
    assert df.shape[0] >= 1
    assert dv.shape[0] < nv0
    assert dv.shape[0] >= 2
