from __future__ import annotations
import numpy as np
from rigging_engine.lod_generator import (
    LodConfig,
    generate_lod,
    generate_lods,
)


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


def test_lod_config_from_base():
    config = LodConfig.from_base_count(1000)
    assert config.target_tris_lod1 == 500
    assert config.target_tris_lod2 == 250


def test_lod_config_small():
    config = LodConfig.from_base_count(2)
    assert config.target_tris_lod1 == 4
    assert config.target_tris_lod2 == 4


def test_generate_lod_no_reduction():
    verts, faces = _make_dense_plane_3d(10)
    result = generate_lod(verts, faces, target_tris=faces.shape[0] * 10)
    assert result is not None
    assert result["num_verts"] == verts.shape[0]
    assert result["num_faces"] == faces.shape[0]


def test_generate_lod_reduction():
    verts, faces = _make_dense_plane_3d(60)
    nf0 = faces.shape[0]
    result = generate_lod(verts, faces, target_tris=nf0 // 4)
    assert result is not None
    assert result["num_faces"] < nf0
    assert result["num_verts"] < verts.shape[0]


def test_generate_lods_returns_lod0():
    verts, faces = _make_dense_plane_3d(10)
    lods = generate_lods(verts, faces)
    assert "lod0" in lods
    assert lods["lod0"]["num_verts"] == verts.shape[0]


def test_generate_lods_reduces():
    verts, faces = _make_dense_plane_3d(60)
    nf0 = faces.shape[0]
    lods = generate_lods(verts, faces)
    assert "lod1" in lods
    assert "lod2" in lods
    assert lods["lod1"]["num_faces"] < nf0
    assert lods["lod2"]["num_faces"] <= lods["lod1"]["num_faces"]


def test_generate_lods_with_custom_config():
    verts, faces = _make_dense_plane_3d(60)
    config = LodConfig(target_tris_lod1=100, target_tris_lod2=50)
    lods = generate_lods(verts, faces, config)
    assert "lod1" in lods
    assert "lod2" in lods


def test_generate_lod_empty():
    result = generate_lod(np.empty((0, 3)), np.empty((0, 3), dtype=np.int32), 100)
    assert result is None or result["num_faces"] == 0


def test_generate_lods_keys():
    verts, faces = _make_dense_plane_3d(10)
    lods = generate_lods(verts, faces)
    for key in ("lod0", "lod1", "lod2"):
        if key in lods:
            for field in ("vertices", "faces", "num_verts", "num_faces"):
                assert field in lods[key]
