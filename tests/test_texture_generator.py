from __future__ import annotations
import time

import numpy as np

from rigging_engine import texture_generator as t


def _synthetic_mesh(nv: int = 2000):
    rng = np.random.default_rng(0)
    verts = (rng.random(nv * 3) * 2 - 1).tolist()
    nrm = (rng.random(nv * 3) * 2 - 1).tolist()
    cols = rng.random(nv * 3).tolist()
    uvs = t.spherical_uvs(verts)
    return verts, nrm, cols, uvs


def _png_header_ok(data: bytes) -> bool:
    return data[:8] == b"\x89PNG\r\n\x1a\n"


def test_png_bytes_vectorized():
    buf = np.zeros((16, 16, 3), dtype=np.float64)
    buf[:] = (10, 20, 30)
    data = t._png_bytes(buf)
    assert _png_header_ok(data)
    # decode via PIL if available to confirm it's a real RGB PNG
    try:
        from PIL import Image
        import io
        img = Image.open(io.BytesIO(data))
        assert img.size == (16, 16)
        assert img.mode == "RGB"
    except ImportError:
        pass


def test_bake_albedo_valid_and_timed():
    verts, nrm, cols, uvs = _synthetic_mesh()
    s = time.perf_counter()
    data = t.bake_albedo(verts, uvs, cols, 512)
    dt = time.perf_counter() - s
    assert _png_header_ok(data)
    # A 512 bake should be fast (vectorized, no per-texel Python loop).
    assert dt < 1.0, f"albedo bake too slow: {dt*1000:.0f} ms"


def test_bake_detail_normal_valid_and_timed():
    verts, nrm, cols, uvs = _synthetic_mesh()
    s = time.perf_counter()
    data = t.bake_detail_normal(verts, nrm, uvs, 512)
    dt = time.perf_counter() - s
    assert _png_header_ok(data)
    assert dt < 1.0, f"detail normal bake too slow: {dt*1000:.0f} ms"


def test_bake_normal_map_vectorized():
    verts, nrm, cols, uvs = _synthetic_mesh()
    data = t.bake_normal_map(verts, nrm, uvs, 256)
    assert _png_header_ok(data)


def test_bake_orm_vectorized():
    verts, nrm, cols, uvs = _synthetic_mesh()
    data = t.bake_orm_map(verts, uvs, 256)
    assert _png_header_ok(data)


def test_generate_procedural_textures_returns_albedo_normal():
    verts, nrm, cols, uvs = _synthetic_mesh()
    tex = t.generate_procedural_textures(verts, nrm, cols, size=256)
    kinds = {d["kind"] for d in tex}
    assert "albedo" in kinds
    assert "normal" in kinds
    for d in tex:
        assert _png_header_ok(d["data"])


def test_empty_mesh_returns_empty():
    assert t.bake_albedo([], [], [], 64) == b""


def test_dilate_atlas_bleeds_into_gutter():
    # Two colored islands separated by empty (unwritten) texels. Dilation must
    # push island color into the border gutter so bilinear sampling across a UV
    # island edge never grabs the (gray) background -> no seam line.
    size = 64
    buf = np.full((size, size, 3), 179.0)  # default gray
    written = np.zeros((size, size), dtype=bool)
    buf[10:20, 10:20] = [200, 150, 120]
    written[10:20, 10:20] = True
    before = int((~written).sum())
    db, dm = t._dilate_atlas(buf, written, passes=6)
    after = int((~dm).sum())
    assert after < before, "dilation did not grow the written mask"
    # A texel one step outside the island now carries island color, not gray.
    assert np.allclose(db[15, 21], [200, 150, 120])


def test_dilate_atlas_noop_when_full():
    buf = np.ones((8, 8, 3))
    written = np.ones((8, 8), dtype=bool)
    db, dm = t._dilate_atlas(buf, written, passes=4)
    assert np.array_equal(db, buf) and dm.all()
    assert t.bake_detail_normal([], [], [], 64) == b""


def test_dilate_atlas_reaches_wide_gutter():
    # A thin "inner-leg" style island with an empty gutter on one side must be
    # fully filled when the dilation pass count covers the gutter. The live/export
    # path now uses passes=max(8, size//64) -> 16 at 1024, which must bridge a
    # realistic packed-island gutter (margin 0.02 -> a few texels, well under 16).
    size = 128
    buf = np.full((size, size, 3), 179.0)  # default gray gutter
    written = np.zeros((size, size), dtype=bool)
    buf[40:50, 10:20] = [200, 150, 120]
    written[40:50, 10:20] = True
    # Gutter of ~12 texels (cols 20..31) before the far wall -> covered by 16 passes.
    db, dm = t._dilate_atlas(buf, written, passes=16)
    assert dm[40:50, 20:32].all(), "realistic gutter not filled at 16 passes"
    assert not np.allclose(db[45, 31], [179, 179, 179]), "gutter still gray"


def test_dilate_atlas_fills_full_mask_eventually():
    size = 64
    buf = np.full((size, size, 3), 179.0)
    written = np.zeros((size, size), dtype=bool)
    buf[32, 32] = [200, 150, 120]
    written[32, 32] = True
    db, dm = t._dilate_atlas(buf, written, passes=64)
    assert dm.all()
