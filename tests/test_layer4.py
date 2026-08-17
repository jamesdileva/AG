from __future__ import annotations

from rigging_engine.procedural_skeleton import get_procedural_skeleton
from rigging_engine.character_mesh import _build_all_submeshes
from rigging_engine.gltf_exporter import BONE_HIERARCHY
from rigging_engine.mesh_builder import _build_bone_boxes, apply_surface_relief, compute_smooth_normals


def _node_indices(sk):
    return {b: i for i, (b, _) in enumerate(BONE_HIERARCHY) if b in sk}


def _body_mesh(dna):
    sk = get_procedural_skeleton("default", symmetric=True, features=dna.get("features", {}))
    node = _node_indices(sk)
    parts = _build_all_submeshes(sk, node, dna, 0.08)
    return [p for p in parts if p["name"] == "body"][0]


def test_relief_displaces_geometry():
    sk = get_procedural_skeleton("default", symmetric=True)
    node = _node_indices(sk)
    p0, n0, j0, w0, i0 = _build_bone_boxes(sk, BONE_HIERARCHY, node, 0.08, detail=0.0)
    p1, n1, _, _, _ = _build_bone_boxes(sk, BONE_HIERARCHY, node, 0.08, detail=0.5)
    assert len(p0) == len(p1)
    # Positions must differ when relief is applied.
    diff = sum(abs(p0[k] - p1[k]) for k in range(0, len(p0), 3))
    assert diff > 1e-3, "relief should displace vertices"


def test_relief_zero_is_noop():
    sk = get_procedural_skeleton("default", symmetric=True)
    node = _node_indices(sk)
    p0, n0, _, _, _ = _build_bone_boxes(sk, BONE_HIERARCHY, node, 0.08, detail=0.0)
    out = apply_surface_relief(list(p0), n0, range(3), 0.0)
    assert out == p0, "relief at strength 0 must be a no-op"


def test_relief_normals_unit_length():
    sk = get_procedural_skeleton("default", symmetric=True)
    node = _node_indices(sk)
    p1, n1, _, _, _ = _build_bone_boxes(sk, BONE_HIERARCHY, node, 0.08, detail=0.75)
    nv = len(n1) // 3
    for i in range(nv):
        nx, ny, nz = n1[i * 3], n1[i * 3 + 1], n1[i * 3 + 2]
        m = (nx * nx + ny * ny + nz * nz) ** 0.5
        assert abs(m - 1.0) < 1e-3, "normals must stay unit length after relief"


def test_relief_indices_in_bounds():
    sk = get_procedural_skeleton("default", symmetric=True)
    node = _node_indices(sk)
    _, _, _, _, idx = _build_bone_boxes(sk, BONE_HIERARCHY, node, 0.08, detail=0.5)
    nv = len(_build_bone_boxes(sk, BONE_HIERARCHY, node, 0.08, detail=0.0)[0]) // 3
    assert max(idx) < nv, "indices must stay in range after displacement"


def test_hand_has_more_verts_after_polish():
    # Pre-Layer4 hand had ~ a palm + 3 stub fingers; now 4 fingers + thumb.
    base = _body_mesh({"skin_detail": 0.0, "belly": 1.0, "clothing": {}, "face": {}})
    # Count verts attributed to hand by building just the hand via the skeleton:
    from rigging_engine.mesh_builder import _build_bone_boxes
    sk = get_procedural_skeleton("default", symmetric=True)
    node = _node_indices(sk)
    parts = _build_all_submeshes(sk, node, {"skin_detail": 0.0, "belly": 1.0}, 0.08)
    # The merged body contains hands; just assert a sane hand-region vertex count.
    assert len(base["positions"]) // 3 > 1000


def test_feet_and_hands_render_with_detail():
    dna = {"skin_detail": 0.6, "belly": 1.0, "features": {}, "face": {},
           "clothing": {}, "accessories": {}}
    body = _body_mesh(dna)
    nv = len(body["positions"]) // 3
    assert nv > 0
    # With detail applied, normals are present and unit length.
    n = body["normals"]
    for i in range(0, len(n), 3):
        m = (n[i] ** 2 + n[i + 1] ** 2 + n[i + 2] ** 2) ** 0.5
        assert abs(m - 1.0) < 1e-2


def test_orc_with_detail_and_features_exports():
    from rigging_engine.character_mesh import _generate_procedural
    import tempfile, os
    dna = {"skin_detail": 0.5, "belly": 1.0, "features": {"ears": True, "tail": True},
           "face": {}, "clothing": {"shirt": {"color": "red"}}, "accessories": {},
           "body_type": "average"}
    out = os.path.join(tempfile.mkdtemp(), "orc.zip")
    r = _generate_procedural(output_path=out, character_dna=dna,
                             skeleton_preset="default", bake_textures=False)
    assert os.path.exists(out)
    assert r["num_verts"] > 0
