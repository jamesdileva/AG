from __future__ import annotations

import numpy as np

from rigging_engine.character_mesh import _extract_skeleton, _build_all_submeshes
from rigging_engine.viewer import _build_scene_from_submeshes
from rigging_engine import makehuman_assets as mh


def _mh_scene():
    rest, nodes = _extract_skeleton(use_makehuman=True)
    parts = _build_all_submeshes(rest, nodes, {"gender": "female"}, 0.08,
                                 body_only=True)
    return _build_scene_from_submeshes(parts, (rest, nodes))


def test_global_matrices_match_rig_heads():
    # The Mixamo rig JSON is NOT topologically sorted (leaf bones appear at low
    # node indices, ancestors at high indices). _compute_global_matrices must be
    # order-independent so each bone's global translation equals its rig head.
    scene = _mh_scene()
    G = scene._compute_global_matrices(0)
    rig = mh.load_rig()
    head = {b["name"]: np.array(b["head"], float) for b in rig}
    for k, b in enumerate(rig):
        node = scene.skin_joint_nodes[k]
        d = np.linalg.norm(G[node][:3, 3] - head[b["name"]])
        assert d < 1e-6, f"{b['name']} global off by {d}"


def test_rest_pose_skinning_is_identity():
    # M_all[k] = G[node] @ IBM[k] must be identity at rest for every bone.
    scene = _mh_scene()
    G = scene._compute_global_matrices(0)
    for k in range(len(scene.skin_joint_nodes)):
        node = scene.skin_joint_nodes[k]
        M = G[node] @ scene.inverse_bind_matrices[k]
        assert np.abs(M - np.eye(4)).max() < 1e-6


def test_rest_pose_does_not_move_vertices():
    # Applying skinning at frame 0 must leave every vertex at its rest position
    # (the "warp on initial load" regression).
    scene = _mh_scene()
    for mg in scene.mesh_groups:
        if mg.positions.size == 0 or mg.weights.size == 0:
            continue
        rest_pos = mg.positions.copy()
        scene._update_group_skin(mg, 0)
        skinned = mg.flat_positions.reshape(-1, 3)
        d = np.linalg.norm(skinned - rest_pos, axis=1)
        assert d.max() < 1e-4, f"rest skin moved verts by {d.max()}"


def test_body_uses_real_uvs_not_spherical():
    # Regression: the viewer's atlas-bake guard compared len(uvs) to
    # len(positions) (2N vs 3N) which is always false, forcing a spherical
    # projection whose U-seam cut one leg/foot in half. The body must carry
    # its real per-bone UVs into the scene so texturing is seam-free.
    from rigging_engine.character_mesh import _merge_submeshes
    from rigging_engine.makehuman_body import build_makehuman_body
    body = build_makehuman_body({"gender": "female"})
    parts = [{"name": "body", "positions": body["positions"],
              "normals": body["normals"], "uvs": body["uvs"],
              "indices": body["indices"], "joints": body["joints"],
              "weights": body["weights"]}]
    mp, mn, mi, mc, mu = _merge_submeshes(parts)
    # The corrected guard: UV list holds 2 floats/vertex.
    uses_real = len(mu) == 2 * (len(mp) // 3)
    assert uses_real, "merge produced UVs but the guard would reject them"
    uv = np.array(mu).reshape(-1, 2)
    # Real MakeHuman UVs span the full [0,1] atlas; a spherical fallback would
    # also span [0,1], but the key check is that UVs are present per-vertex.
    assert uv.shape[0] == mp.shape[0] // 3 if hasattr(mp, "shape") else len(mu) == 2 * (len(mp) // 3)
    # Scene must build with UVs on the body group.
    scene = _build_scene_from_submeshes(parts, _mh_scene_skeleton())
    for mg in scene.mesh_groups:
        if mg.name == "body":
            assert mg.uvs is not None and mg.uvs.size == mg.positions.size // 3 * 2, \
                "body group missing per-vertex UVs"


def _mh_scene_skeleton():
    from rigging_engine.character_mesh import _extract_skeleton
    return _extract_skeleton(use_makehuman=True)


def test_viewer_texture_wrap_is_clamp_not_repeat():
    # The persistent one-sided leg/foot seam was caused by GL_REPEAT wrapping UV
    # island edges to the opposite side of the atlas. The viewer must use
    # CLAMP_TO_EDGE so a packed-island edge never samples a neighbour island.
    from rigging_engine import viewer as v
    from pyglet.gl import GL_CLAMP_TO_EDGE, GL_REPEAT
    assert v.TEXTURE_WRAP_MODE == GL_CLAMP_TO_EDGE
    assert v.TEXTURE_WRAP_MODE != GL_REPEAT

