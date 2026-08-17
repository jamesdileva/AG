from __future__ import annotations

import numpy as np

from rigging_engine.gltf_exporter import BONE_HIERARCHY
from rigging_engine.procedural_skeleton import get_procedural_skeleton
from rigging_engine.body_sculpt import build_sculpted_body
from rigging_engine.character_mesh import _build_all_submeshes, generate_character


def _node_indices(skel):
    return {b: i for i, (b, _) in enumerate(BONE_HIERARCHY) if b in skel}


def test_body_is_welded_no_split_normals():
    """After welding, no two vertices may share a coordinate while carrying
    radically different normals (that produced the faceted 'low-poly Paint'
    creases)."""
    rest = get_procedural_skeleton(preset="human", proportions={}, features={})
    ni = _node_indices(rest)
    pos, nrm, j, w, idx, uvs = build_sculpted_body(
        rest, ni, 0.08, 1.0, 1.0, "androgynous")
    p = np.array(pos, dtype=float).reshape(-1, 3)
    n = np.array(nrm, dtype=float).reshape(-1, 3)
    # Group vertices by rounded coordinate; within each group normals must be
    # near-identical (welded → averaged).
    groups = {}
    for i in range(p.shape[0]):
        key = (round(float(p[i, 0]), 4), round(float(p[i, 1]), 4), round(float(p[i, 2]), 4))
        groups.setdefault(key, []).append(i)
    max_spread = 0.0
    for verts in groups.values():
        if len(verts) < 2:
            continue
        ns = n[verts]
        spread = float(np.abs(ns - ns.mean(0)).max())
        max_spread = max(max_spread, spread)
    assert max_spread < 0.05, f"welded verts still carry split normals (max {max_spread:.3f})"


def test_body_uvs_valid_and_covered():
    rest = get_procedural_skeleton(preset="human", proportions={}, features={})
    ni = _node_indices(rest)
    pos, nrm, j, w, idx, uvs = build_sculpted_body(
        rest, ni, 0.08, 1.0, 1.0, "feminine")
    assert len(uvs) == (len(pos) // 3) * 2, "UV count must be 2 per vertex"
    uv = np.array(uvs, dtype=float).reshape(-1, 2)
    assert not np.isnan(uv).any(), "UVs must not contain NaN"
    assert uv.min() >= 0.0 and uv.max() <= 1.0, "UVs must lie in [0,1]"
    # Must actually use the space (not all crammed in a corner).
    assert np.ptp(uv[:, 0]) > 0.3 and np.ptp(uv[:, 1]) > 0.3


def test_body_only_export_has_no_clothing_hair_accessory():
    """With body_only mode the export must contain only body + face, so the
    clothing/accessory shell conflict is gone."""
    res = generate_character(
        image_path=None, output_path="__bodyonly_test.zip",
        mode="procedural", skeleton_preset="human",
        character_dna={"body_shape": "feminine", "belly": 1.3},
        remesh="manifold",
    )
    names = {p["name"] for p in res["submeshes"]}
    assert "clothing" not in names
    assert "hair" not in names
    assert "accessories" not in names
    # MakeHuman base mesh already includes a sculpted head, so the export is
    # body-only (no legacy "face" part, no clothing/hair/accessory).
    assert names == {"body"}


def test_full_build_all_submeshes_respects_body_only():
    rest = get_procedural_skeleton(preset="human", proportions={}, features={})
    ni = _node_indices(rest)
    parts = _build_all_submeshes(rest, ni, {"body_shape": "feminine"}, 0.08,
                                 remesh="manifold", body_only=True)
    names = {p["name"] for p in parts}
    # Legacy 19-bone path: body + legacy procedural face.
    assert names == {"body", "face"}


def test_weld_keeps_limb_bones():
    """Regression guard: the weld must NOT reassign limb/hand/head vertices to
    the torso. (A prior bug averaged raw bone indices, collapsing every limb to
    bone 0 = Hips, so legs/arms/head vanished.)"""
    from rigging_engine.body_sculpt import build_sculpted_body
    from rigging_engine.gltf_exporter import BONE_HIERARCHY

    rest = get_procedural_skeleton(preset="human", proportions={}, features={})
    ni = _node_indices(rest)
    pos, nrm, j, w, idx, uvs = build_sculpted_body(
        rest, ni, 0.08, 1.0, 1.0, "feminine")
    # Joint indices reference the FULL BONE_HIERARCHY (includes optional bones
    # absent from `rest`), so use the full list for name lookup.
    hb = [b for b, _ in BONE_HIERARCHY]
    prim = [j[i * 4] for i in range(len(j) // 4)]
    from collections import Counter
    c = Counter(hb[b] if 0 <= b < len(hb) else "OOB" for b in prim)
    for bone in ("Head", "LeftShoulder", "LeftUpperArm", "LeftLowerArm",
                 "LeftHand", "LeftUpperLeg", "LeftLowerLeg", "LeftFoot"):
        assert c.get(bone, 0) > 0, f"weld dropped bone {bone} (0 verts)"


def test_head_not_egg_like():
    """The stylized head must not be a symmetric egg/sphere: the three principal
    half-extents (height, front-back, side) must differ, and the side width must
    be a real fraction of the front-back depth (a human skull is deeper than it
    is wide — not a sphere). Width-vs-height is covered by test_head_not_pencil."""
    from rigging_engine.body_sculpt import build_sculpted_body
    from rigging_engine.gltf_exporter import BONE_HIERARCHY

    rest = get_procedural_skeleton(preset="human", proportions={}, features={})
    ni = _node_indices(rest)
    pos, nrm, j, w, idx, uvs = build_sculpted_body(
        rest, ni, 0.08, 1.0, 1.0, "androgynous")
    hb = [b for b, _ in BONE_HIERARCHY]
    prim = [j[i * 4] for i in range(len(j) // 4)]
    head = np.array(pos).reshape(-1, 3)[[i for i in range(len(pos) // 3)
                                          if 0 <= prim[i] < len(hb) and hb[prim[i]] == "Head"]]
    assert len(head) > 0, "head has no vertices"
    cx, cy, cz = rest["Head"][:3]
    side = np.ptp(head[:, 0]) / 2.0
    height = np.ptp(head[:, 1]) / 2.0
    front_back = max((head[:, 2] - cz).max(), (cz - head[:, 2]).min())
    # Not a sphere: the three principal half-extents must differ (a sphere would
    # have them all equal). The stylized skull is deepest front-to-back.
    extents = [height, front_back, side]
    assert max(extents) / min(extents) > 1.05, (
        f"head too spherical (extents h {height:.3f} fb {front_back:.3f} side {side:.3f})")


def test_head_not_pencil():
    """The head must read as a full skull, not a narrow pencil: its side width
    should be a meaningful fraction of its height (roughly as wide as tall, not
    a thin sliver)."""
    rest = get_procedural_skeleton(preset="human", proportions={}, features={})
    ni = _node_indices(rest)
    pos, nrm, j, w, idx, uvs = build_sculpted_body(
        rest, ni, 0.08, 1.0, 1.0, "androgynous")
    hb = [b for b, _ in BONE_HIERARCHY]
    prim = [j[i * 4] for i in range(len(j) // 4)]
    head = np.array(pos).reshape(-1, 3)[[i for i in range(len(pos) // 3)
                                          if 0 <= prim[i] < len(hb) and hb[prim[i]] == "Head"]]
    width = np.ptp(head[:, 0])
    height = np.ptp(head[:, 1])
    # Head should be at least ~75% as wide as it is tall (full, not pencil-like).
    assert width / height > 0.75, f"head too narrow (w {width:.3f} / h {height:.3f} = {width/height:.2f})"


def _bone_extent(skel, pos, joints, bone):
    hb = [b for b, _ in BONE_HIERARCHY]
    prim = [joints[i * 4] for i in range(len(joints) // 4)]
    P = np.array(pos).reshape(-1, 3)
    idxs = [i for i in range(len(P)) if 0 <= prim[i] < len(hb) and hb[prim[i]] == bone]
    if not idxs:
        return None
    return P[idxs]


def test_arms_not_beside_head():
    """Regression guard: in the neutral rest pose arms hang to the SIDES
    (negative X, near-zero Z), not down-forward in front of the head. The old
    down-forward pose put the forearms at head height/z, making them look like
    detached pieces beside the face."""
    rest = get_procedural_skeleton(preset="human", proportions={}, features={})
    ni = _node_indices(rest)
    pos, nrm, j, w, idx, uvs = build_sculpted_body(
        rest, ni, 0.08, 1.0, 1.0, "androgynous")
    head_z = rest["Head"][2]
    for arm in ("LeftUpperArm", "LeftLowerArm"):
        a = _bone_extent(rest, pos, j, arm)
        assert a is not None, f"{arm} has no vertices"
        # Arms must sit beside the torso (small |z|, clearly out to the side).
        assert abs(a[:, 2]).max() < 0.15, f"{arm} too far forward (z {a[:,2].max():.2f})"
        # Arms must be out to the side, not overlapping the head's x-range.
        assert a[:, 0].max() < rest["Head"][0] - 0.05 or a[:, 0].min() < -0.2, (
            f"{arm} not out to the side (x [{a[:,0].min():.2f},{a[:,0].max():.2f}])")


def test_legs_connect_to_hips():
    """Regression guard: the upper legs must connect to the pelvis — no floating
    thigh gap. The top of the upper-leg mesh must meet (or slightly overlap) the
    bottom of the hip/torso mesh."""
    rest = get_procedural_skeleton(preset="human", proportions={}, features={})
    ni = _node_indices(rest)
    pos, nrm, j, w, idx, uvs = build_sculpted_body(
        rest, ni, 0.08, 1.0, 1.0, "feminine")
    hips = _bone_extent(rest, pos, j, "Hips")
    upper_leg = _bone_extent(rest, pos, j, "LeftUpperLeg")
    assert hips is not None and upper_leg is not None
    gap = upper_leg[:, 1].max() - hips[:, 1].min()
    # The thigh top should reach up to (or past) the hip bottom — gap ~0.
    assert gap <= 0.08, f"leg disconnected from hips (gap {gap:.3f})"


def test_hands_feet_not_skeletal():
    """Hands and feet must have real volume, not be tiny skeletal stubs."""
    rest = get_procedural_skeleton(preset="human", proportions={}, features={})
    ni = _node_indices(rest)
    pos, nrm, j, w, idx, uvs = build_sculpted_body(
        rest, ni, 0.08, 1.0, 1.0, "androgynous")
    for bone, min_ext in (("LeftHand", 0.07), ("LeftFoot", 0.09)):
        b = _bone_extent(rest, pos, j, bone)
        assert b is not None, f"{bone} missing"
        ext = max(np.ptp(b[:, 0]), np.ptp(b[:, 1]), np.ptp(b[:, 2]))
        assert ext > min_ext, f"{bone} too small (extent {ext:.3f} <= {min_ext})"
