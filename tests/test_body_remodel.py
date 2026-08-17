from __future__ import annotations
import math
import numpy as np

from rigging_engine.gltf_exporter import BONE_HIERARCHY
from tests.test_clothing_mesh import _sample_skeleton
from rigging_engine import mesh_builder as mb
from rigging_engine import clothing_mesh as cm
from rigging_engine import accessory_mesh as am
from rigging_engine.character_mesh import _extract_skeleton, _thickness_for_body_type


def _node_indices(skel):
    return {b: i for i, (b, _) in enumerate(BONE_HIERARCHY) if b in skel}


_BODY_MULT = {"Hips": 3.0, "Spine": 1.6, "Chest": 2.2, "Neck": 4.0}
_JOINT_MULT = {"Hips": 2.5}


def _body_joint_radius(bone, skel):
    children: dict[str, list[str]] = {}
    parents: dict[str, str] = {}
    for c, p in BONE_HIERARCHY:
        if p:
            children.setdefault(p, []).append(c)
            parents[c] = p

    def radius_for(b, ch, base):
        if b in _BODY_MULT:
            return base * _BODY_MULT[b]
        if "Shoulder" in b:
            return base * 0.9
        if "UpperArm" in b:
            return base * 0.85
        if "LowerArm" in b:
            return base * 0.75
        if "UpperLeg" in b:
            return base * 0.9
        if "LowerLeg" in b:
            return base * 0.8
        return base * 0.5

    r = 0.0
    if bone in parents and parents[bone] in skel:
        pp = skel[parents[bone]]
        pos = skel[bone]
        bl = math.dist(pp, pos)
        r = max(r, radius_for(parents[bone], bone, bl * 0.08 * 0.5))
    for ch in children.get(bone, []):
        if ch in skel:
            cp = skel[ch]
            pos = skel[bone]
            bl = math.dist(pos, cp)
            r = max(r, radius_for(bone, ch, bl * 0.08 * 0.5))
    m = _JOINT_MULT.get(bone, 1.6)
    return r * m


def _ptp_volume(positions):
    p = np.array(positions).reshape(-1, 3)
    if len(p) == 0:
        return 0.0
    return float(np.ptp(p[:, 0]) * np.ptp(p[:, 1]) * np.ptp(p[:, 2]))


def test_body_type_changes_volume():
    skel = _sample_skeleton()
    ni = _node_indices(skel)
    p_avg, *_ = mb._build_bone_boxes(skel, BONE_HIERARCHY, ni,
                                     _thickness_for_body_type("average", 0.08))
    p_heavy, *_ = mb._build_bone_boxes(skel, BONE_HIERARCHY, ni,
                                      _thickness_for_body_type("heavy", 0.08))
    p_slim, *_ = mb._build_bone_boxes(skel, BONE_HIERARCHY, ni,
                                     _thickness_for_body_type("slim", 0.08))
    v_avg = _ptp_volume(p_avg)
    v_heavy = _ptp_volume(p_heavy)
    v_slim = _ptp_volume(p_slim)
    assert v_heavy > v_avg > v_slim


def test_clothing_covers_body_joints():
    skel = _sample_skeleton()
    ni = _node_indices(skel)
    dna = {"clothing": {"shirt": {"color": "white"}, "pants": {"color": "blue"},
                        "shoes": {"color": "brown"}}}
    meshes = cm.build_clothing_meshes(skel, BONE_HIERARCHY, ni, dna, 0.08)
    assert meshes
    for m in meshes:
        p = np.array(m["positions"]).reshape(-1, 3)
        cen = p.mean(0)
        best = min(skel, key=lambda k: math.dist(cen, skel[k]))
        cloth_r = float(np.linalg.norm(p - cen, axis=1).max())
        body_jr = _body_joint_radius(best, skel)
        assert cloth_r >= body_jr, f"{m['name']} near {best}: {cloth_r} < {body_jr}"


def test_accessory_scales_with_thickness():
    skel = _sample_skeleton()
    ni = _node_indices(skel)
    dna = {"accessories": {"backpack": True}}
    a1 = am.build_accessory_meshes(skel, BONE_HIERARCHY, ni, dna, 0.08)
    a2 = am.build_accessory_meshes(skel, BONE_HIERARCHY, ni, dna, 0.16)
    v1 = _ptp_volume([v for m in a1 for v in m["positions"]])
    v2 = _ptp_volume([v for m in a2 for v in m["positions"]])
    assert v2 > v1


def test_body_has_smooth_normals():
    skel = _sample_skeleton()
    ni = _node_indices(skel)
    p, n, j, w, idx = mb._build_bone_boxes(skel, BONE_HIERARCHY, ni, 0.08)
    assert len(n) == len(p)
    # normals are not the flat per-face default everywhere (some vary)
    norms = np.array(n).reshape(-1, 3)
    # distinct normalized directions exist
    uniq = set(tuple(round(x, 3) for x in v) for v in norms)
    assert len(uniq) > 8
    # each normal is unit length
    lengths = np.linalg.norm(norms, axis=1)
    assert np.allclose(lengths, 1.0, atol=1e-6)


def test_body_mesh_index_in_bounds():
    skel = _sample_skeleton()
    ni = _node_indices(skel)
    p, n, j, w, idx = mb._build_bone_boxes(skel, BONE_HIERARCHY, ni, 0.08)
    nv = len(p) // 3
    assert all(0 <= i < nv for i in idx)


def test_head_not_encased_by_neck():
    """Head sphere must stay clearly wider than the neck tube for every body
    type, otherwise a heavy body's thick neck/upper-chest swallows the head."""
    from rigging_engine.character_mesh import _extract_skeleton
    for bt, tr in [("slim", 0.06), ("average", 0.08), ("muscular", 0.10), ("heavy", 0.12)]:
        skel = _extract_skeleton(None, {"body_type": bt}, "default", use_makehuman=False)[0]
        nd = math.dist(skel["Head"], skel["Neck"])
        head_r = mb.head_radius(nd, tr)
        neck_r = mb.radii_for("Neck", tr)[1]
        assert head_r >= neck_r * 1.35, f"{bt}: head {head_r:.3f} < 1.35*neck {neck_r:.3f}"
        # Head must not be dwarfed by the chest (torso) either; allow the head
        # to be a bit narrower than the chest mass but never swallowed by it.
        chest_r = mb.radii_for("Chest", tr)[0]
        assert head_r >= chest_r * 0.7, f"{bt}: head {head_r:.3f} < 0.7*chest {chest_r:.3f}"


def test_female_male_differ():
    """Feminine body should be curvier (wide hips, bust mass, narrow shoulders)
    than masculine, confirming the female/male Shape differentiation works."""
    from rigging_engine.gltf_exporter import BONE_HIERARCHY
    idx = {b: i for i, (b, _) in enumerate(BONE_HIERARCHY)}
    tr = _thickness_for_body_type("average", 0.08)

    def build(shape):
        skel = _extract_skeleton(None, {"body_type": "average", "body_shape": shape}, "default", use_makehuman=False)[0]
        p, n, j, w, ii = mb._build_bone_boxes(
            skel, BONE_HIERARCHY, idx, tr, body_shape=shape)
        return skel, p, j

    fem_skel, fem_p, fem_j = build("feminine")
    masc_skel, masc_p, masc_j = build("masculine")
    andro_skel, andro_p, andro_j = build("androgynous")

    fem_bj = np.array(fem_j).reshape(-1, 4)
    masc_bj = np.array(masc_j).reshape(-1, 4)
    andro_bj = np.array(andro_j).reshape(-1, 4)

    # Feminine hips radius (cylinder radius at the hips joint) is wider than masculine.
    def hip_radius(skel, bj):
        hip = skel["Hips"]
        chest = skel["Chest"]
        bl = math.dist(hip, chest)
        # radii_for returns (x, y) for Hips (wide-z first); use max extent.
        r = mb.radii_for("Hips", tr, body_shape="feminine" if bj is fem_bj else (
            "masculine" if bj is masc_bj else "androgynous"))
        return max(r)

    assert hip_radius(fem_skel, fem_bj) > hip_radius(masc_skel, masc_bj), \
        "feminine hips should be wider than masculine"

    # Feminine Chest carries extra bust mass (more verts on the Chest bone)
    # that androgynous/masculine do not have.
    fem_chest = int((fem_bj[:, 0] == idx["Chest"]).sum())
    andro_chest = int((andro_bj[:, 0] == idx["Chest"]).sum())
    masc_chest = int((masc_bj[:, 0] == idx["Chest"]).sum())
    assert fem_chest > andro_chest, "feminine should have bust mass on Chest"
    assert fem_chest > masc_chest, "feminine bust should exceed masculine"
    assert andro_chest == masc_chest, "androgynous/masculine should have no bust lobes"

    # Feminine shoulder deltoid radius is narrower than masculine — the
    # skeleton positions are shared, so the sex difference shows in the
    # limb radius (radii_for), which the mesh builder applies to the mass.
    fem_sh = mb.radii_for("LeftShoulder", tr, body_shape="feminine")[0]
    masc_sh = mb.radii_for("LeftShoulder", tr, body_shape="masculine")[0]
    assert fem_sh < masc_sh, "feminine shoulders should be narrower than masculine"


def test_body_silhouette():
    """The sculpted lofted body must read as a real human silhouette:
    feminine = hourglass (waist < chest & hips); masculine = V-taper
    (shoulders > hips); head clearly smaller than the torso height."""
    from rigging_engine.body_sculpt import build_sculpted_body
    from rigging_engine.character_mesh import _extract_skeleton

    def build(shape):
        skel = _extract_skeleton(None, {"body_type": "average", "body_shape": shape}, "default", use_makehuman=False)[0]
        ni = _node_indices(skel)
        p, n, j, w, ii, _uvs = build_sculpted_body(
            skel, ni, thickness_ratio=0.08, belly=1.0, girth=1.0, body_shape=shape)
        return skel, np.array(p).reshape(-1, 3)

    fem_skel, fem = build("feminine")
    masc_skel, masc = build("masculine")

    def widths(p, yc, dy):
        # Restrict to the central torso column (|x| < 0.30) so arm/leg geometry
        # is excluded from the silhouette width measurement.
        mask = (p[:, 1] > yc - dy) & (p[:, 1] < yc + dy) & (np.abs(p[:, 0]) < 0.30)
        if not mask.any():
            return 0.0, 0.0
        return p[mask, 0].max() - p[mask, 0].min(), p[mask, 2].max() - p[mask, 2].min()

    # Waist vs hips/chest for feminine (hourglass).
    waist_w, _ = widths(fem, (fem_skel["Spine"][1] + fem_skel["Chest"][1]) / 2, 0.04)
    hip_w, _ = widths(fem, fem_skel["Hips"][1], 0.05)
    chest_w, _ = widths(fem, fem_skel["Chest"][1], 0.04)
    assert waist_w < hip_w, f"feminine waist {waist_w:.3f} should be < hips {hip_w:.3f}"
    assert waist_w < chest_w, f"feminine waist {waist_w:.3f} should be < chest {chest_w:.3f}"

    # Masculine V-taper: shoulders wider than hips.
    masc_sh_w, _ = widths(masc, masc_skel["Chest"][1], 0.06)
    masc_hip_w, _ = widths(masc, masc_skel["Hips"][1], 0.05)
    assert masc_sh_w > masc_hip_w, \
        f"masculine shoulders {masc_sh_w:.3f} should exceed hips {masc_hip_w:.3f}"

    # Head clearly smaller than total body height.
    from rigging_engine.mesh_builder import head_radius
    nd = math.dist(fem_skel["Head"], fem_skel["Neck"])
    hr = head_radius(nd, 0.08)
    height = fem[:, 1].max() - fem[:, 1].min()
    assert (2 * hr) / height < 1.0, "head should be smaller than full body height"
    assert (2 * hr) / height > 0.10, "head should still be a visible head"
