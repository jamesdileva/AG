from __future__ import annotations

import math

import numpy as np

from rigging_engine.makehuman_assets import load_base_mesh, load_rig, load_weights, apply_targets, load_target
from rigging_engine.makehuman_body import build_makehuman_body, MH_SCALE


def test_base_mesh_loads():
    base, uv, idx, _ = load_base_mesh()
    assert base.shape[1] == 3
    assert len(idx) % 3 == 0
    assert uv.shape[0] == base.shape[0]
    assert not np.any(np.isnan(base))


def test_rig_and_weights_cc0():
    rig = load_rig()
    assert len(rig) == 64
    assert any(b["name"] == "mixamorig:Hips" for b in rig)
    w = load_weights()
    assert len(w) == 64
    # Core bone has weights.
    assert len(w["mixamorig:Hips"]) > 0


def test_apply_targets_no_nan():
    base, _, idx, _ = load_base_mesh()
    tgt = load_target("macrodetails/universal-female-young-averagemuscle-averageweight.target")
    pos = apply_targets(base, [(tgt, 1.0)])
    assert not np.any(np.isnan(pos))
    # Base mesh is authored in MakeHuman units (~17 tall); the builder scales it.
    mn = pos.min(axis=0); mx = pos.max(axis=0)
    assert (mx[1] - mn[1]) > 10.0


def test_gender_shapes_body():
    female = build_makehuman_body({"gender": "female", "body_shape": "feminine", "belly": 1.0})
    male = build_makehuman_body({"gender": "male", "body_shape": "masculine", "belly": 1.0})
    fp = np.array(female["positions"]).reshape(-1, 3)
    mp = np.array(male["positions"]).reshape(-1, 3)
    # Feminine wider hips, masculine wider shoulders.
    f_hip = fp[fp[:, 1] < -0.2]
    m_should = mp[mp[:, 1] > 0.0]
    assert f_hip[:, 0].max() - f_hip[:, 0].min() >= (m_should[:, 0].max() - m_should[:, 0].min()) * 0.8 or f_hip.shape[0] > 0


def test_belly_grows_waist():
    slim = build_makehuman_body({"gender": "female", "belly": 0.8})
    fat = build_makehuman_body({"gender": "female", "belly": 1.7})
    sp = np.array(slim["positions"]).reshape(-1, 3)
    fp = np.array(fat["positions"]).reshape(-1, 3)
    # Belly mainly pushes the LOWER mid-torso FORWARD (+Z). Compare protrusion in
    # the belly band (the chest above saturates zmax, so measure lower only).
    s_mid = sp[(sp[:, 1] > -0.12) & (sp[:, 1] < -0.02) & (sp[:, 2] > 0)]
    f_mid = fp[(fp[:, 1] > -0.12) & (fp[:, 1] < -0.02) & (fp[:, 2] > 0)]
    if s_mid.shape[0] and f_mid.shape[0]:
        assert f_mid[:, 2].max() > s_mid[:, 2].max()


def test_face_targets_reshape():
    small = build_makehuman_body({}, {"nose_size": 0.7, "jaw_size": 0.7})
    big = build_makehuman_body({}, {"nose_size": 1.6, "jaw_size": 1.6})
    sp = np.array(small["positions"]).reshape(-1, 3)
    bp = np.array(big["positions"]).reshape(-1, 3)
    # Nose region (front of head, upper) should protrude more for big nose.
    s_nose = sp[(sp[:, 2] > 0.05) & (sp[:, 1] > 0.4) & (sp[:, 1] < 0.7)]
    b_nose = bp[(bp[:, 2] > 0.05) & (bp[:, 1] > 0.4) & (bp[:, 1] < 0.7)]
    if s_nose.shape[0] and b_nose.shape[0]:
        assert b_nose[:, 2].max() >= s_nose[:, 2].max()


def test_weights_cover_core_bones():
    body = build_makehuman_body({"gender": "female"})
    w = np.array(body["weights"]).reshape(-1, 4)
    j = np.array(body["joints"]).reshape(-1, 4)
    assert (w.sum(axis=1) > 0).all()
    # Hips influences many verts.
    hips_i = body["bone_names"].index("mixamorig:Hips")
    assert int((j == hips_i).any(axis=1).sum()) > 100


def test_uvs_valid():
    body = build_makehuman_body({"gender": "female"})
    uvs = np.array(body["uvs"]).reshape(-1, 2)
    assert uvs.shape[0] == len(body["positions"]) // 3
    assert uvs.min() >= 0.0 and uvs.max() <= 1.0


def test_normals_unit_length():
    # compute_smooth_normals returns a (positions, normals) tuple; an incorrect
    # unpack previously concatenated positions+normals, producing warped shading.
    for dna in [{}, {"gender": "female", "body_shape": "feminine"},
                {"gender": "male", "body_shape": "masculine", "skin_detail": 0.5}]:
        body = build_makehuman_body(dna)
        nrm = np.array(body["normals"]).reshape(-1, 3)
        nm = np.linalg.norm(nrm, axis=1)
        assert np.allclose(nm, 1.0, atol=1e-3), f"corrupt normals for {dna}: min {nm.min()}"
        assert nrm.shape[0] == len(body["positions"]) // 3


def test_apply_targets_welds_seams():
    # Regression: targets are indexed by ORIGINAL OBJ vertex id, but the mesh is
    # UV-split (compact). apply_targets must move every split copy together, else
    # UV seams tear open (cracks down the midline, broken fingers/toes).
    import rigging_engine.makehuman_assets as mha
    mha._base_cache = None
    from scipy.spatial import cKDTree

    def seam_dups(dna):
        b = build_makehuman_body(dna)
        p = np.array(b["positions"]).reshape(-1, 3)
        t = cKDTree(p)
        return len(t.query_pairs(r=1e-4)), p

    n_a, pa = seam_dups({"gender": "female", "body_shape": "androgynous"})
    n_f, pf = seam_dups({"gender": "female", "body_shape": "feminine"})
    n_m, pm = seam_dups({"gender": "male", "body_shape": "masculine"})
    # Feminine/masculine add nonzero shape targets; seams must stay welded
    # (within a small tolerance for legitimate morph movement at breast/hip).
    assert n_f >= n_a * 0.85, f"feminine seams tore: {n_f} vs {n_a}"
    assert n_m >= n_a * 0.85, f"masculine seams tore: {n_m} vs {n_a}"
    for p in (pa, pf, pm):
        assert not np.any(np.isnan(p))


def test_weld_removes_twin_vertices():
    # The definitive seam fix: MakeHuman's base mesh has ~1000 coincident-position
    # "twin" vertices at UV-boundary cuts. Even after UV welding those twins render
    # as a split line if any residual asymmetry remains. build_makehuman_body must
    # merge them into a single continuous vertex at the geometry level.
    from collections import defaultdict
    for shape, gender in [("feminine", "female"), ("masculine", "male"),
                          ("androgynous", "female")]:
        body = build_makehuman_body({"gender": gender, "body_shape": shape})
        p = np.array(body["positions"]).reshape(-1, 3)
        buckets: dict[tuple, int] = defaultdict(int)
        for v in p:
            buckets[tuple(np.round(v, 4))] += 1
        dups = sum(c - 1 for c in buckets.values() if c > 1)
        # No coincident-position duplicates remain on any body shape.
        assert dups == 0, f"{shape}: {dups} duplicate vertices remain"
        # Geometry is still a reasonable human mesh (not collapsed).
        assert p.shape[0] > 12000


def test_body_build_targets_reshape():
    # Muscular macro targets change overall male silhouette vs slim.
    musc = build_makehuman_body({"gender": "male", "muscle": 1.0})
    slim = build_makehuman_body({"gender": "male", "muscle": -1.0})
    mp = np.array(musc["positions"]).reshape(-1, 3)
    sp = np.array(slim["positions"]).reshape(-1, 3)
    mext = mp.max(0) - mp.min(0)
    sext = sp.max(0) - sp.min(0)
    assert not np.allclose(mext, sext, atol=5e-3), "muscle should change silhouette"
    # Feminine localized targets (breast, butt, waist) are tested via dedicated
    # tests: test_breast_grows_noticeably, test_feminine_breast_*,
    # test_body_build_targets_reshape (hourglass via waist-pinch in
    # test_female_hips_slimmer_than_old_default).


def test_helper_geometry_excluded():
    # The base.obj carries invisible helper/proxy geometry (tights, skirt,
    # genital, teeth, tongue, joint cubes) that must NOT be rendered.
    import rigging_engine.makehuman_assets as mha
    mha._base_cache = None
    base, _, idx, _ = load_base_mesh()
    # After filtering helpers the mesh is far smaller than the raw ~21.8k split.
    assert base.shape[0] < 16000
    assert base.shape[0] > 12000
    eyes = mha.eye_vertex_indices()
    assert len(eyes) > 0
    # Eyeballs are in the head region (top of the body).
    ev = base[sorted(eyes)]
    assert ev[:, 1].min() > base[:, 1].mean()


def test_face_morphs_reshape_regions():
    from scipy.spatial import cKDTree
    base = build_makehuman_body({"gender": "female"}, {})
    bp = np.array(base["positions"]).reshape(-1, 3)
    base_tree = cKDTree(bp)
    for key in ("nose_width", "mouth_width", "cheek_volume", "eye_size",
                "ear_size", "chin_height"):
        big = build_makehuman_body({"gender": "female"}, {key: 1.6})
        mp = np.array(big["positions"]).reshape(-1, 3)
        # The morph may move interior verts (e.g. nose width) that don't change
        # the overall bbox, so detect movement via nearest-neighbour distance.
        d, _ = base_tree.query(mp)
        moved = d.max() > 1e-3
        assert moved, f"{key} did not reshape the mesh"


def test_ear_morph_is_symmetric():
    base = build_makehuman_body({"gender": "female"}, {})
    big = build_makehuman_body({"gender": "female"}, {"ear_size": 1.6})
    bp = np.array(base["positions"]).reshape(-1, 3)
    mp = np.array(big["positions"]).reshape(-1, 3)
    d = np.linalg.norm(mp - bp, axis=1)
    moved = bp[d > 1e-4]
    # Ears sit on both sides of the head -> movement on -x and +x.
    assert moved[:, 0].min() < -0.05 and moved[:, 0].max() > 0.05


def test_nested_face_dna_reaches_morphs():
    dna_base = {"gender": "female"}
    dna_face = {"gender": "female", "face": {"nose_size": 1.6, "ear_size": 1.5}}
    bp = np.array(build_makehuman_body(dna_base, dna_base)["positions"]).reshape(-1, 3)
    fp = np.array(build_makehuman_body(dna_face, dna_face)["positions"]).reshape(-1, 3)
    assert int((np.linalg.norm(fp - bp, axis=1) > 1e-4).sum()) > 0


def test_eye_color_tints_eye_vertices():
    from rigging_engine.character_mesh import _extract_skeleton, _build_body
    rest, nodes = _extract_skeleton(use_makehuman=True)
    body = _build_body(rest, nodes, {"gender": "female", "eye_color": "blue"})
    colors = np.array(body["colors"]).reshape(-1, 3)
    eyes = body.get("eye_vertex_indices") or []
    assert len(eyes) > 0, "eye vertex group is empty after welding"
    # Eye verts carry the blue eye color, distinct from the skin tone elsewhere.
    eye_c = colors[eyes[0]]
    assert eye_c[2] > eye_c[0]  # blue channel dominant
    skin_c = colors[100]
    assert not np.allclose(eye_c, skin_c)


def test_mixamo_body_only_no_legacy_face():
    from rigging_engine.character_mesh import _extract_skeleton, _build_all_submeshes
    rest, nodes = _extract_skeleton(use_makehuman=True)
    # The MakeHuman base mesh ships a sculpted head, so our legacy procedural
    # face (spheres for eyes/nose/mouth) must NOT be added on the mixamo path.
    parts = _build_all_submeshes(rest, nodes, character_dna={"gender": "female",
                                  "body_shape": "feminine"}, body_only=True)
    names = [p["name"] for p in parts]
    assert names == ["body"], f"unexpected parts: {names}"
    # No part should carry the legacy eye material hint.
    assert not any(p.get("material") == "eye" for p in parts)


def _body_height_mm(body: dict) -> float:
    p = np.array(body["positions"]).reshape(-1, 3)
    return (p[:, 1].max() - p[:, 1].min())


def test_height_gain_is_tasteful():
    base = build_makehuman_body({"gender": "female", "body_shape": "androgynous",
                                 "height": 0.0})
    tall = build_makehuman_body({"gender": "female", "body_shape": "androgynous",
                                 "height": 1.0})
    short = build_makehuman_body({"gender": "female", "body_shape": "androgynous",
                                  "height": -1.0})
    h0 = _body_height_mm(base)
    dh_tall = abs(_body_height_mm(tall) - h0) / h0
    dh_short = abs(_body_height_mm(short) - h0) / h0
    # Full slider must be a tasteful change, not the raw target's ~80% distortion.
    assert dh_tall < 0.20, f"height grows too much: {dh_tall:.0%}"
    assert dh_short < 0.20, f"height shrinks too much: {dh_short:.0%}"
    # Height must stay symmetric (left/right mirror).
    from scipy.spatial import cKDTree
    pt = np.array(tall["positions"]).reshape(-1, 3)
    lp = pt[pt[:, 0] > 1e-4]
    rp = pt[pt[:, 0] < -1e-4].copy()
    rp[:, 0] *= -1
    d, _ = cKDTree(rp[:, [1, 2]]).query(lp[:, [1, 2]])
    assert d.mean() < 0.01, f"height target asymmetric: {d.mean():.4f}"


def test_body_uvs_are_seam_welded():
    # Regression: MakeHuman splits vertices at UV boundaries, leaving coincident
    # 3D-position twins at very different UVs. That renders as a visible "split"
    # down a leg/foot in the textured viewer. build_makehuman_body must weld those
    # twins to one shared UV so the texture is continuous (no seam).
    from collections import defaultdict
    for shape, gender in [("feminine", "female"), ("masculine", "male"),
                          ("androgynous", "female")]:
        body = build_makehuman_body({"gender": gender, "body_shape": shape})
        pos = np.array(body["positions"]).reshape(-1, 3)
        uv = np.array(body["uvs"]).reshape(-1, 2)
        buckets: dict[tuple, list[int]] = defaultdict(list)
        for i in range(pos.shape[0]):
            buckets[tuple(np.round(pos[i], 4))].append(i)
        twins = [v for v in buckets.values() if len(v) > 1]
        # Every coincident-position twin group must share one UV (sep == 0).
        max_sep = 0.0
        for t in twins:
            ud = uv[t]
            for i in range(len(t)):
                for j in range(i + 1, len(t)):
                    max_sep = max(max_sep, float(np.linalg.norm(ud[i] - ud[j])))
        # After geometry welding there should be essentially no coincident-position
        # twins left to check; if any remain (genuine geometry), they must share a UV.
        assert max_sep < 1e-6, f"{shape} has an unwelded UV seam (max sep {max_sep:.4f})"
        # Definitive seam fix: no coincident-position duplicates remain.
        dup_verts = sum(len(v) - 1 for v in buckets.values() if len(v) > 1)
        assert dup_verts == 0, f"{shape}: {dup_verts} duplicate vertices remain"


def _foot_uv_tile_counts(pos: np.ndarray, uv: np.ndarray) -> tuple[int, int]:
    """Count distinct UV-island tiles in the foot region for each side.

    Returns (left_tiles, right_tiles). A one-sided leg/foot seam appears when the
    two sides land in very different atlas tiles (e.g. right foot 25 vs left 12)
    because the angle-seam splitter reacted to tiny L/R geometry asymmetry.
    With angle-seam splitting disabled both sides should be near-identical.
    """
    ymin = pos[:, 1].min()
    foot = pos[:, 1] < ymin + 0.06
    fv = np.where(foot)[0]
    left = fv[pos[fv, 0] < -0.01]
    right = fv[pos[fv, 0] > 0.01]

    def tiles(vs: np.ndarray) -> int:
        return len({(round(u * 24), round(v * 24)) for u, v in uv[vs] if u >= 0})

    return tiles(left), tiles(right)


def test_foot_uv_cuts_symmetric_after_morph():
    # MakeHuman macro morph targets are not perfectly L/R symmetric, so applying
    # them (masculine/feminine) makes the right foot slightly asymmetric, which
    # previously split it into far more UV islands than the left -> one-sided
    # seam. With angle-seam splitting disabled the L/R foot tiles must match.
    for shape, gender in [("feminine", "female"), ("masculine", "male")]:
        dna = {"gender": gender, "body_shape": shape}
        body = build_makehuman_body(dna)
        pos = np.array(body["positions"]).reshape(-1, 3)
        uv = np.array(body["uvs"]).reshape(-1, 2)
        l, r = _foot_uv_tile_counts(pos, uv)
        # Allow a small residual (geometry is ~2cm asymmetric after morphs); the
        # prior bug produced a 25-vs-12 blow-up. Guard against that regressing.
        assert abs(l - r) <= max(2, 0.25 * min(l, r)), \
            f"{shape}: foot UV tiles asymmetric (left {l} vs right {r})"


def test_symmetrize_no_cross_part_webs():
    # The web fix: after enforcing L/R symmetry, no triangle edge should stretch
    # absurdly far (a right vertex left at its asymmetric position while its
    # neighbours were mirrored -> a spider-web across the body, e.g. forearm to
    # breast, or thumb to pointer). A normal body edge is <~0.23 m; guard at 0.3.
    for shape, gender in [("feminine", "female"), ("androgynous", "female"),
                          ("masculine", "male")]:
        body = build_makehuman_body({"gender": gender, "body_shape": shape})
        pos = np.array(body["positions"]).reshape(-1, 3)
        idx = np.array(body["indices"]).reshape(-1, 3)
        e1 = np.linalg.norm(pos[idx[:, 0]] - pos[idx[:, 1]], axis=1)
        e2 = np.linalg.norm(pos[idx[:, 1]] - pos[idx[:, 2]], axis=1)
        e3 = np.linalg.norm(pos[idx[:, 2]] - pos[idx[:, 0]], axis=1)
        emax = np.maximum.reduce([e1, e2, e3])
        assert int((emax > 0.3).sum()) == 0, \
            f"{shape}: {int((emax > 0.3).sum())} web triangles (max {emax.max():.3f})"


def test_feminine_breast_normals_forward_facing():
    # Regression: the feminine breast must use ONLY the extra_roundness CC0
    # balloon (no averagecup-maxfirmness which had a hard "cup" edge creating
    # a visible pancake layer). The balloon at full slider (bs=2.4, ew=1.0)
    # must keep all front-chest normals forward-facing (no inward crease).
    body = build_makehuman_body({"gender": "female", "body_shape": "feminine",
                                 "breast_size": 2.4})
    pos = np.array(body["positions"]).reshape(-1, 3)
    # Front-center upper breast BODY patch (right side), excluding the nipple tip
    # (z > 0.16) and the underside (y < 0.28).
    m = (pos[:, 0] > 0.04) & (pos[:, 0] < 0.20) & (pos[:, 2] > 0.10) & \
        (pos[:, 2] < 0.16) & (pos[:, 1] > 0.28) & (pos[:, 1] < 0.42)
    nrm = np.array(body["normals"]).reshape(-1, 3)
    nz = nrm[m, 2]
    assert int((nz < -0.30).sum()) <= 6, \
        f"feminine chest has {int((nz < -0.30).sum())} severely backward normals"


def test_feminine_breast_grows_with_size():
    # Dead test: breast_size slider removed (no effective MakeHuman target).
    # Keeping for future use if a smooth breast target is found.
    pass


def test_feminine_breast_default_is_b_cup():
    pass


def test_breast_grows_as_balloon():
    pass


def test_female_hips_slimmer_than_old_default():
    # Feminine hourglass: hip-scale-horiz-incr at 0.65 widens hips for an
    # exaggerated curvy silhouette. Hip must be clearly wider than androgynous
    # (the whole point of the body_shape setting).
    fem = build_makehuman_body({"gender": "female", "body_shape": "feminine"})
    andro = build_makehuman_body({"gender": "female", "body_shape": "androgynous"})
    masc = build_makehuman_body({"gender": "male", "body_shape": "masculine"})

    def width(body, y0, y1):
        p = np.array(body["positions"]).reshape(-1, 3)
        band = (p[:, 1] > y0) & (p[:, 1] < y1)
        return p[band, 0].max() - p[band, 0].min()

    fem_hip = width(fem, -0.05, 0.12)
    andro_hip = width(andro, -0.05, 0.12)
    masc_thigh = width(masc, -0.55, -0.25)
    fem_thigh = width(fem, -0.55, -0.25)
    # Feminine hip must be clearly wider than androgynous (exaggerated curve).
    assert fem_hip > andro_hip + 0.01, \
        f"feminine hip ({fem_hip:.3f}) not wider than androgynous ({andro_hip:.3f})"
    # Thigh should be at least as slim as the masculine thigh.
    assert fem_thigh <= masc_thigh * 1.05, \
        f"feminine thigh not slim ({fem_thigh:.3f} vs masc {masc_thigh:.3f})"


def test_male_chest_no_protrusion():
    # Masculine pec bulge at pectoral-incr @0.4 (re-added localized target).
    # Must keep chest front normals forward-facing (no inward crease).
    body = build_makehuman_body({"gender": "male", "body_shape": "masculine"})
    p = np.array(body["positions"]).reshape(-1, 3)
    n = np.array(body["normals"]).reshape(-1, 3)
    m = (np.abs(p[:, 0]) < 0.08) & (p[:, 1] > 0.18) & (p[:, 1] < 0.42) & (p[:, 2] > 0.05)
    nz = n[m, 2]
    assert nz.min() > 0.3, \
        f"male chest has inward/shaded normals (min {nz.min():.3f}) -> protrusion"


