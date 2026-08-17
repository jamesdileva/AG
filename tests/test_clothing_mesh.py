from rigging_engine.clothing_mesh import build_clothing_meshes
from rigging_engine.gltf_exporter import BONE_HIERARCHY


def _sample_skeleton():
    pts = {}
    for bone, parent in BONE_HIERARCHY:
        if bone == "Hips":
            pts[bone] = (0.0, 0.0, 0.0)
        elif bone == "Spine":
            pts[bone] = (0.0, 0.3, 0.0)
        elif bone == "Chest":
            pts[bone] = (0.0, 0.5, 0.0)
        elif bone == "Neck":
            pts[bone] = (0.0, 0.65, 0.0)
        elif bone == "Head":
            pts[bone] = (0.0, 0.75, 0.0)
        elif "Left" in bone:
            if "Shoulder" in bone:
                pts[bone] = (0.15, 0.52, 0.0)
            elif "UpperArm" in bone:
                pts[bone] = (0.15, 0.35, 0.0)
            elif "LowerArm" in bone:
                pts[bone] = (0.15, 0.15, 0.0)
            elif "Hand" in bone:
                pts[bone] = (0.15, 0.0, 0.0)
            elif "UpperLeg" in bone:
                pts[bone] = (0.08, -0.15, 0.0)
            elif "LowerLeg" in bone:
                pts[bone] = (0.08, -0.45, 0.0)
            elif "Foot" in bone:
                pts[bone] = (0.08, -0.6, 0.0)
        elif "Right" in bone:
            if "Shoulder" in bone:
                pts[bone] = (-0.15, 0.52, 0.0)
            elif "UpperArm" in bone:
                pts[bone] = (-0.15, 0.35, 0.0)
            elif "LowerArm" in bone:
                pts[bone] = (-0.15, 0.15, 0.0)
            elif "Hand" in bone:
                pts[bone] = (-0.15, 0.0, 0.0)
            elif "UpperLeg" in bone:
                pts[bone] = (-0.08, -0.15, 0.0)
            elif "LowerLeg" in bone:
                pts[bone] = (-0.08, -0.45, 0.0)
            elif "Foot" in bone:
                pts[bone] = (-0.08, -0.6, 0.0)
    return pts


def test_clothing_empty_dna():
    skel = _sample_skeleton()
    node_indices = {b: i for i, (b, _) in enumerate(BONE_HIERARCHY) if b in skel}
    dna = {"clothing": {}}
    meshes = build_clothing_meshes(skel, BONE_HIERARCHY, node_indices, dna)
    assert len(meshes) == 0


def test_clothing_shirt_only():
    skel = _sample_skeleton()
    node_indices = {b: i for i, (b, _) in enumerate(BONE_HIERARCHY) if b in skel}
    dna = {"clothing": {"shirt": "hoodie"}}
    meshes = build_clothing_meshes(skel, BONE_HIERARCHY, node_indices, dna)
    assert len(meshes) >= 1
    shirt_meshes = [m for m in meshes if "Shirt" in m["name"]]
    assert len(shirt_meshes) >= 1
    for m in shirt_meshes:
        assert len(m["positions"]) > 0
        assert len(m["normals"]) > 0
        assert len(m["indices"]) > 0
        assert len(m["joints"]) > 0
        assert len(m["weights"]) > 0


def test_clothing_full():
    skel = _sample_skeleton()
    node_indices = {b: i for i, (b, _) in enumerate(BONE_HIERARCHY) if b in skel}
    dna = {"clothing": {"shirt": "hoodie", "pants": "jeans", "shoes": "boots", "hat": "cap"}}
    meshes = build_clothing_meshes(skel, BONE_HIERARCHY, node_indices, dna)
    assert len(meshes) >= 1
    names = [m["name"] for m in meshes]
    has_shirt = any("Shirt" in n for n in names)
    has_pants = any("Pants" in n for n in names)
    has_shoe = any("Shoe" in n for n in names)
    has_hat = any("Hat" in n for n in names)
    assert has_shirt
    assert has_pants
    assert has_shoe
    assert has_hat


def _body_mesh(skel, node_indices, belly=1.0):
    from rigging_engine.mesh_builder import _build_bone_boxes
    pos, nrm, j, w, idx = _build_bone_boxes(skel, BONE_HIERARCHY, node_indices, 0.08, belly=belly)
    return {"positions": pos, "normals": nrm, "indices": idx, "joints": j, "weights": w}


def test_no_between_legs_pelvis_filler():
    """The unneeded groin/between-legs capsule was removed (body leg gap stays open)."""
    skel = _sample_skeleton()
    node_indices = {b: i for i, (b, _) in enumerate(BONE_HIERARCHY) if b in skel}
    dna = {"clothing": {"pants": "jeans"}}
    meshes = build_clothing_meshes(skel, BONE_HIERARCHY, node_indices, dna, body_mesh=_body_mesh(skel, node_indices))
    names = [m["name"] for m in meshes]
    assert not any("Pelvis" in n for n in names)
    # pants shell still present
    assert any("Pants" in n for n in names)


def test_shell_covers_body():
    """With a body mesh, the clothing shell must wrap the covered body regions
    (torso + limbs) — no skin peek where a garment is worn."""
    import numpy as np
    from scipy.spatial import cKDTree
    from rigging_engine.character_mesh import _extract_skeleton
    rest_3d, node_indices = _extract_skeleton(None, None, "default", use_makehuman=False)
    body = _body_mesh(rest_3d, node_indices, belly=1.7)
    dna = {"clothing": {"shirt": "white", "pants": "blue"}}
    meshes = build_clothing_meshes(rest_3d, BONE_HIERARCHY, node_indices, dna, 0.08, body_mesh=body)
    cloth_pos = [v for m in meshes for v in m["positions"]]
    assert len(cloth_pos) // 3 > 0
    bp = np.array([body["positions"][i:i + 3] for i in range(0, len(body["positions"]), 3)])
    bj = body["joints"]
    bone_of_v = [bj[i * 4] for i in range(len(bp))]
    covered = {"Hips", "Spine", "Chest", "LeftShoulder", "RightShoulder",
               "LeftUpperArm", "RightUpperArm", "LeftLowerArm", "RightLowerArm",
               "LeftUpperLeg", "RightUpperLeg", "LeftLowerLeg", "RightLowerLeg"}
    # Body joints live in full BONE_HIERARCHY order (matching the implicit-mesh
    # skinner and the viewer's skin joint list), so compare against that space.
    covered_idx = {i for i, (b, _) in enumerate(BONE_HIERARCHY) if b in covered}
    mask = np.array([bone_of_v[v] in covered_idx for v in range(len(bp))])
    cv = bp[mask]
    cp = np.array([cloth_pos[i:i + 3] for i in range(0, len(cloth_pos), 3)])
    d = cKDTree(cp).query(cv)[0]
    # Shell offset = margin (0.02) + surface-relief amplitude (~0.02) headroom.
    assert float(np.max(d)) < 0.06


def test_belly_fattens_body():
    skel = _sample_skeleton()
    node_indices = {b: i for i, (b, _) in enumerate(BONE_HIERARCHY) if b in skel}
    small = _body_mesh(skel, node_indices, belly=0.8)
    big = _body_mesh(skel, node_indices, belly=1.7)
    # total body surface extent (bounding box diagonal) grows with belly
    import numpy as np
    def diag(m):
        p = np.array([m["positions"][i:i + 3] for i in range(0, len(m["positions"]), 3)])
        return float(np.linalg.norm(p.max(0) - p.min(0)))
    assert diag(big) > diag(small)


def test_garment_registry_drives_shells():
    """Adding a garment is a data entry: a new GARMENT_REGISTRY shell entry
    produces geometry with no other code change."""
    from rigging_engine.clothing_mesh import GARMENT_REGISTRY
    skel = _sample_skeleton()
    node_indices = {b: i for i, (b, _) in enumerate(BONE_HIERARCHY) if b in skel}
    body = _body_mesh(skel, node_indices)

    NEW_KEY = "TestVest"
    saved = GARMENT_REGISTRY.get(NEW_KEY)
    GARMENT_REGISTRY[NEW_KEY] = {
        "dna_key": "testvest", "kind": "shell",
        "bones": {"Hips", "Spine", "Chest"}, "margin": 0.025,
        "material": "cloth", "uv_region": (0.0, 0.0),
    }
    try:
        dna = {"clothing": {"testvest": True}}
        meshes = build_clothing_meshes(skel, BONE_HIERARCHY, node_indices, dna, body_mesh=body)
        vest = [m for m in meshes if m["name"] == NEW_KEY]
        assert len(vest) == 1, f"expected a {NEW_KEY} mesh, got {[m['name'] for m in meshes]}"
        assert len(vest[0]["positions"]) > 0
        assert vest[0].get("material") == "cloth"
    finally:
        if saved is None:
            GARMENT_REGISTRY.pop(NEW_KEY, None)
        else:
            GARMENT_REGISTRY[NEW_KEY] = saved

