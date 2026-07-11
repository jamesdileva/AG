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
