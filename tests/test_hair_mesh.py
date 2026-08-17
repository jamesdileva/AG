from __future__ import annotations
from rigging_engine.hair_mesh import build_hair_meshes
from rigging_engine.gltf_exporter import BONE_HIERARCHY, build_gltf_with_mesh


def _synthetic_points():
    return {
        "Hips": (0.0, 0.0, 0.0),
        "Spine": (0.0, 0.3, 0.0),
        "Chest": (0.0, 0.6, 0.0),
        "Neck": (0.0, 0.9, 0.0),
        "Head": (0.0, 1.1, 0.0),
        "LeftShoulder": (-0.2, 0.6, 0.0),
        "LeftUpperArm": (-0.35, 0.55, 0.0),
        "LeftLowerArm": (-0.5, 0.35, 0.0),
        "LeftHand": (-0.6, 0.15, 0.0),
        "RightShoulder": (0.2, 0.6, 0.0),
        "RightUpperArm": (0.35, 0.55, 0.0),
        "RightLowerArm": (0.5, 0.35, 0.0),
        "RightHand": (0.6, 0.15, 0.0),
        "LeftUpperLeg": (-0.15, -0.3, 0.0),
        "LeftLowerLeg": (-0.15, -0.7, 0.0),
        "LeftFoot": (-0.15, -1.0, 0.0),
        "RightUpperLeg": (0.15, -0.3, 0.0),
        "RightLowerLeg": (0.15, -0.7, 0.0),
        "RightFoot": (0.15, -1.0, 0.0),
    }


def test_hair_short():
    points = _synthetic_points()
    node_indices = {b: i for i, (b, _) in enumerate(BONE_HIERARCHY) if b in points}
    meshes = build_hair_meshes(points, BONE_HIERARCHY, node_indices, "short", "black")
    assert len(meshes) == 1
    assert meshes[0]["name"] == "Hair"
    assert len(meshes[0]["positions"]) > 0


def test_hair_in_glb():
    points = _synthetic_points()
    node_indices = {b: i for i, (b, _) in enumerate(BONE_HIERARCHY) if b in points}
    hair = build_hair_meshes(points, BONE_HIERARCHY, node_indices, "long", "brown")
    gltf, binary = build_gltf_with_mesh(points, hair_meshes=hair)
    assert gltf["meshes"][0]["primitives"][0].get("attributes", {}).get("POSITION") is not None


def test_hair_bald_is_empty():
    points = _synthetic_points()
    node_indices = {b: i for i, (b, _) in enumerate(BONE_HIERARCHY) if b in points}
    assert build_hair_meshes(points, BONE_HIERARCHY, node_indices, "bald", "black") == []
    assert build_hair_meshes(points, BONE_HIERARCHY, node_indices, "none", "black") == []


def test_hair_buzz_renders():
    points = _synthetic_points()
    node_indices = {b: i for i, (b, _) in enumerate(BONE_HIERARCHY) if b in points}
    import numpy as np
    buzz = build_hair_meshes(points, BONE_HIERARCHY, node_indices, "buzz", "black")
    short = build_hair_meshes(points, BONE_HIERARCHY, node_indices, "short", "black")
    assert len(buzz) == 1
    # buzz is a cropped cap (smaller radii) than full short hair
    bp = np.array(buzz[0]["positions"]).reshape(-1, 3)
    sp = np.array(short[0]["positions"]).reshape(-1, 3)
    buzz_vol = float(np.ptp(bp[:, 0]) * np.ptp(bp[:, 1]) * np.ptp(bp[:, 2]))
    short_vol = float(np.ptp(sp[:, 0]) * np.ptp(sp[:, 1]) * np.ptp(sp[:, 2]))
    assert buzz_vol < short_vol
    assert len(buzz[0]["positions"]) > 0


def test_hair_strands_have_volume_and_bind_to_head():
    points = _synthetic_points()
    node_indices = {b: i for i, (b, _) in enumerate(BONE_HIERARCHY) if b in points}
    import numpy as np
    long = build_hair_meshes(points, BONE_HIERARCHY, node_indices, "long", "brown")
    assert len(long) == 1
    nv = len(long[0]["positions"]) // 3
    # Strand ribbons produce far more geometry than the old ellipsoid blob.
    assert nv > 500, f"strand hair too low-poly: {nv} verts"
    # Every hair vertex binds to the Head bone (joint_idx 0 for Head).
    head_idx = node_indices["Head"]
    j = np.array(long[0]["joints"]).reshape(-1, 4)
    assert (j[:, 0] == head_idx).all()
    # Material hint preserved for Phase 3.
    assert long[0]["material"] == "hair"


def test_hair_ponytail_has_extra_strands():
    points = _synthetic_points()
    node_indices = {b: i for i, (b, _) in enumerate(BONE_HIERARCHY) if b in points}
    import numpy as np
    short = build_hair_meshes(points, BONE_HIERARCHY, node_indices, "short", "black")
    pony = build_hair_meshes(points, BONE_HIERARCHY, node_indices, "ponytail", "black")
    ps = np.array(short[0]["positions"]).reshape(-1, 3)
    pp = np.array(pony[0]["positions"]).reshape(-1, 3)
    # Ponytail adds a bundled clump behind the head → more verts + lower extent.
    assert len(pp) > len(ps)


def test_hair_is_cap():
    """Hair must read as a smooth scalp cap hugging the skull, not a spiky fan
    of strands far outside the head radius."""
    import math
    import numpy as np
    from rigging_engine.procedural_skeleton import get_procedural_skeleton
    from rigging_engine.face_mesh import head_radius as face_head_radius

    skel = get_procedural_skeleton(preset="human", proportions={}, features={})
    node_indices = {b: i for i, (b, _) in enumerate(BONE_HIERARCHY) if b in skel}
    head = skel["Head"]
    nd = math.dist(head, skel["Neck"]) if "Neck" in skel else 0.2
    r = face_head_radius(nd)
    center = np.array(head)

    for style in ("short", "buzz"):
        meshes = build_hair_meshes(skel, BONE_HIERARCHY, node_indices, style, "black")
        assert meshes, f"{style} should produce a cap"
        p = np.array(meshes[0]["positions"]).reshape(-1, 3)
        d = np.linalg.norm(p - center, axis=1)
        # Cap vertices hug the skull: within a small margin above the surface,
        # never spiking far outside (no fan of strands).
        assert d.max() <= r * 1.6, f"{style} cap spikes out: max {d.max():.3f} > 1.6r"
        # And all hair verts bind to the Head bone.
        joints = np.array(meshes[0]["joints"]).reshape(-1, 4)
        assert (joints[:, 0] == node_indices["Head"]).all()
        assert meshes[0].get("material") == "hair"

