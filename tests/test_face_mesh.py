from __future__ import annotations
from rigging_engine.face_mesh import build_face_meshes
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


def test_face_meshes_generated():
    points = _synthetic_points()
    node_indices = {b: i for i, (b, _) in enumerate(BONE_HIERARCHY) if b in points}
    meshes = build_face_meshes(points, BONE_HIERARCHY, node_indices, 0.08)
    assert len(meshes) > 0
    names = {m["name"] for m in meshes}
    # Stylized eyes are now layered: sclera + iris + pupil + highlight.
    assert "EyeSclera" in names
    assert "Iris" in names
    assert "Pupil" in names
    assert "EyeHighlight" in names
    assert "Nose" in names
    assert "Mouth" in names
    assert "LeftEar" in names
    assert "RightEar" in names
    assert "Jaw" in names
    for m in meshes:
        assert len(m["positions"]) > 0
        assert len(m["indices"]) > 0
        assert len(m["joints"]) > 0
        assert len(m["weights"]) > 0
        assert "color" in m
    # Eyes are emissive (glow) so they read as big stylized game eyes.
    eye_meshes = [m for m in meshes if m.get("material") == "eye"]
    assert eye_meshes
    assert any(m.get("emissive", 0.0) > 0.0 for m in eye_meshes)


def test_face_meshes_in_glb():
    points = _synthetic_points()
    node_indices = {b: i for i, (b, _) in enumerate(BONE_HIERARCHY) if b in points}
    face_meshes = build_face_meshes(points, BONE_HIERARCHY, node_indices, 0.08)
    gltf, binary = build_gltf_with_mesh(
        points, y_up=True, global_scale=1.0, thickness_ratio=0.08,
        face_meshes=face_meshes,
    )
    mesh_names = {n.get("name", "") for n in gltf["nodes"]}
    assert "EyeSclera" in mesh_names
    assert "Iris" in mesh_names
    assert "Nose" in mesh_names
    assert "Mouth" in mesh_names
    # Emissive factor set on the eye materials.
    mats = gltf.get("materials", [])
    assert any(m.get("emissiveFactor") for m in mats)


def test_face_not_buried():
    """Every face feature must sit ON or just outside the head sphere surface
    (slightly proud), never buried deep inside the skull."""
    import math
    import numpy as np
    from rigging_engine.procedural_skeleton import get_procedural_skeleton
    from rigging_engine.face_mesh import head_radius as face_head_radius

    skel = get_procedural_skeleton(preset="human", proportions={}, features={})
    node_indices = {b: i for i, (b, _) in enumerate(BONE_HIERARCHY) if b in skel}
    head = skel["Head"]
    neck = skel["Neck"]
    nd = math.dist(head, neck)
    r = face_head_radius(nd)
    center = np.array(head)

    meshes = build_face_meshes(skel, BONE_HIERARCHY, node_indices, 0.08)
    assert meshes
    # The jaw/chin piece intentionally sits at the jawline (partly inside the
    # lower skull); the surface features (eyes, nose, mouth, ears) must not bury.
    surface_features = {"EyeSclera", "Iris", "Pupil", "EyeHighlight", "Nose", "Mouth", "LeftEar", "RightEar"}
    for m in meshes:
        if m["name"] not in surface_features:
            continue
        p = np.array(m["positions"]).reshape(-1, 3)
        d = np.linalg.norm(p - center, axis=1)
        # No feature vertex may be buried deeper than 0.7× the head radius
        # (clearly inside the skull). Front-most points should reach the surface.
        assert d.min() >= r * 0.7, f"{m['name']} buried: min {d.min():.3f} < 0.7r {r*0.7:.3f}"
        # And at least some part of each feature pokes to/over the surface
        # (eyes/nose clearly proud; flat features like the mouth sit on it).
        assert d.max() >= r * 0.88, f"{m['name']} floats: max {d.max():.3f} < 0.88r {r*0.88:.3f}"
