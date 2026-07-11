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
    assert "LeftEye" in names
    assert "RightEye" in names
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


def test_face_meshes_in_glb():
    points = _synthetic_points()
    node_indices = {b: i for i, (b, _) in enumerate(BONE_HIERARCHY) if b in points}
    face_meshes = build_face_meshes(points, BONE_HIERARCHY, node_indices, 0.08)
    gltf, binary = build_gltf_with_mesh(
        points, y_up=True, global_scale=1.0, thickness_ratio=0.08,
        face_meshes=face_meshes,
    )
    mesh_names = {n.get("name", "") for n in gltf["nodes"]}
    assert "LeftEye" in mesh_names
    assert "RightEye" in mesh_names
    assert "Nose" in mesh_names
    assert "Mouth" in mesh_names
