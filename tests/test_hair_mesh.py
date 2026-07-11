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
