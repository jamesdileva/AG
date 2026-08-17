from __future__ import annotations
from rigging_engine.accessory_mesh import build_accessory_meshes
from rigging_engine.gltf_exporter import BONE_HIERARCHY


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


def test_no_dna_returns_empty():
    points = _synthetic_points()
    node_indices = {b: i for i, (b, _) in enumerate(BONE_HIERARCHY) if b in points}
    meshes = build_accessory_meshes(points, BONE_HIERARCHY, node_indices, None)
    assert meshes == []


def test_no_accessories_returns_empty():
    points = _synthetic_points()
    node_indices = {b: i for i, (b, _) in enumerate(BONE_HIERARCHY) if b in points}
    meshes = build_accessory_meshes(points, BONE_HIERARCHY, node_indices, {})
    assert meshes == []


def test_backpack():
    points = _synthetic_points()
    node_indices = {b: i for i, (b, _) in enumerate(BONE_HIERARCHY) if b in points}
    dna = {"accessories": {"backpack": True}}
    meshes = build_accessory_meshes(points, BONE_HIERARCHY, node_indices, dna)
    assert any(m["name"] == "Backpack" for m in meshes)


def test_rebuild_accessories_off_returns_empty_mesh():
    """When the last accessory is turned off, rebuild_submesh must return an
    empty mesh (not None) so the viewer can clear the orphaned group."""
    from rigging_engine.character_mesh import rebuild_submesh
    points = _synthetic_points()
    node_indices = {b: i for i, (b, _) in enumerate(BONE_HIERARCHY) if b in points}
    dna = {"accessories": {}}
    result = rebuild_submesh(None, "accessories", character_dna=dna,
                             skeleton=(points, node_indices), body_type="average")
    assert result is not None
    assert result["name"] == "accessories"
    assert len(result["positions"]) == 0
    assert len(result["indices"]) == 0


def test_rebuild_accessories_on_returns_geometry():
    from rigging_engine.character_mesh import rebuild_submesh
    points = _synthetic_points()
    node_indices = {b: i for i, (b, _) in enumerate(BONE_HIERARCHY) if b in points}
    dna = {"accessories": {"glasses": True}}
    result = rebuild_submesh(None, "accessories", character_dna=dna,
                             skeleton=(points, node_indices), body_type="average")
    assert result is not None
    assert len(result["positions"]) > 0
