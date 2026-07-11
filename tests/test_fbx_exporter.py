from __future__ import annotations
import os
from rigging_engine.fbx_exporter import (
    build_fbx,
    export_fbx_file,
    _quaternion_to_euler,
    _write_bone_models,
    _write_mesh_model,
    _write_geometry,
    _write_definitions,
    BONE_HIERARCHY,
)


def _sample_skeleton():
    return {
        "Hips": (0.0, 0.0, 0.0),
        "Spine": (0.0, 0.2, 0.0),
        "Chest": (0.0, 0.4, 0.0),
        "Neck": (0.0, 0.55, 0.0),
        "Head": (0.0, 0.7, 0.0),
        "LeftShoulder": (-0.15, 0.42, 0.0),
        "LeftUpperArm": (-0.25, 0.3, 0.0),
        "LeftLowerArm": (-0.25, 0.1, 0.0),
        "LeftHand": (-0.25, -0.05, 0.0),
        "RightShoulder": (0.15, 0.42, 0.0),
        "RightUpperArm": (0.25, 0.3, 0.0),
        "RightLowerArm": (0.25, 0.1, 0.0),
        "RightHand": (0.25, -0.05, 0.0),
        "LeftUpperLeg": (-0.08, -0.2, 0.0),
        "LeftLowerLeg": (-0.08, -0.5, 0.0),
        "LeftFoot": (-0.08, -0.75, 0.0),
        "RightUpperLeg": (0.08, -0.2, 0.0),
        "RightLowerLeg": (0.08, -0.5, 0.0),
        "RightFoot": (0.08, -0.75, 0.0),
    }


def test_build_fbx_creates_valid_output():
    skel = _sample_skeleton()
    fbx = build_fbx(skel)
    assert "FBXHeaderExtension" in fbx
    assert "Definitions" in fbx
    assert "Objects" in fbx
    assert "Connections" in fbx
    assert "GlobalSettings" in fbx


def test_build_fbx_contains_all_bones():
    skel = _sample_skeleton()
    fbx = build_fbx(skel)
    for bone_name in skel:
        assert '\\"' + bone_name + '\\"' in fbx


def test_build_fbx_missing_bone_raises():
    import pytest
    with pytest.raises(ValueError, match="Missing required bones"):
        build_fbx({"Hips": (0, 0, 0)})


def test_build_fbx_with_mesh():
    skel = _sample_skeleton()
    mesh_data = {
        "vertices": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        "normals": [0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
        "joints": [0, 0, 0, 0] * 3,
        "indices": [0, 1, 2],
    }
    fbx = build_fbx(skel, mesh_data=mesh_data)
    assert "Vertices:" in fbx
    assert "PolygonVertexIndex:" in fbx
    assert "LayerElementNormal:" in fbx


def test_build_fbx_with_animation():
    skel = _sample_skeleton()
    anims = [{
        "name": "TestAnim",
        "times": [0.0, 1.0],
        "rotations": {
            "LeftUpperArm": [0.0, 0.0, 0.0, 1.0, 0.1, 0.0, 0.0, 0.995],
        },
    }]
    fbx = build_fbx(skel, animations=anims)
    assert "AnimationStack" in fbx
    assert "AnimationLayer" in fbx
    assert "AnimationCurve" in fbx


def test_export_fbx_file(tmp_path):
    skel = _sample_skeleton()
    out = os.path.join(tmp_path, "test.fbx")
    result = export_fbx_file(skel, out)
    assert os.path.exists(result)
    with open(result) as f:
        content = f.read()
    assert "FBXHeaderExtension" in content


def test_export_fbx_file_adds_extension(tmp_path):
    skel = _sample_skeleton()
    out = os.path.join(tmp_path, "test")
    result = export_fbx_file(skel, out)
    assert result.endswith(".fbx")


def test_quaternion_to_euler():
    q = [0.0, 0.0, 0.0, 1.0]
    e = _quaternion_to_euler(q)
    assert abs(e[0]) < 0.001
    assert abs(e[1]) < 0.001
    assert abs(e[2]) < 0.001


def test_definitions_count():
    skel = _sample_skeleton()
    num_bones = sum(1 for b, _ in BONE_HIERARCHY if b in skel)
    d = _write_definitions(num_bones, True, 6)
    assert "Count:" in d
    assert "AnimationCurve" in d
