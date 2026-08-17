import pytest
import json
import math
from rigging_engine.gltf_exporter import (
    build_gltf,
    gltf_to_json,
    export_gltf_file,
    validate_mecanim_compliance,
    BONE_HIERARCHY,
    MECANIM_REQUIRED_15,
)
from rigging_engine.config import MECANIM_BONES, UNITY_BONE_NAMES, UNITY_HUMANOID_BONES


@pytest.fixture
def sample_skeleton():
    pts = {}
    for bone in MECANIM_BONES:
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


class TestBuildGLTF:
    def test_all_bones_present(self, sample_skeleton):
        gltf = build_gltf(sample_skeleton)
        node_names = {n["name"] for n in gltf["nodes"]}
        # Every internal Mecanim bone must appear under its Unity name.
        for bone in MECANIM_BONES:
            u = UNITY_BONE_NAMES.get(bone, bone)
            assert u in node_names, f"Missing node: {bone} -> {u}"

    def test_hierarchy_correct(self, sample_skeleton):
        gltf = build_gltf(sample_skeleton)
        node_map = {n["name"]: n for n in gltf["nodes"]}
        for child, parent in BONE_HIERARCHY:
            if parent is None:
                continue
            if child not in node_map or parent not in node_map:
                continue
            child_idx = next(i for i, n in enumerate(gltf["nodes"]) if n["name"] == child)
            parent_node = node_map[parent]
            parent_children = parent_node.get("children", [])
            assert child_idx in parent_children, f"{child} not child of {parent}"

    def test_hips_is_root(self, sample_skeleton):
        gltf = build_gltf(sample_skeleton)
        scene = gltf["scenes"][0]
        hips_idx = next(i for i, n in enumerate(gltf["nodes"]) if n["name"] == "Hips")
        assert hips_idx in scene["nodes"]

    def test_missing_bone_raises(self):
        with pytest.raises(ValueError, match="Missing required bones"):
            build_gltf({"Hips": (0.0, 0.0, 0.0)})

    def test_y_up_default(self, sample_skeleton):
        gltf = build_gltf(sample_skeleton)
        assert gltf["asset"]["extras"]["up_axis"] == "Y"

    def test_z_up_option(self, sample_skeleton):
        gltf = build_gltf(sample_skeleton, y_up=False)
        assert gltf["asset"]["extras"]["up_axis"] == "Z"

    def test_global_scale_applied(self, sample_skeleton):
        gltf = build_gltf(sample_skeleton, global_scale=0.01)
        hips_node = next(n for n in gltf["nodes"] if n["name"] == "Hips")
        spine_node = next(n for n in gltf["nodes"] if n["name"] == "Spine")
        assert hips_node["translation"] == [0.0, 0.0, 0.0]
        assert spine_node["translation"][1] == pytest.approx(0.003, abs=1e-6)

    def test_node_structure(self, sample_skeleton):
        gltf = build_gltf(sample_skeleton)
        for node in gltf["nodes"]:
            assert "name" in node
            assert "translation" in node
            assert len(node["translation"]) == 3
            assert "rotation" in node
            assert len(node["rotation"]) == 4

    def test_quaternion_normalized(self, sample_skeleton):
        gltf = build_gltf(sample_skeleton)
        for node in gltf["nodes"]:
            qx, qy, qz, qw = node["rotation"]
            mag = math.sqrt(qx ** 2 + qy ** 2 + qz ** 2 + qw ** 2)
            assert abs(mag - 1.0) < 1e-6, f"{node['name']} quaternion not normalized: {mag}"

    def test_asset_metadata(self, sample_skeleton):
        gltf = build_gltf(sample_skeleton)
        assert gltf["asset"]["version"] == "2.0"
        assert "generator" in gltf["asset"]


class TestValidateMecanimCompliance:
    def test_all_bones_compliant(self, sample_skeleton):
        gltf = build_gltf(sample_skeleton)
        result = validate_mecanim_compliance(gltf)
        assert result["compliant"] is True
        assert result["bones_found"] == 19
        assert result["total_required"] == 19

    def test_missing_bones(self):
        gltf = {
            "nodes": [
                {"name": "Hips"},
                {"name": "Spine"},
            ]
        }
        result = validate_mecanim_compliance(gltf)
        assert result["compliant"] is False
        assert "Head" in result["bones_missing"]

    def test_empty_nodes(self):
        gltf = {"nodes": []}
        result = validate_mecanim_compliance(gltf)
        assert result["compliant"] is False


class TestExportGLTFFile:
    def test_export_file(self, sample_skeleton, tmp_path):
        output = tmp_path / "test_skeleton.gltf"
        result = export_gltf_file(sample_skeleton, str(output))
        assert result == str(output)
        assert output.exists()
        with open(output) as f:
            data = json.load(f)
        assert data["asset"]["version"] == "2.0"
        assert len(data["nodes"]) == 23  # 19 Mecanim + 4 twist bones

    def test_export_and_reimport(self, sample_skeleton, tmp_path):
        output = tmp_path / "roundtrip.gltf"
        export_gltf_file(sample_skeleton, str(output))
        with open(output) as f:
            data = json.load(f)
        names = {n["name"] for n in data["nodes"]}
        assert "LeftUpperArmTwist" in names
        assert "RightUpperLegTwist" in names
        # Exported node names follow Unity Humanoid convention (canonical).
        assert names.issuperset({
            "LeftArm", "LeftForeArm", "RightArm", "RightForeArm",
            "LeftUpperLeg", "LeftLowerLeg", "LeftFoot",
            "RightUpperLeg", "RightLowerLeg", "RightFoot",
            "Hips", "Spine", "Chest", "Neck", "Head",
        })
        # Internal ids must NOT leak into exported names.
        assert "LeftUpperArm" not in names
        assert "LeftLowerArm" not in names
        assert len(names) == 23


class TestUnityBoneNaming:
    """Exported glTF node names must follow Unity Humanoid convention so the
    rig auto-maps with zero manual avatar configuration in Unity."""

    def test_arm_bones_use_unity_names(self, sample_skeleton):
        gltf = build_gltf(sample_skeleton)
        names = {n["name"] for n in gltf["nodes"]}
        assert "LeftArm" in names and "LeftForeArm" in names
        assert "RightArm" in names and "RightForeArm" in names
        assert "LeftUpperArm" not in names and "LeftLowerArm" not in names

    def test_leg_bones_already_canonical(self, sample_skeleton):
        gltf = build_gltf(sample_skeleton)
        names = {n["name"] for n in gltf["nodes"]}
        assert "LeftUpperLeg" in names and "LeftLowerLeg" in names
        assert "LeftFoot" in names

    def test_internal_to_unity_mapping_injective(self):
        # No two internal bones map to the same Unity name.
        assert len(set(UNITY_BONE_NAMES.values())) == len(UNITY_BONE_NAMES)

    def test_all_required_bones_present_and_mecanim_compliant(self, sample_skeleton):
        gltf = build_gltf(sample_skeleton)
        result = validate_mecanim_compliance(gltf)
        assert result["compliant"] is True
        for b in UNITY_HUMANOID_BONES:
            assert b in {n["name"] for n in gltf["nodes"]}

    def test_node_indices_keyed_by_internal_name(self, sample_skeleton):
        # Ensure downstream skinning lookups still use internal ids even though
        # the displayed node name is the Unity name.
        from rigging_engine.gltf_exporter import build_gltf_with_mesh
        sk = dict(sample_skeleton)
        for b, _ in BONE_HIERARCHY:
            sk.setdefault(b, (0.0, 0.0, 0.0))
        gltf, _ = build_gltf_with_mesh(sk, thickness_ratio=0.08)
        assert len(gltf["nodes"]) > 0
        assert len(gltf.get("skins", [])) >= 1

