import pytest
import math
import json
import tempfile
from rigging_engine.animation import (
    compute_bone_directions,
    compute_bone_lengths_map,
    lock_bone_lengths,
    compute_bone_rest_rotations,
    compute_pose_deltas,
    compute_root_motion,
    build_animated_gltf,
    export_animated_gltf_file,
    unwrap_quaternion_frames,
    lock_foot_contact_frames,
    PARENT_MAP,
    REST_POSE_BONES,
)
from rigging_engine.config import MECANIM_BONES


@pytest.fixture
def rest_pose():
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


class TestComputeBoneLengths:
    def test_all_bones_have_length(self, rest_pose):
        lengths = compute_bone_lengths_map(rest_pose)
        for child, parent in PARENT_MAP.items():
            assert child in lengths, f"Missing length for {child}"
            assert lengths[child] > 0, f"{child} has zero length"

    def test_length_reasonable(self, rest_pose):
        lengths = compute_bone_lengths_map(rest_pose)
        for bone, l in lengths.items():
            assert l < 2.0, f"{bone} too long: {l}"
            assert l > 0.001, f"{bone} too short: {l}"


class TestLockBoneLengths:
    def test_unlocked_pose_changes_length(self, rest_pose):
        lengths = compute_bone_lengths_map(rest_pose)
        modified = dict(rest_pose)
        modified["LeftUpperArm"] = (0.15, 0.25, 0.0)
        locked = lock_bone_lengths(modified, lengths)
        locked_len = compute_bone_lengths_map(locked)
        for child, parent in PARENT_MAP.items():
            if child in lengths and child in locked_len:
                assert abs(locked_len[child] - lengths[child]) < 1e-6, f"{child} length changed after lock"

    def test_lock_identity(self, rest_pose):
        lengths = compute_bone_lengths_map(rest_pose)
        locked = lock_bone_lengths(rest_pose, lengths)
        for k in rest_pose:
            for i in range(3):
                assert rest_pose[k][i] == pytest.approx(locked[k][i], abs=1e-10)


class TestComputeBoneDirections:
    def test_directions_normalized(self, rest_pose):
        dirs = compute_bone_directions(rest_pose)
        for bone, d in dirs.items():
            mag = math.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
            assert abs(mag - 1.0) < 1e-6, f"{bone} dir not normalized: {mag}"

    def test_spine_points_up(self, rest_pose):
        dirs = compute_bone_directions(rest_pose)
        assert dirs["Spine"][1] > 0, "Spine should point up"


class TestComputeRestRotations:
    def test_rotations_normalized(self, rest_pose):
        rots = compute_bone_rest_rotations(rest_pose)
        for bone, q in rots.items():
            mag = math.sqrt(q[0] ** 2 + q[1] ** 2 + q[2] ** 2 + q[3] ** 2)
            assert abs(mag - 1.0) < 1e-6, f"{bone} quat not normalized: {mag}"


class TestComputePoseDeltas:
    def test_rest_vs_rest_is_identity(self, rest_pose):
        rots = compute_bone_rest_rotations(rest_pose)
        deltas = compute_pose_deltas(rest_pose, rest_pose, rots)
        for bone in REST_POSE_BONES:
            if bone in deltas:
                q = deltas[bone]
                assert abs(q[0]) < 1e-6 and abs(q[1]) < 1e-6 and abs(q[2]) < 1e-6, f"{bone} delta not identity: {q}"
                assert abs(abs(q[3]) - 1.0) < 1e-6

    def test_raised_arm_delta(self, rest_pose):
        rots = compute_bone_rest_rotations(rest_pose)
        modified = dict(rest_pose)
        modified["LeftLowerArm"] = (0.25, 0.35, 0.0)
        deltas = compute_pose_deltas(modified, rest_pose, rots)
        non_identity = sum(
            1 for q in deltas.values()
            if abs(q[0]) > 0.01 or abs(q[1]) > 0.01 or abs(q[2]) > 0.01
        )
        assert non_identity > 0, "Modified pose should produce non-identity deltas"


class TestRootMotion:
    def test_no_motion(self):
        frames = [{"Hips": (0.0, 0.0, 0.0)}, {"Hips": (0.0, 0.0, 0.0)}]
        motion = compute_root_motion(frames)
        assert motion[0] == (0.0, 0.0, 0.0)
        assert motion[1] == (0.0, 0.0, 0.0)

    def test_forward_motion(self):
        frames = [{"Hips": (0.0, 0.0, 0.0)}, {"Hips": (0.5, 0.0, 0.0)}, {"Hips": (1.0, 0.0, 0.0)}]
        motion = compute_root_motion(frames)
        assert motion[0] == (0.0, 0.0, 0.0)
        assert motion[1] == (0.5, 0.0, 0.0)
        assert motion[2] == (0.5, 0.0, 0.0)


class TestBuildAnimatedGLTF:
    def test_basic_animation(self, rest_pose):
        action = dict(rest_pose)
        action["LeftUpperArm"] = (0.15, 0.4, 0.0)
        gltf = build_animated_gltf(rest_pose, [action], frame_steps=[0])
        assert "animations" in gltf
        assert len(gltf["animations"]) == 1
        anim = gltf["animations"][0]
        assert len(anim["channels"]) > 0
        assert len(anim["samplers"]) > 0

    def test_two_frame_animation(self, rest_pose):
        f1 = dict(rest_pose)
        f2 = dict(rest_pose)
        f2["LeftUpperArm"] = (0.15, 0.45, 0.0)
        gltf = build_animated_gltf(rest_pose, [f1, f2], frame_steps=[0, 5])
        anim = gltf["animations"][0]
        assert len(anim["channels"]) > 0
        assert "accessors" in gltf

    def test_export_file(self, rest_pose, tmp_path):
        action = dict(rest_pose)
        action["LeftUpperArm"] = (0.15, 0.4, 0.0)
        output = tmp_path / "test_anim.glb"
        export_animated_gltf_file(rest_pose, [action], str(output), frame_steps=[0])
        from rigging_engine.gltf_exporter import load_glb
        data, _ = load_glb(str(output))
        assert "animations" in data
        assert len(data["nodes"]) == 23  # 19 Mecanim + 4 twist bones

    def test_frame_steps_preserved(self, rest_pose):
        f1 = dict(rest_pose)
        f2 = dict(rest_pose)
        f2["LeftUpperArm"] = (0.15, 0.45, 0.0)
        gltf = build_animated_gltf(rest_pose, [f1, f2], frame_steps=[0, 10])
        acc = gltf["accessors"][0]
        assert acc["min"] == [0]
        assert acc["max"] == [10]


class TestUnwrapQuaternionFrames:
    def test_no_flip_preserved(self):
        quats = [[1.0, 0.0, 0.0, 0.0, 0.707, 0.0, 0.0, 0.707]]
        result = unwrap_quaternion_frames(quats, 2)
        assert result[0] == pytest.approx([1.0, 0.0, 0.0, 0.0, 0.707, 0.0, 0.0, 0.707])

    def test_flip_corrected(self):
        quats = [[1.0, 0.0, 0.0, 0.0, -0.707, 0.0, 0.0, -0.707]]
        result = unwrap_quaternion_frames(quats, 2)
        assert result[0][4] > 0

    def test_multi_flip_corrected(self):
        frames = [1.0, 0.0, 0.0, 0.0, -0.707, 0.0, 0.0, -0.707, 0.5, 0.0, 0.0, 0.866]
        quats = [frames]
        result = unwrap_quaternion_frames(quats, 3)
        r = result[0]
        assert r[4] > 0  # second frame negated
        assert r[8] > 0  # third frame not negated

    def test_multiple_bones(self, rest_pose):
        frame = dict(rest_pose)
        from rigging_engine.animation import _build_animated_gltf_data
        gltf, binary = _build_animated_gltf_data(rest_pose, [frame], frame_steps=[0])
        assert len(gltf["animations"]) == 1


class TestLockFootContactFrames:
    def test_single_frame_no_change(self, rest_pose):
        lengths = compute_bone_lengths_map(rest_pose)
        result = lock_foot_contact_frames([dict(rest_pose)], lengths)
        assert len(result) == 1
        for k in rest_pose:
            assert result[0][k] == rest_pose[k]

    def test_foot_below_ground_lifted(self, rest_pose):
        lengths = compute_bone_lengths_map(rest_pose)
        f1 = dict(rest_pose)
        f2 = dict(rest_pose)
        f2["LeftFoot"] = (0.08, -0.65, 0.0)
        f2["LeftLowerLeg"] = (0.08, -0.48, 0.0)
        f2["LeftUpperLeg"] = (0.08, -0.17, 0.0)
        result = lock_foot_contact_frames([f1, f2], lengths)
        assert result[1]["LeftFoot"][1] == pytest.approx(-0.6, abs=0.01)
        assert result[1]["LeftLowerLeg"][1] > f2["LeftLowerLeg"][1]
        assert result[1]["LeftUpperLeg"][1] > f2["LeftUpperLeg"][1]

    def test_foot_above_ground_unchanged(self, rest_pose):
        lengths = compute_bone_lengths_map(rest_pose)
        frame = dict(rest_pose)
        frame["LeftFoot"] = (0.08, -0.5, 0.0)
        result = lock_foot_contact_frames([dict(rest_pose), frame], lengths)
        assert result[1]["LeftFoot"][1] == pytest.approx(-0.5, abs=1e-6)
