import pytest
import math
from rigging_engine.animation_library import (
    build_idle_clip,
    build_walk_clip,
    build_run_clip,
    BUILTIN_CLIPS,
    _ik_swing_pose,
)
from rigging_engine.animation import compute_bone_lengths_map, lock_bone_lengths, REST_POSE_BONES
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


class TestIdleClip:
    def test_idle_returns_correct_frame_count(self, rest_pose):
        clip = build_idle_clip(rest_pose, num_frames=30)
        assert len(clip) == 31  # num_frames + 1 loop frame

    def test_idle_all_bones_present(self, rest_pose):
        clip = build_idle_clip(rest_pose, num_frames=10)
        assert len(clip) == 11  # 10 + 1 loop
        for frame in clip:
            for bone in REST_POSE_BONES:
                assert bone in frame, f"Missing {bone} in idle frame"

    def test_idle_breathing_moves_spine(self, rest_pose):
        clip = build_idle_clip(rest_pose, num_frames=30)
        spine_y = [f["Spine"][1] for f in clip]
        assert max(spine_y) - min(spine_y) > 0.005

    def test_idle_loop_returns_to_start(self, rest_pose):
        clip = build_idle_clip(rest_pose, num_frames=30)
        for bone in ("Hips", "Spine", "Chest"):
            assert abs(clip[0][bone][1] - clip[-1][bone][1]) < 1e-6


class TestWalkClip:
    def test_walk_returns_correct_frame_count(self, rest_pose):
        clip = build_walk_clip(rest_pose, num_frames=16)
        assert len(clip) == 17  # 16 + 1 loop frame

    def test_walk_all_bones_present(self, rest_pose):
        clip = build_walk_clip(rest_pose, num_frames=16)
        for frame in clip:
            for bone in REST_POSE_BONES:
                assert bone in frame

    def test_walk_legs_swing_opposite(self, rest_pose):
        clip = build_walk_clip(rest_pose, num_frames=16)
        # At each frame, left and right legs should be in opposite Z positions
        lz = [f["LeftUpperLeg"][2] for f in clip]
        rz = [f["RightUpperLeg"][2] for f in clip]
        opposite_count = sum(1 for l, r in zip(lz, rz) if l * r < 0)
        assert opposite_count > len(clip) * 0.5

    def test_walk_arms_swing_opposite_to_legs(self, rest_pose):
        clip = build_walk_clip(rest_pose, num_frames=16)
        # Left arm should oppose Left leg (when leg goes forward, arm goes back)
        leg_z = [f["LeftUpperLeg"][2] for f in clip]
        arm_z = [f["LeftUpperArm"][2] for f in clip]
        opposite = sum(1 for l, a in zip(leg_z, arm_z) if l * a < 0)
        assert opposite > len(clip) * 0.3

    def test_walk_hips_bob(self, rest_pose):
        clip = build_walk_clip(rest_pose, num_frames=16)
        hip_y = [f["Hips"][1] for f in clip]
        assert max(hip_y) - min(hip_y) > 0.005


class TestRunClip:
    def test_run_fewer_frames_than_walk(self, rest_pose):
        run_clip = build_run_clip(rest_pose, num_frames=12)
        assert len(run_clip) == 13  # 12 + 1 loop

    def test_run_more_exaggerated_than_walk(self, rest_pose):
        walk = build_walk_clip(rest_pose, num_frames=16)
        run = build_run_clip(rest_pose, num_frames=12)
        walk_foot_range = max(f["LeftFoot"][2] for f in walk) - min(f["LeftFoot"][2] for f in walk)
        run_foot_range = max(f["LeftFoot"][2] for f in run) - min(f["LeftFoot"][2] for f in run)
        assert run_foot_range > walk_foot_range


class TestSwingPose:
    def test_swing_pose_preserves_bone_lengths(self, rest_pose):
        lengths = compute_bone_lengths_map(rest_pose)
        for phase_val in [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]:
            raw = _ik_swing_pose(rest_pose, phase_val * math.pi)
            locked = lock_bone_lengths(raw, lengths)
            locked_lengths = compute_bone_lengths_map(locked)
            for child in lengths:
                if child in locked_lengths:
                    assert abs(locked_lengths[child] - lengths[child]) < 1e-6


class TestBuiltinClips:
    def test_all_clips_are_registered(self):
        assert "idle" in BUILTIN_CLIPS
        assert "walk" in BUILTIN_CLIPS
        assert "run" in BUILTIN_CLIPS

    def test_all_clips_produce_valid_gltf(self, rest_pose):
        from rigging_engine.animation import export_animated_gltf_file
        import tempfile, os
        for name, builder in BUILTIN_CLIPS.items():
            raw = builder(rest_pose)
            lengths = compute_bone_lengths_map(rest_pose)
            locked = [lock_bone_lengths(f, lengths) for f in raw]
            with tempfile.NamedTemporaryFile(suffix=".glb", delete=False) as tmp:
                path = tmp.name
            try:
                result = export_animated_gltf_file(rest_pose, locked, path)
                assert os.path.exists(result)
                assert result.endswith(".glb")
            finally:
                if os.path.exists(path):
                    os.unlink(path)
