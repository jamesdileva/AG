import numpy as np
from rigging_engine.keypoint_extractor import extract_mecanim_2d
from rigging_engine.spatial_lifter import lift_to_3d, apply_symmetry, compute_bone_lengths
from rigging_engine.animation import (
    compute_bone_lengths_map,
    lock_bone_lengths,
    build_animated_gltf,
    compute_pose_deltas,
    compute_bone_rest_rotations,
)
from rigging_engine.config import MECANIM_BONES


def test_end_to_end_with_synthetic_data():
    h, w = 256, 128
    front = np.ones((h, w, 3), dtype=np.uint8) * 240
    side = np.ones((h, w, 3), dtype=np.uint8) * 240
    result = extract_mecanim_2d(front, side)
    assert "front" in result
    assert "side" in result
    for bone in MECANIM_BONES:
        assert bone in result["front"], f"Front missing: {bone}"
        assert bone in result["side"], f"Side missing: {bone}"


def test_user_adjustments_override():
    front = np.ones((256, 128, 3), dtype=np.uint8) * 240
    adjustments = {
        "Head": (0.5, 0.1),
        "LeftFoot": (0.4, 0.85),
        "RightFoot": (0.6, 0.85),
    }
    result = extract_mecanim_2d(front, None, user_adjustments=adjustments)
    assert result["front"]["Head"] == (0.5, 0.1)
    assert result["front"]["LeftFoot"] == (0.4, 0.85)


def test_full_sprint1_sprint2_pipeline():
    h, w = 256, 128
    front = np.ones((h, w, 3), dtype=np.uint8) * 240
    side = np.ones((h, w, 3), dtype=np.uint8) * 240
    mecanim = extract_mecanim_2d(front, side)
    points = lift_to_3d(mecanim["front"], mecanim["side"])
    symmetric = apply_symmetry(points, primary_side="left")
    for bone in MECANIM_BONES:
        assert bone in symmetric, f"Missing bone after symmetry: {bone}"
        x, y, z = symmetric[bone]
        assert -1.0 <= x <= 1.0, f"{bone} x out of range: {x}"
        assert -1.0 <= y <= 1.0, f"{bone} y out of range: {y}"
        assert -1.0 <= z <= 1.0, f"{bone} z out of range: {z}"
    lengths = compute_bone_lengths(symmetric)
    assert len(lengths) > 0


def test_symmetry_consistency():
    points = {}
    for bone in MECANIM_BONES:
        if "Left" in bone:
            points[bone] = (0.2, 0.5, 0.0)
        elif bone in ("Hips", "Spine", "Chest", "Neck", "Head"):
            points[bone] = (0.0, 0.5, 0.0)
    symmetric = apply_symmetry(points, primary_side="left")
    for lb, rb in [("LeftShoulder", "RightShoulder"), ("LeftUpperArm", "RightUpperArm"),
                   ("LeftLowerArm", "RightLowerArm"), ("LeftHand", "RightHand"),
                   ("LeftUpperLeg", "RightUpperLeg"), ("LeftLowerLeg", "RightLowerLeg"),
                   ("LeftFoot", "RightFoot")]:
        if lb in symmetric and rb in symmetric:
            lx, ly, lz = symmetric[lb]
            rx, ry, rz = symmetric[rb]
            assert rx == -lx, f"{rb}.x = {rx} != -{lx}"
            assert ry == ly, f"{rb}.y = {ry} != {ly}"
            assert rz == lz, f"{rb}.z = {rz} != {lz}"


def test_animation_pipeline_end_to_end():
    h, w = 256, 128
    rest_img = np.ones((h, w, 3), dtype=np.uint8) * 240
    action_img = np.ones((h, w, 3), dtype=np.uint8) * 240

    rest_mecanim = extract_mecanim_2d(rest_img, None)
    rest_3d = lift_to_3d(rest_mecanim["front"], rest_mecanim["side"])
    rest_3d = apply_symmetry(rest_3d, enabled=True)

    action_mecanim = extract_mecanim_2d(action_img, None)
    action_3d = lift_to_3d(action_mecanim["front"], action_mecanim["side"])
    action_3d = apply_symmetry(action_3d, enabled=False)

    rest_lengths = compute_bone_lengths_map(rest_3d)
    locked = lock_bone_lengths(action_3d, rest_lengths)

    assert len(locked) == 19
    for k in rest_lengths:
        assert k in locked

    rest_rots = compute_bone_rest_rotations(rest_3d)
    deltas = compute_pose_deltas(locked, rest_3d, rest_rots)
    assert len(deltas) > 0

    gltf = build_animated_gltf(rest_3d, [locked], frame_steps=[0])
    assert "animations" in gltf
    assert len(gltf["animations"][0]["channels"]) > 0
