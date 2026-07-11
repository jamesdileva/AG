from __future__ import annotations
from rigging_engine.mesh_builder import compute_smooth_weights, _build_bone_boxes
from rigging_engine.gltf_exporter import BONE_HIERARCHY


def _synthetic_skeleton():
    points = {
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
    return points, {b: i for i, (b, _) in enumerate(BONE_HIERARCHY) if b in points}


def test_smooth_weights_produce_multi_bone_influence():
    points, node_indices = _synthetic_skeleton()
    positions, normals, joints, weights, indices = _build_bone_boxes(
        points, BONE_HIERARCHY, node_indices, 0.08
    )
    assert len(positions) > 0

    new_j, new_w = compute_smooth_weights(positions, joints, weights, points, BONE_HIERARCHY, node_indices)
    num_verts = len(positions) // 3

    assert len(new_j) == num_verts * 4
    assert len(new_w) == num_verts * 4

    blended = 0
    for vi in range(num_verts):
        w4 = new_w[vi*4:vi*4+4]
        if max(w4) < 0.95:
            blended += 1
    assert blended > 0, "Expected some vertices to have blended weights"

    total_weight = sum(new_w[:4])
    assert abs(total_weight - 1.0) < 0.01, f"Vertex 0 weights sum to {total_weight}"
