from __future__ import annotations
from typing import Any
from .config import MECANIM_BONES

LEFT_BONES = {
    "LeftShoulder", "LeftUpperArm", "LeftLowerArm", "LeftHand",
    "LeftUpperLeg", "LeftLowerLeg", "LeftFoot",
}
RIGHT_BONES = {
    "RightShoulder", "RightUpperArm", "RightLowerArm", "RightHand",
    "RightUpperLeg", "RightLowerLeg", "RightFoot",
}
CENTER_BONES = {"Hips", "Spine", "Chest", "Neck", "Head"}

LEFT_TO_RIGHT = {
    "LeftShoulder": "RightShoulder",
    "LeftUpperArm": "RightUpperArm",
    "LeftLowerArm": "RightLowerArm",
    "LeftHand": "RightHand",
    "LeftUpperLeg": "RightUpperLeg",
    "LeftLowerLeg": "RightLowerLeg",
    "LeftFoot": "RightFoot",
}


def lift_to_3d(
    front_2d: dict[str, tuple[float, float]],
    side_2d: dict[str, tuple[float, float]] | None = None,
    user_adjustments_3d: dict[str, tuple[float, float, float]] | None = None,
) -> dict[str, tuple[float, float, float]]:
    if side_2d is None:
        side_2d = front_2d

    points_3d: dict[str, tuple[float, float, float]] = {}

    for bone in MECANIM_BONES:
        front_coords = front_2d.get(bone)
        side_coords = side_2d.get(bone)

        if front_coords is None and side_coords is None:
            continue

        fx = front_coords[0] if front_coords is not None else 0.5
        fy_front = front_coords[1] if front_coords is not None else 0.5
        sx = side_coords[0] if side_coords is not None else 0.5
        fy_side = side_coords[1] if side_coords is not None else 0.5

        y_final = (fy_front + fy_side) / 2.0

        x = (0.5 - fx) * 2.0
        y = (0.5 - y_final) * 2.0
        z = (sx - 0.5) * 2.0

        points_3d[bone] = (x, y, z)

    if user_adjustments_3d:
        for bone, coords in user_adjustments_3d.items():
            points_3d[bone] = coords

    return points_3d


def apply_symmetry(
    points_3d: dict[str, tuple[float, float, float]],
    primary_side: str = "left",
    enabled: bool = True,
) -> dict[str, tuple[float, float, float]]:
    if not enabled:
        return dict(points_3d)
    result = dict(points_3d)

    if primary_side == "left":
        for left_bone, right_bone in LEFT_TO_RIGHT.items():
            if left_bone in result:
                lx, ly, lz = result[left_bone]
                result[right_bone] = (-lx, ly, -lz)
    elif primary_side == "right":
        right_to_left = {v: k for k, v in LEFT_TO_RIGHT.items()}
        for right_bone, left_bone in right_to_left.items():
            if right_bone in result:
                rx, ry, rz = result[right_bone]
                result[left_bone] = (-rx, ry, -rz)

    return result


def compute_bone_lengths(
    points_3d: dict[str, tuple[float, float, float]],
) -> dict[str, float]:
    import math
    hierarchy = [
        ("Hips", "Spine"),
        ("Spine", "Chest"),
        ("Chest", "Neck"),
        ("Neck", "Head"),
        ("Chest", "LeftShoulder"),
        ("LeftShoulder", "LeftUpperArm"),
        ("LeftUpperArm", "LeftLowerArm"),
        ("LeftLowerArm", "LeftHand"),
        ("Chest", "RightShoulder"),
        ("RightShoulder", "RightUpperArm"),
        ("RightUpperArm", "RightLowerArm"),
        ("RightLowerArm", "RightHand"),
        ("Hips", "LeftUpperLeg"),
        ("LeftUpperLeg", "LeftLowerLeg"),
        ("LeftLowerLeg", "LeftFoot"),
        ("Hips", "RightUpperLeg"),
        ("RightUpperLeg", "RightLowerLeg"),
        ("RightLowerLeg", "RightFoot"),
    ]
    lengths: dict[str, float] = {}
    for parent, child in hierarchy:
        if parent in points_3d and child in points_3d:
            px, py, pz = points_3d[parent]
            cx, cy, cz = points_3d[child]
            d = math.sqrt((cx - px) ** 2 + (cy - py) ** 2 + (cz - pz) ** 2)
            lengths[f"{parent}→{child}"] = round(d, 6)
    return lengths


def compute_center_of_mass(
    points_3d: dict[str, tuple[float, float, float]],
) -> tuple[float, float, float]:
    if not points_3d:
        return (0.0, 0.0, 0.0)
    xs = [p[0] for p in points_3d.values()]
    ys = [p[1] for p in points_3d.values()]
    zs = [p[2] for p in points_3d.values()]
    return (sum(xs) / len(xs), sum(ys) / len(ys), sum(zs) / len(zs))


def lock_bone_lengths(
    action_pose: dict[str, tuple[float, float, float]],
    rest_lengths: dict[str, float],
    parent_map: dict[str, str] | None = None,
) -> dict[str, tuple[float, float, float]]:
    import math
    if parent_map is None:
        parent_map = {
            "Spine": "Hips", "Chest": "Spine", "Neck": "Chest", "Head": "Neck",
            "LeftShoulder": "Chest", "LeftUpperArm": "LeftShoulder",
            "LeftLowerArm": "LeftUpperArm", "LeftHand": "LeftLowerArm",
            "RightShoulder": "Chest", "RightUpperArm": "RightShoulder",
            "RightLowerArm": "RightUpperArm", "RightHand": "RightLowerArm",
            "LeftUpperLeg": "Hips", "LeftLowerLeg": "LeftUpperLeg", "LeftFoot": "LeftLowerLeg",
            "RightUpperLeg": "Hips", "RightLowerLeg": "RightUpperLeg", "RightFoot": "RightLowerLeg",
        }
    result = dict(action_pose)
    for child, parent in parent_map.items():
        if child not in action_pose or parent not in action_pose:
            continue
        if child not in rest_lengths:
            continue
        target_len = rest_lengths[child]
        if target_len < 1e-8:
            continue
        px, py, pz = result[parent]
        cx, cy, cz = result[child]
        dx, dy, dz = cx - px, cy - py, cz - pz
        current_len = math.sqrt(dx * dx + dy * dy + dz * dz)
        if current_len < 1e-8:
            continue
        scale = target_len / current_len
        result[child] = (
            px + dx * scale,
            py + dy * scale,
            pz + dz * scale,
        )
    return result
