from __future__ import annotations
import math
import numpy as np


def refine_body_proportions(
    skeleton_3d: dict[str, tuple[float, float, float]],
    front_2d: dict[str, tuple[float, float]] | None = None,
    side_2d: dict[str, tuple[float, float]] | None = None,
) -> dict[str, tuple[float, float, float]]:
    if front_2d is None:
        return skeleton_3d

    result = dict(skeleton_3d)

    h = _compute_2d_height(front_2d)
    if h < 1e-6:
        return result

    ratios = _compute_proportion_ratios(front_2d)
    _adjust_torso(result, ratios, h)
    _adjust_arms(result, ratios, h)
    _adjust_legs(result, ratios, h)

    return result


def _compute_2d_height(front_2d: dict[str, tuple[float, float]]) -> float:
    top = front_2d.get("Head", (0.5, 0.1))[1]
    bot = front_2d.get("LeftFoot", (0.5, 0.9))[1]
    return abs(bot - top)


def _compute_proportion_ratios(front_2d: dict[str, tuple[float, float]]) -> dict[str, float]:
    def _bone_len(a: str, b: str) -> float:
        if a not in front_2d or b not in front_2d:
            return 0.0
        ax, ay = front_2d[a]
        bx, by = front_2d[b]
        return math.sqrt((ax-bx)**2 + (ay-by)**2)

    torso = _bone_len("Hips", "Neck")
    upper_arm = (_bone_len("LeftShoulder", "LeftUpperArm") + _bone_len("RightShoulder", "RightUpperArm")) * 0.5
    lower_arm = (_bone_len("LeftUpperArm", "LeftLowerArm") + _bone_len("RightUpperArm", "RightLowerArm")) * 0.5
    upper_leg = (_bone_len("LeftUpperLeg", "LeftLowerLeg") + _bone_len("RightUpperLeg", "RightLowerLeg")) * 0.5
    lower_leg = (_bone_len("LeftLowerLeg", "LeftFoot") + _bone_len("RightLowerLeg", "RightFoot")) * 0.5
    shoulder_w = abs(front_2d.get("LeftShoulder", (0.3, 0.5))[0] - front_2d.get("RightShoulder", (0.7, 0.5))[0])
    hip_w = abs(front_2d.get("LeftUpperLeg", (0.4, 0.6))[0] - front_2d.get("RightUpperLeg", (0.6, 0.6))[0])

    return {
        "torso": torso,
        "upper_arm": upper_arm,
        "lower_arm": lower_arm,
        "upper_leg": upper_leg,
        "lower_leg": lower_leg,
        "shoulder_w": shoulder_w,
        "hip_w": hip_w,
    }


def _adjust_torso(skel: dict, ratios: dict, h: float):
    ref_torso = 0.25 * h
    if ratios["torso"] < 1e-6:
        return
    scale = ratios["torso"] / max(ref_torso, 1e-6)
    for bone in ("Spine", "Chest", "Neck"):
        if bone in skel and "Hips" in skel:
            hx, hy, hz = skel["Hips"]
            bx, by, bz = skel[bone]
            skel[bone] = (
                hx + (bx - hx) * scale,
                hy + (by - hy) * scale,
                hz + (bz - hz) * scale,
            )


def _adjust_arms(skel: dict, ratios: dict, h: float):
    ref_upper = 0.18 * h
    ref_lower = 0.15 * h
    if ratios["upper_arm"] < 1e-6 or ratios["lower_arm"] < 1e-6:
        return
    upper_scale = ratios["upper_arm"] / max(ref_upper, 1e-6)
    lower_scale = ratios["lower_arm"] / max(ref_lower, 1e-6)
    for side, shoulder, upper, lower, hand in [
        ("L", "LeftShoulder", "LeftUpperArm", "LeftLowerArm", "LeftHand"),
        ("R", "RightShoulder", "RightUpperArm", "RightLowerArm", "RightHand"),
    ]:
        if upper not in skel or shoulder not in skel or lower not in skel:
            continue
        sx, sy, sz = skel[shoulder]
        ux, uy, uz = skel[upper]
        lx, ly, lz = skel[lower]
        skel[upper] = (
            sx + (ux - sx) * upper_scale,
            sy + (uy - sy) * upper_scale,
            sz + (uz - sz) * upper_scale,
        )
        ux2, uy2, uz2 = skel[upper]
        if hand in skel:
            hx, hy, hz = skel[hand]
            skel[hand] = (
                ux2 + (hx - ux2) * lower_scale,
                uy2 + (hy - uy2) * lower_scale,
                uz2 + (hz - uz2) * lower_scale,
            )
        skel[lower] = (
            ux2 + (lx - ux2) * lower_scale,
            uy2 + (ly - uy2) * lower_scale,
            uz2 + (lz - uz2) * lower_scale,
        )


def _adjust_legs(skel: dict, ratios: dict, h: float):
    ref_upper = 0.22 * h
    ref_lower = 0.2 * h
    if ratios["upper_leg"] < 1e-6 or ratios["lower_leg"] < 1e-6:
        return
    upper_scale = ratios["upper_leg"] / max(ref_upper, 1e-6)
    lower_scale = ratios["lower_leg"] / max(ref_lower, 1e-6)
    for side, upper, lower, foot in [
        ("L", "LeftUpperLeg", "LeftLowerLeg", "LeftFoot"),
        ("R", "RightUpperLeg", "RightLowerLeg", "RightFoot"),
    ]:
        if upper not in skel or "Hips" not in skel or lower not in skel:
            continue
        hx, hy, hz = skel["Hips"]
        ux, uy, uz = skel[upper]
        lx, ly, lz = skel[lower]
        skel[upper] = (
            hx + (ux - hx) * upper_scale,
            hy + (uy - hy) * upper_scale,
            hz + (uz - hz) * upper_scale,
        )
        ux2, uy2, uz2 = skel[upper]
        if foot in skel:
            fx, fy, fz = skel[foot]
            skel[foot] = (
                ux2 + (fx - ux2) * lower_scale,
                uy2 + (fy - uy2) * lower_scale,
                uz2 + (fz - uz2) * lower_scale,
            )
        skel[lower] = (
            ux2 + (lx - ux2) * lower_scale,
            uy2 + (ly - uy2) * lower_scale,
            uz2 + (lz - uz2) * lower_scale,
        )


def refine_shoulder_width(
    skeleton_3d: dict[str, tuple[float, float, float]],
    front_2d: dict[str, tuple[float, float]] | None = None,
) -> dict[str, tuple[float, float, float]]:
    if front_2d is None:
        return skeleton_3d
    if "LeftShoulder" not in front_2d or "RightShoulder" not in front_2d:
        return skeleton_3d
    if "LeftShoulder" not in skeleton_3d or "RightShoulder" not in skeleton_3d:
        return skeleton_3d

    img_sw = abs(front_2d["RightShoulder"][0] - front_2d["LeftShoulder"][0])
    model_sw = abs(skeleton_3d["RightShoulder"][0] - skeleton_3d["LeftShoulder"][0])
    if model_sw < 1e-6 or img_sw < 1e-6:
        return skeleton_3d

    scale = img_sw / model_sw
    result = dict(skeleton_3d)
    for bn in ("LeftShoulder", "RightShoulder", "LeftUpperArm", "RightUpperArm",
               "LeftLowerArm", "RightLowerArm", "LeftHand", "RightHand"):
        if bn not in result:
            continue
        x, y, z = result[bn]
        result[bn] = (x * scale, y, z * scale)
    return result


def refine_face_from_landmarks(
    image: np.ndarray | None = None,
    face_meshes: list[dict] | None = None,
) -> list[dict] | None:
    if image is None or face_meshes is None:
        return face_meshes
    return face_meshes
