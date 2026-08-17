from __future__ import annotations
from typing import Any

MIDLINE_BONES = frozenset({
    "Hips", "Spine", "Chest", "UpperChest", "Neck", "Head", "Jaw",
    "LeftEye", "RightEye",
})


def classify_joints(
    points_3d: dict[str, tuple[float, float, float]],
    epsilon: float = 0.005,
) -> dict[str, dict[str, tuple[float, float, float]]]:
    left: dict[str, tuple[float, float, float]] = {}
    right: dict[str, tuple[float, float, float]] = {}
    middle: dict[str, tuple[float, float, float]] = {}
    for name, (x, y, z) in points_3d.items():
        lower = name.lower()
        if lower.startswith("left"):
            left[name] = (x, y, z)
        elif lower.startswith("right"):
            right[name] = (x, y, z)
        elif name in MIDLINE_BONES:
            middle[name] = (x, y, z)
        else:
            if abs(x) <= epsilon:
                middle[name] = (x, y, z)
            elif x < -epsilon:
                left[name] = (x, y, z)
            else:
                right[name] = (x, y, z)
    return {"left": left, "right": right, "middle": middle}


def validate_symmetry(
    points_3d: dict[str, tuple[float, float, float]],
    epsilon: float = 0.005,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "status": "PASSED",
        "errors": [],
        "left_count": 0,
        "right_count": 0,
        "middle_count": 0,
        "paired": [],
        "unpaired_left": [],
        "unpaired_right": [],
        "spatial_warnings": [],
        "center_offset": 0.0,
    }
    classified = classify_joints(points_3d, epsilon)
    left = classified["left"]
    right = classified["right"]
    middle = classified["middle"]

    report["left_count"] = len(left)
    report["right_count"] = len(right)
    report["middle_count"] = len(middle)

    # Compute center X offset from midline bones
    mid_xs = [x for _, (x, _, _) in middle.items()]
    center_offset = sum(mid_xs) / len(mid_xs) if mid_xs else 0.0
    report["center_offset"] = center_offset

    def _spatial_side(x: float, eps: float, offset: float = 0.0) -> str:
        cx = x - offset
        if abs(cx) <= eps:
            return "middle"
        return "right" if cx > eps else "left"

    for l_name, (lx, ly, lz) in left.items():
        side = _spatial_side(lx, epsilon, center_offset)
        if side != "left":
            report["spatial_warnings"].append(
                f"'{l_name}' at x={lx:.4f} is spatially '{side}' "
                f"(expected 'left')"
            )

    for r_name, (rx, ry, rz) in right.items():
        side = _spatial_side(rx, epsilon, center_offset)
        if side != "right":
            report["spatial_warnings"].append(
                f"'{r_name}' at x={rx:.4f} is spatially '{side}' "
                f"(expected 'right')"
            )

    for m_name, (mx, my, mz) in middle.items():
        side = _spatial_side(mx, epsilon, center_offset)
        if side != "middle":
            report["spatial_warnings"].append(
                f"'{m_name}' at x={mx:.4f} is spatially '{side}' "
                f"(expected 'middle', center_offset={center_offset:.4f})"
            )

    def _strip_side(name: str) -> str:
        lower = name.lower()
        for prefix in ("left", "right"):
            if lower.startswith(prefix) and len(name) > len(prefix):
                return name[len(prefix):]
        for suffix in ("_l", "_r", "_left", "_right"):
            if lower.endswith(suffix) and len(name) > len(suffix):
                return name[:-len(suffix)]
        return name

    used_right: set[str] = set()
    for l_name, (lx, ly, lz) in left.items():
        stem = _strip_side(l_name)
        r_name: str | None = None
        for candidate in right:
            if candidate in used_right:
                continue
            if _strip_side(candidate) == stem:
                r_name = candidate
                break
        if r_name is None:
            right_list = [c for c in right if c not in used_right]
            if right_list:
                r_name = right_list[0]
        if r_name is not None:
            used_right.add(r_name)
            rx, ry, rz = right[r_name]
            mirror_err = abs(lx + rx)
            report["paired"].append({
                "left": l_name,
                "right": r_name,
                "y_error": abs(ly - ry),
                "z_error": abs(lz + rz),
                "mirror_error": mirror_err,
            })
            if mirror_err > epsilon or abs(ly - ry) > epsilon or abs(lz + rz) > epsilon:
                if report["status"] == "PASSED":
                    report["status"] = "WARNING"
                report["errors"].append(
                    f"Mirror mismatch: {l_name} ↔ {r_name}: "
                    f"dy={abs(ly - ry):.4f} dz={abs(lz + rz):.4f} mx={mirror_err:.4f}"
                )
        else:
            report["unpaired_left"].append(l_name)
            report["status"] = "FAILED"
            report["errors"].append(f"No matching right joint for: {l_name}")

    for r_name in right:
        if r_name not in used_right:
            report["unpaired_right"].append(r_name)
            report["status"] = "FAILED"
            report["errors"].append(f"No matching left joint for: {r_name}")

    if report["spatial_warnings"] and report["status"] == "PASSED":
        report["status"] = "WARNING"

    return report


def count_bones_per_group(
    points_3d: dict[str, tuple[float, float, float]],
) -> dict[str, int]:
    groups: dict[str, int] = {}
    for name in points_3d:
        name_lower = name.lower()
        if "spine" in name_lower or "chest" in name_lower:
            group = "spine"
        elif "head" in name_lower or "neck" in name_lower:
            group = "head"
        elif "arm" in name_lower and "upper" in name_lower and "left" in name_lower:
            group = "left_upper_arm"
        elif "arm" in name_lower and "lower" in name_lower and "left" in name_lower:
            group = "left_lower_arm"
        elif "hand" in name_lower and "left" in name_lower:
            group = "left_hand"
        elif "arm" in name_lower and "upper" in name_lower and "right" in name_lower:
            group = "right_upper_arm"
        elif "arm" in name_lower and "lower" in name_lower and "right" in name_lower:
            group = "right_lower_arm"
        elif "hand" in name_lower and "right" in name_lower:
            group = "right_hand"
        elif "leg" in name_lower and "upper" in name_lower and "left" in name_lower:
            group = "left_upper_leg"
        elif "leg" in name_lower and "lower" in name_lower and "left" in name_lower:
            group = "left_lower_leg"
        elif "foot" in name_lower and "left" in name_lower:
            group = "left_foot"
        elif "leg" in name_lower and "upper" in name_lower and "right" in name_lower:
            group = "right_upper_leg"
        elif "leg" in name_lower and "lower" in name_lower and "right" in name_lower:
            group = "right_lower_leg"
        elif "foot" in name_lower and "right" in name_lower:
            group = "right_foot"
        else:
            group = "other"
        groups[group] = groups.get(group, 0) + 1
    return groups
