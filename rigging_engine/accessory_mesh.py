from __future__ import annotations
import math
from typing import Any

ACCESSORY_COLORS: dict[str, list[float]] = {
    "backpack": [0.2, 0.4, 0.2],
    "glasses": [0.3, 0.3, 0.3],
}


def _box(
    center: tuple[float, float, float],
    sx: float, sy: float, sz: float,
    joint_idx: int,
) -> tuple[list[float], list[float], list[int], list[int], list[float]]:
    hx, hy, hz = sx / 2, sy / 2, sz / 2
    verts = [
        (-hx, -hy, -hz), ( hx, -hy, -hz), ( hx,  hy, -hz), (-hx,  hy, -hz),
        (-hx, -hy,  hz), ( hx, -hy,  hz), ( hx,  hy,  hz), (-hx,  hy,  hz),
    ]
    verts = [(center[0] + v[0], center[1] + v[1], center[2] + v[2]) for v in verts]
    faces = [
        (0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1),
        (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0),
    ]
    face_normals = [
        (0, 0, -1), (0, 0, 1), (-1, 0, 0),
        (1, 0, 0), (0, 1, 0), (0, -1, 0),
    ]
    positions: list[float] = []
    normals: list[float] = []
    indices: list[int] = []
    joints: list[int] = []
    weights: list[float] = []
    base = 0
    for fi, (f0, f1, f2, f3) in enumerate(faces):
        nx, ny, nz = face_normals[fi]
        for vi in (f0, f1, f2, f3):
            positions.extend(verts[vi])
            normals.extend([nx, ny, nz])
            joints.extend([joint_idx, 0, 0, 0])
            weights.extend([1.0, 0.0, 0.0, 0.0])
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3])
        base += 4
    return positions, normals, indices, joints, weights


def build_accessory_meshes(
    rest_skeleton: dict[str, tuple[float, float, float]],
    bone_hierarchy: list[tuple[str, str | None]],
    node_indices: dict[str, int],
    character_dna: dict | None = None,
    thickness_ratio: float = 0.08,
) -> list[dict[str, Any]]:
    if character_dna is None:
        return []

    accessories = character_dna.get("accessories", {})
    meshes: list[dict[str, Any]] = []

    # Scale accessory mass with body thickness (body_type) so they stay
    # proportionate to the remodeled body.
    size_scale = thickness_ratio / 0.08

    if accessories.get("backpack") and "Chest" in rest_skeleton and "Chest" in node_indices:
        pos = rest_skeleton["Chest"]
        joint_idx = node_indices["Chest"]
        bl = 0.12 * size_scale
        sx, sy, sz = bl * 1.5, bl * 1.8, bl * 0.8
        center = (pos[0], pos[1] + sy * 0.3, pos[2] - sz * 0.7)
        p, n, idx, j, w = _box(center, sx, sy, sz, joint_idx)
        meshes.append({"name": "Backpack", "positions": p, "normals": n, "indices": idx, "joints": j, "weights": w, "color": ACCESSORY_COLORS["backpack"], "material": "accessory"})

    if accessories.get("glasses") and "Head" in rest_skeleton and "Head" in node_indices:
        hp = rest_skeleton["Head"]
        joint_idx = node_indices["Head"]
        parent = None
        for b, p in bone_hierarchy:
            if b == "Head": parent = p; break
        if parent and parent in rest_skeleton:
            pp = rest_skeleton[parent]
            bl = math.sqrt((hp[0]-pp[0])**2 + (hp[1]-pp[1])**2 + (hp[2]-pp[2])**2)
        else:
            bl = 0.15 * size_scale
        r = max(bl * 0.3, 0.04) * (0.6 + 0.4 * size_scale)
        rx, ry, rz = r, r * 1.1, r * 0.85
        eye_x = rx * 0.28
        eye_y = ry * 0.15
        lens_z = rz * 0.9
        frame_r = rx * 0.04
        lens_rx = rx * 0.2
        lens_ry = ry * 0.1

        for side_x in (-eye_x, eye_x):
            cx = hp[0] + side_x
            cy = hp[1] + eye_y
            cz = hp[2] + lens_z
            p, n, idx, j, w = _box((cx, cy, cz), lens_rx * 2, lens_ry * 2, frame_r, joint_idx)
            meshes.append({"name": "GlassesLens", "positions": p, "normals": n, "indices": idx, "joints": j, "weights": w, "color": [0.7, 0.7, 0.8], "material": "accessory"})

    return meshes
