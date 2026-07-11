from __future__ import annotations
import math
from typing import Any

HAIR_COLORS: dict[str, list[float]] = {
    "black": [0.1, 0.1, 0.1],
    "brown": [0.3, 0.15, 0.05],
    "blonde": [0.85, 0.75, 0.4],
    "red": [0.6, 0.15, 0.05],
    "white": [0.85, 0.85, 0.85],
}


def _sphere(
    center: tuple[float, float, float],
    radius: float,
    joint_idx: int,
    segments: int = 8,
    rings: int = 4,
) -> tuple[list[float], list[float], list[int], list[int], list[float]]:
    positions: list[float] = []
    normals: list[float] = []
    indices: list[int] = []
    joints: list[int] = []
    weights: list[float] = []
    for ring in range(rings + 1):
        phi = math.pi * ring / rings
        for seg in range(segments):
            theta = 2 * math.pi * seg / segments
            x = radius * math.sin(phi) * math.cos(theta)
            y = radius * math.cos(phi)
            z = radius * math.sin(phi) * math.sin(theta)
            positions.extend([center[0] + x, center[1] + y, center[2] + z])
            normals.extend([x / radius, y / radius, z / radius])
            joints.extend([joint_idx, 0, 0, 0])
            weights.extend([1.0, 0.0, 0.0, 0.0])
    for ring in range(rings):
        for seg in range(segments):
            a = ring * segments + seg
            b = a + segments
            next_seg = (seg + 1) % segments
            a_next = ring * segments + next_seg
            b_next = a_next + segments
            indices.extend([a, b, a_next, a_next, b, b_next])
    return positions, normals, indices, joints, weights


def _ellipsoid(
    center: tuple[float, float, float],
    rx: float,
    ry: float,
    rz: float,
    joint_idx: int,
    segments: int = 8,
    rings: int = 4,
) -> tuple[list[float], list[float], list[int], list[int], list[float]]:
    positions: list[float] = []
    normals: list[float] = []
    indices: list[int] = []
    joints: list[int] = []
    weights: list[float] = []
    for ring in range(rings + 1):
        phi = math.pi * ring / rings
        for seg in range(segments):
            theta = 2 * math.pi * seg / segments
            x = rx * math.sin(phi) * math.cos(theta)
            y = ry * math.cos(phi)
            z = rz * math.sin(phi) * math.sin(theta)
            nx = math.sin(phi) * math.cos(theta) / rx if rx > 0 else 0
            ny = math.cos(phi) / ry if ry > 0 else 0
            nz = math.sin(phi) * math.sin(theta) / rz if rz > 0 else 0
            nm = math.sqrt(nx * nx + ny * ny + nz * nz)
            if nm > 1e-10:
                nx /= nm; ny /= nm; nz /= nm
            positions.extend([center[0] + x, center[1] + y, center[2] + z])
            normals.extend([nx, ny, nz])
            joints.extend([joint_idx, 0, 0, 0])
            weights.extend([1.0, 0.0, 0.0, 0.0])
    for ring in range(rings):
        for seg in range(segments):
            a = ring * segments + seg
            b = a + segments
            next_seg = (seg + 1) % segments
            a_next = ring * segments + next_seg
            b_next = a_next + segments
            indices.extend([a, b, a_next, a_next, b, b_next])
    return positions, normals, indices, joints, weights


def _build_short_hair(
    head_pos: tuple[float, float, float],
    rx: float,
    ry: float,
    rz: float,
    joint_idx: int,
) -> list[dict[str, Any]]:
    cap_rx = rx * 1.05
    cap_ry = ry * 0.35
    cap_rz = rz * 1.05
    cap_center = (head_pos[0], head_pos[1] + ry * 0.6, head_pos[2])
    p, n, idx, j, w = _ellipsoid(cap_center, cap_rx, cap_ry, cap_rz, joint_idx, 8, 3)
    return [{
        "name": "Hair",
        "positions": p, "normals": n, "indices": idx,
        "joints": j, "weights": w,
        "color": [0.1, 0.1, 0.1],
    }]


def _build_long_hair(
    head_pos: tuple[float, float, float],
    rx: float,
    ry: float,
    rz: float,
    joint_idx: int,
) -> list[dict[str, Any]]:
    cap_rx = rx * 1.05
    cap_ry = ry * 0.35
    cap_rz = rz * 1.1
    cap_center = (head_pos[0], head_pos[1] + ry * 0.55, head_pos[2])
    p, n, idx, j, w = _ellipsoid(cap_center, cap_rx, cap_ry, cap_rz, joint_idx, 8, 3)
    hair_len = ry * 1.2
    tail_rx = rx * 0.5
    tail_rz = rz * 0.5
    tail_center = (head_pos[0], head_pos[1] - ry * 0.3, head_pos[2] - rz * 0.8)
    p2, n2, idx2, j2, w2 = _ellipsoid(
        tail_center, tail_rx, hair_len * 0.5, tail_rz, joint_idx, 6, 4
    )
    idx_offset = len(p) // 3
    p.extend(p2); n.extend(n2); j.extend(j2); w.extend(w2)
    idx.extend(i + idx_offset for i in idx2)
    return [{
        "name": "Hair",
        "positions": p, "normals": n, "indices": idx,
        "joints": j, "weights": w,
        "color": [0.1, 0.1, 0.1],
    }]


def _build_ponytail(
    head_pos: tuple[float, float, float],
    rx: float,
    ry: float,
    rz: float,
    joint_idx: int,
) -> list[dict[str, Any]]:
    cap_rx = rx * 1.05
    cap_ry = ry * 0.35
    cap_rz = rz * 1.05
    cap_center = (head_pos[0], head_pos[1] + ry * 0.55, head_pos[2])
    p, n, idx, j, w = _ellipsoid(cap_center, cap_rx, cap_ry, cap_rz, joint_idx, 8, 3)

    bun_r = rx * 0.3
    bun_center = (head_pos[0], head_pos[1] + ry * 0.2, head_pos[2] - rz * 0.6)
    p2, n2, idx2, j2, w2 = _sphere(bun_center, bun_r, joint_idx, 6, 3)
    idx_offset = len(p) // 3
    p.extend(p2); n.extend(n2); j.extend(j2); w.extend(w2)
    idx.extend(i + idx_offset for i in idx2)

    tail_rx = rx * 0.25
    tail_rz = rz * 0.25
    tail_len = ry * 0.8
    tail_center = (head_pos[0], head_pos[1] - ry * 0.1, head_pos[2] - rz * 0.8)
    p3, n3, idx3, j3, w3 = _ellipsoid(
        tail_center, tail_rx, tail_len * 0.5, tail_rz, joint_idx, 6, 3
    )
    idx_offset = len(p) // 3
    p.extend(p3); n.extend(n3); j.extend(j3); w.extend(w3)
    idx.extend(i + idx_offset for i in idx3)

    return [{
        "name": "Hair",
        "positions": p, "normals": n, "indices": idx,
        "joints": j, "weights": w,
        "color": [0.1, 0.1, 0.1],
    }]


def build_hair_meshes(
    rest_skeleton: dict[str, tuple[float, float, float]],
    bone_hierarchy: list[tuple[str, str | None]],
    node_indices: dict[str, int],
    hair_style: str = "short",
    hair_color: str = "black",
    thickness_ratio: float = 0.08,
) -> list[dict[str, Any]]:
    if "Head" not in rest_skeleton or "Head" not in node_indices:
        return []

    head_pos = rest_skeleton["Head"]
    joint_idx = node_indices["Head"]

    parent = None
    for b, p in bone_hierarchy:
        if b == "Head":
            parent = p
            break

    if parent and parent in rest_skeleton:
        pp = rest_skeleton[parent]
        dx = head_pos[0] - pp[0]; dy = head_pos[1] - pp[1]; dz = head_pos[2] - pp[2]
        bone_len = math.sqrt(dx * dx + dy * dy + dz * dz)
    else:
        bone_len = 0.15
    r = max(bone_len * 0.4, 0.04)

    rx = r
    ry = r * 1.1
    rz = r * 0.85

    color = HAIR_COLORS.get(hair_color, HAIR_COLORS["black"])

    builders = {
        "short": _build_short_hair,
        "long": _build_long_hair,
        "ponytail": _build_ponytail,
    }

    builder = builders.get(hair_style, _build_short_hair)
    meshes = builder(head_pos, rx, ry, rz, joint_idx)
    for m in meshes:
        m["color"] = color
    return meshes
