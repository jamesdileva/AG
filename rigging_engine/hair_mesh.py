from __future__ import annotations
import math
from typing import Any

import numpy as np

HAIR_COLORS: dict[str, list[float]] = {
    "black": [0.1, 0.1, 0.1],
    "brown": [0.3, 0.15, 0.05],
    "blonde": [0.85, 0.75, 0.4],
    "red": [0.6, 0.15, 0.05],
    "white": [0.85, 0.85, 0.85],
}


def _strand(
    p0: tuple[float, float, float],
    direction: tuple[float, float, float],
    length: float,
    width: float,
    segs: int,
    joint_idx: int,
    curl: float = 0.0,
    radial: int = 7,
) -> tuple[list[float], list[float], list[int], list[int], list[float]]:
    """Build one tapered hair strand as a thin tube following a slightly curved
    path (reads as hair, not a spike). Returns the 5-tuple
    ``(positions, normals, indices, joints, weights)``."""
    positions: list[float] = []
    normals: list[float] = []
    indices: list[int] = []
    joints: list[int] = []
    weights: list[float] = []

    dir_v = np.array(direction, dtype=float)
    dnm = np.linalg.norm(dir_v)
    if dnm < 1e-8:
        dir_v = np.array([0.0, 1.0, 0.0])
    else:
        dir_v = dir_v / dnm
    # Build an orthonormal basis around the strand direction.
    ref = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(dir_v, ref)) > 0.9:
        ref = np.array([1.0, 0.0, 0.0])
    side = np.cross(dir_v, ref)
    sm = np.linalg.norm(side)
    side = side / sm if sm > 1e-8 else np.array([1.0, 0.0, 0.0])
    up = np.cross(side, dir_v)
    um = np.linalg.norm(up)
    up = up / um if um > 1e-8 else np.array([0.0, 1.0, 0.0])

    p0v = np.array(p0, dtype=float)
    gravity = np.array([0.0, -1.0, 0.0])
    curve_axis = np.cross(dir_v, gravity)
    cm = np.linalg.norm(curve_axis)
    if cm > 1e-8:
        curve_axis = curve_axis / cm
        curve_angle = curl * length
    else:
        curve_axis = np.array([0.0, 0.0, 1.0])
        curve_angle = 0.0

    def _point_at(s: float) -> np.ndarray:
        ang = curve_angle * s
        d = (math.cos(ang) * dir_v + math.sin(ang) * curve_axis) * (length * s)
        return p0v + d + gravity * (0.5 * 9.8 * (length * s) ** 2 * 0.004)

    prev: np.ndarray | None = None
    for i in range(segs + 1):
        s = i / segs
        pt = _point_at(s)
        if prev is not None:
            tang = pt - prev
        else:
            tang = pt - p0v
        tm = np.linalg.norm(tang)
        tang = tang / tm if tm > 1e-8 else dir_v
        # Re-orthogonalize the cross-section frame along the (possibly curved) tangent.
        side_i = np.cross(tang, up)
        if np.linalg.norm(side_i) < 1e-8:
            side_i = side
        side_i = side_i / np.linalg.norm(side_i)
        up_i = np.cross(side_i, tang)
        up_i = up_i / np.linalg.norm(up_i)
        rad = max(0.0, width * (1.0 - 0.4 * s)) * 0.5
        base = len(positions) // 3
        ring: list[int] = []
        for k in range(radial):
            a = 2.0 * math.pi * k / radial
            ca, sa = math.cos(a), math.sin(a)
            off = side_i * (ca * rad) + up_i * (sa * rad)
            vx, vy, vz = pt + off
            positions.extend([vx, vy, vz])
            # Outward normal = radial direction.
            nrm = off / (np.linalg.norm(off) if np.linalg.norm(off) > 1e-8 else 1.0)
            normals.extend([nrm[0], nrm[1], nrm[2]])
            joints.extend([joint_idx, 0, 0, 0])
            weights.extend([1.0, 0.0, 0.0, 0.0])
            ring.append(base + k)
        if i > 0:
            prev_ring = list(range(base - radial, base))
            for k in range(radial):
                k2 = (k + 1) % radial
                a0, a1 = ring[k], ring[k2]
                b0, b1 = prev_ring[k], prev_ring[k2]
                indices.extend([b0, a0, b1, b1, a0, a1])
        prev = pt
    return positions, normals, indices, joints, weights


def _scalp_points(
    head_pos: tuple[float, float, float],
    rx: float, ry: float, rz: float,
    count: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Sample ``count`` points on the upper hemisphere of the head ellipsoid,
    returning ``(point, outward_normal)`` pairs via fibonacci sphere."""
    pts: list[tuple[np.ndarray, np.ndarray]] = []
    phi = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(count):
        y = 1.0 - (i / max(1, count - 1)) * 1.4  # bias toward top hemisphere
        y = max(-0.1, y)
        r = math.sqrt(max(0.0, 1.0 - y * y))
        theta = phi * i
        sx = math.cos(theta) * r
        sz = math.sin(theta) * r
        local = np.array([sx, y, sz])
        # Map unit-sphere direction to the head ellipsoid surface.
        point = np.array([
            head_pos[0] + local[0] * rx,
            head_pos[1] + local[1] * ry,
            head_pos[2] + local[2] * rz,
        ])
        normal = local  # outward direction (unit)
        pts.append((point, normal))
    return pts


def _hair_cap(
    head_pos: tuple[float, float, float],
    rx: float, ry: float, rz: float,
    thickness: float,
    joint_idx: int,
    lat_min: float = -0.15,
) -> tuple[list[float], list[float], list[int], list[int], list[float]]:
    """Smooth scalp cap hugging the upper hemisphere of the skull, offset
    outward by `thickness`. Reads as a hair mass, not a spiky fan. Returns the
    5-tuple (positions, normals, indices, joints, weights)."""
    positions: list[float] = []
    normals: list[float] = []
    indices: list[int] = []
    joints: list[int] = []
    weights: list[float] = []

    rings = 14
    segs = 22
    # latitude from top (y=1) down to lat_min (just below the ears)
    for ri in range(rings + 1):
        lat = 1.0 - (ri / rings) * (1.0 - lat_min)
        lat = max(lat_min, lat)
        ring_r = math.sqrt(max(0.0, 1.0 - lat * lat))
        base = len(positions) // 3
        for si in range(segs):
            lon = 2.0 * math.pi * si / segs
            lx = ring_r * math.cos(lon)
            lz = ring_r * math.sin(lon)
            ly = lat
            # Outward unit normal on the unit sphere.
            nx, ny, nz = lx, ly, lz
            # Offset outward by hair thickness (in ellipsoid space).
            sx = head_pos[0] + lx * rx + nx * thickness
            sy = head_pos[1] + ly * ry + ny * thickness
            sz = head_pos[2] + lz * rz + nz * thickness
            positions.extend([sx, sy, sz])
            nm = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
            normals.extend([nx / nm, ny / nm, nz / nm])
            joints.extend([joint_idx, 0, 0, 0])
            weights.extend([1.0, 0.0, 0.0, 0.0])
        if ri > 0:
            prev_base = base - segs
            for si in range(segs):
                s2 = (si + 1) % segs
                a0, a1 = base + si, base + s2
                b0, b1 = prev_base + si, prev_base + s2
                indices.extend([b0, a0, b1, b1, a0, a1])
    return positions, normals, indices, joints, weights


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
    # Use the SAME head radius the body + face use (head_radius),
    # so hair roots sit on the real scalp instead of a smaller sphere.
    from .mesh_builder import head_radius
    r = head_radius(bone_len, thickness_ratio)

    rx = r
    ry = r * 1.1
    rz = r * 0.85

    color = HAIR_COLORS.get(hair_color, HAIR_COLORS["black"])

    # "bald" / "none" → no hair at all.
    if hair_style in ("bald", "none", "no_hair"):
        return []

    # Hair thickness (how far the cap sits off the scalp).
    if hair_style == "buzz":
        thickness = r * 0.02
    else:
        thickness = r * 0.06

    cap = _hair_cap(head_pos, rx, ry, rz, thickness, joint_idx, lat_min=-0.18)
    all_p, all_n, all_i, all_j, all_w = cap

    # Long / ponytail: a few flowing strands down the back of the head for
    # stylization (kept modest so the cap still reads as the primary mass).
    if hair_style in ("long", "ponytail"):
        n_strands = 60 if hair_style == "long" else 36
        for k in range(n_strands):
            ang = (k / n_strands) * math.pi * 2.0
            # distribute down the back hemisphere
            base = np.array([
                head_pos[0] + math.cos(ang) * rx * 0.5,
                head_pos[1] - ry * 0.4,
                head_pos[2] - rz * 0.6,
            ])
            p, n, idx, j, w = _strand(
                (base[0], base[1], base[2]),
                (0.0, -1.0, -0.4), r * (1.0 if hair_style == "long" else 0.7),
                r * 0.10, 8, joint_idx, 0.15,
            )
            off = len(all_p) // 3
            all_p.extend(p); all_n.extend(n); all_j.extend(j); all_w.extend(w)
            all_i.extend(i + off for i in idx)

    meshes = [{
        "name": "Hair",
        "positions": all_p, "normals": all_n, "indices": all_i,
        "joints": all_j, "weights": all_w,
        "color": color,
        "material": "hair",
    }]

    # Ponytail: a bundled clump of longer strands at the back of the head.
    if hair_style == "ponytail":
        tail_origin = np.array([head_pos[0], head_pos[1] - ry * 0.2, head_pos[2] - rz * 0.9])
        for k in range(48):
            ang = (k / 48.0) * math.pi * 2.0
            base = tail_origin + np.array([
                math.cos(ang) * r * 0.12, 0.0, math.sin(ang) * r * 0.12])
            p, n, idx, j, w = _strand(
                (base[0], base[1], base[2]),
                (0.0, -1.0, -0.3), r * 1.2, r * 0.09, 9, joint_idx, 0.12,
            )
            off = len(all_p) // 3
            all_p.extend(p); all_n.extend(n); all_j.extend(j); all_w.extend(w)
            all_i.extend(i + off for i in idx)
        meshes[0]["positions"] = all_p
        meshes[0]["normals"] = all_n
        meshes[0]["indices"] = all_i
        meshes[0]["joints"] = all_j
        meshes[0]["weights"] = all_w

    return meshes
