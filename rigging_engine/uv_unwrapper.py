from __future__ import annotations
import math
import struct
from typing import Any

import numpy as np

TEXTURE_RESOLUTION = 2048


def unwrap_mesh(
    positions: list[float],
    normals: list[float] | None = None,
    joints: list[int] | None = None,
    weights: list[float] | None = None,
    indices: list[int] | None = None,
    resolution: int = TEXTURE_RESOLUTION,
) -> list[float]:
    nv = len(positions) // 3
    if nv == 0:
        return []

    pos_arr = np.array(positions, dtype=float).reshape(-1, 3)

    if joints and weights:
        bone_ids = _assign_primary_bones(nv, joints, weights)
        islands = _unwrap_per_bone(pos_arr, bone_ids)
    else:
        islands = [unwrap_cylindrical(pos_arr)]

    packed_uvs = _pack_islands(islands, nv, resolution)
    return packed_uvs


def _assign_primary_bones(
    num_verts: int,
    joints: list[int],
    weights: list[float],
) -> list[int]:
    bone_ids: list[int] = []
    for vi in range(num_verts):
        base = vi * 4
        best_w = -1.0
        best_b = 0
        for j in range(4):
            w = weights[base + j]
            if w > best_w:
                best_w = w
                best_b = joints[base + j]
        bone_ids.append(best_b)
    return bone_ids


def unwrap_cylindrical(
    positions: np.ndarray,
    centre: np.ndarray | None = None,
    axis: np.ndarray | None = None,
) -> np.ndarray:
    if centre is None:
        centre = positions.mean(axis=0)
    if axis is None:
        axis = np.array([0.0, 1.0, 0.0])

    local = positions - centre
    up = axis / np.linalg.norm(axis)
    ref = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(up, ref)) > 0.99:
        ref = np.array([0.0, 0.0, 1.0])
    right = np.cross(up, ref)
    right /= np.linalg.norm(right)
    forward = np.cross(right, up)

    local_x = np.dot(local, right)
    local_z = np.dot(local, forward)
    local_y = np.dot(local, up)

    u = np.arctan2(local_x, local_z) / (2 * math.pi) + 0.5

    y_min = local_y.min()
    y_range = local_y.max() - y_min
    if y_range < 1e-8:
        v = np.full_like(local_y, 0.5)
    else:
        v = (local_y - y_min) / y_range

    u = np.clip(u, 0.0, 1.0)
    v = np.clip(v, 0.0, 1.0)

    return np.column_stack([u, v])


def _unwrap_per_bone(
    positions: np.ndarray,
    bone_ids: list[int],
) -> list[np.ndarray]:
    nv = positions.shape[0]
    bone_sets: dict[int, list[int]] = {}
    for vi, bi in enumerate(bone_ids):
        bone_sets.setdefault(bi, []).append(vi)

    islands: list[np.ndarray] = []
    for bi, verts in bone_sets.items():
        if len(verts) < 3:
            continue
        idx = np.array(verts)
        cluster = positions[idx]
        axis = _cluster_axis(cluster)
        centre = cluster.mean(axis=0)
        uvs = unwrap_cylindrical(cluster, centre=centre, axis=axis)
        full = np.full((nv, 2), -1.0, dtype=float)
        full[idx] = uvs
        islands.append(full)
    return islands


def _cluster_axis(points: np.ndarray) -> np.ndarray:
    if points.shape[0] < 3:
        return np.array([0.0, 1.0, 0.0])
    centred = points - points.mean(axis=0)
    cov = centred.T @ centred
    evals, evecs = np.linalg.eigh(cov)
    primary = evecs[:, np.argmax(evals)]
    if primary[1] < 0:
        primary = -primary
    return primary


def _pack_islands(
    islands: list[np.ndarray],
    num_verts: int,
    resolution: int = TEXTURE_RESOLUTION,
) -> list[float]:
    if not islands:
        return [0.0, 0.0] * num_verts

    n_islands = len(islands)
    cols = int(math.ceil(math.sqrt(n_islands)))
    rows = int(math.ceil(n_islands / cols))
    tile_w = 1.0 / cols
    tile_h = 1.0 / rows

    result = np.full((num_verts, 2), 0.5, dtype=float)

    for i, island in enumerate(islands):
        mask = island[:, 0] >= 0
        if not mask.any():
            continue

        col = i % cols
        row = i // cols
        ox = col * tile_w
        oy = row * tile_h

        u = island[mask, 0]
        v = island[mask, 1]

        u_min = u.min()
        u_range = u.max() - u_min
        if u_range < 1e-8:
            u_range = 1.0
        v_min = v.min()
        v_range = v.max() - v_min
        if v_range < 1e-8:
            v_range = 1.0

        margin = 0.02
        u_packed = ox + (u - u_min) / u_range * (tile_w - margin * 2 / cols) + margin / cols
        v_packed = oy + (v - v_min) / v_range * (tile_h - margin * 2 / rows) + margin / rows

        result[mask, 0] = np.clip(u_packed, 0.0, 1.0)
        result[mask, 1] = np.clip(v_packed, 0.0, 1.0)

    return result.flatten().tolist()
