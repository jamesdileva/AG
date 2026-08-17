from __future__ import annotations
import math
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
    angle_seams: bool = True,
) -> list[float]:
    nv = len(positions) // 3
    if nv == 0:
        return []

    pos_arr = np.array(positions, dtype=float).reshape(-1, 3)
    nrm_arr = np.array(normals, dtype=float).reshape(-1, 3) if normals and len(normals) == nv * 3 else None
    idx_arr = np.array(indices, dtype=int).reshape(-1, 3) if indices else None

    islands: list[np.ndarray] = []

    # Group by bone first (handles disconnected mesh topology).
    if joints and weights:
        bone_ids = _assign_primary_bones(nv, joints, weights)
        bone_islands = _unwrap_per_bone(pos_arr, bone_ids)
    else:
        bone_islands = [unwrap_cylindrical(pos_arr)]

    # Further split bone islands at angle-based seams for better distortion.
    if angle_seams and nrm_arr is not None and idx_arr is not None:
        seams = _detect_seams(pos_arr, idx_arr, nrm_arr)
        for bone_uv in bone_islands:
            sub = _split_island_at_seams(bone_uv, seams, idx_arr)
            islands.extend(sub)
    else:
        islands = bone_islands

    packed_uvs = _pack_islands(islands, nv, resolution)
    return packed_uvs


def _detect_seams(
    positions: np.ndarray,
    indices: np.ndarray,
    normals: np.ndarray,
    angle_threshold: float = math.radians(40),
) -> set[tuple[int, int]]:
    """Identify edges where adjacent face normals exceed the threshold.

    Returns a set of (min_vert, max_vert) tuples representing edges that
    should be cut (seams) for UV unwrapping.
    """
    num_faces = indices.shape[0]
    # Build edge → face map: each undirected edge → list of face indices
    edge_faces: dict[tuple[int, int], list[int]] = {}
    for fi in range(num_faces):
        a, b, c = int(indices[fi, 0]), int(indices[fi, 1]), int(indices[fi, 2])
        for e in ((min(a, b), max(a, b)), (min(b, c), max(b, c)), (min(c, a), max(c, a))):
            edge_faces.setdefault(e, []).append(fi)

    seams: set[tuple[int, int]] = set()
    for edge, faces in edge_faces.items():
        if len(faces) != 2:
            seams.add(edge)
            continue
        f0, f1 = faces
        n0 = normals[indices[f0].astype(int)].mean(axis=0)
        n1 = normals[indices[f1].astype(int)].mean(axis=0)
        n0n = np.linalg.norm(n0)
        n1n = np.linalg.norm(n1)
        if n0n > 1e-8 and n1n > 1e-8:
            cos_a = np.dot(n0, n1) / (n0n * n1n)
            cos_a = max(-1.0, min(1.0, cos_a))
            angle = math.acos(cos_a)
            if angle > angle_threshold:
                seams.add(edge)
    return seams


def _split_island_at_seams(
    island_uv: np.ndarray,
    seams: set[tuple[int, int]],
    indices: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Split one bone island into sub-islands by cutting at seam edges.

    Uses triangle ``indices`` to determine connectivity and ``seams`` as
    cut edges. Verts NOT in this island have UV.x == -1.
    """
    mask = island_uv[:, 0] >= 0
    vert_ids = np.where(mask)[0]
    if len(vert_ids) < 4 or indices is None:
        return [island_uv]

    id_set = set(int(v) for v in vert_ids)
    adj: dict[int, set[int]] = {v: set() for v in id_set}
    num_faces = indices.shape[0]
    for fi in range(num_faces):
        a, b, c = int(indices[fi, 0]), int(indices[fi, 1]), int(indices[fi, 2])
        for e in ((a, b), (b, c), (c, a)):
            if e[0] not in id_set or e[1] not in id_set:
                continue
            emin, emax = (e[0], e[1]) if e[0] < e[1] else (e[1], e[0])
            if (emin, emax) not in seams:
                adj[e[0]].add(e[1])
                adj[e[1]].add(e[0])

    visited: set[int] = set()
    components: list[list[int]] = []
    for v in sorted(id_set):
        if v in visited:
            continue
        stack = [v]
        comp: list[int] = []
        while stack:
            cv = stack.pop()
            if cv in visited:
                continue
            visited.add(cv)
            comp.append(cv)
            for nb in adj.get(cv, set()):
                if nb not in visited:
                    stack.append(nb)
        if len(comp) >= 3:
            components.append(comp)

    if len(components) <= 1:
        return [island_uv]

    result: list[np.ndarray] = []
    for comp in components:
        new_uv = np.full_like(island_uv, -1.0)
        idx = np.array(comp)
        new_uv[idx] = island_uv[idx]
        result.append(new_uv)
    return result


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
