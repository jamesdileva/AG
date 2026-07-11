from __future__ import annotations
import math
from typing import Any

import numpy as np

from .gltf_exporter import BONE_HIERARCHY, MECANIM_REQUIRED_15

TWIST_BONES = {
    "LeftUpperArmTwist", "RightUpperArmTwist",
    "LeftUpperLegTwist", "RightUpperLegTwist",
}


def _squared_dist(p: np.ndarray, q: np.ndarray) -> float:
    return float(np.sum((p - q) ** 2))


def _distance_to_segment(
    p: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
) -> tuple[float, float]:
    ab = b - a
    t = np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12)
    t = max(0.0, min(1.0, t))
    closest = a + t * ab
    dist = float(np.linalg.norm(p - closest))
    return dist, t


def build_segments(
    skeleton: dict[str, tuple[float, float, float]],
    hierarchy: list[tuple[str, str | None]],
) -> list[tuple[str, str, np.ndarray, np.ndarray]]:
    segments: list[tuple[str, str, np.ndarray, np.ndarray]] = []
    for child, parent in hierarchy:
        if parent is None:
            continue
        if child not in skeleton or parent not in skeleton:
            continue
        a = np.array(skeleton[parent], dtype=float)
        b = np.array(skeleton[child], dtype=float)
        length = float(np.linalg.norm(b - a))
        if length < 1e-8:
            continue
        segments.append((parent, child, a, b))
    return segments


def compute_volumetric_joints(
    vertices: np.ndarray,
    skeleton: dict[str, tuple[float, float, float]],
    hierarchy: list[tuple[str, str | None]],
) -> dict[str, tuple[float, float, float]]:
    segments = build_segments(skeleton, hierarchy)
    if not segments:
        return dict(skeleton)

    n_verts = vertices.shape[0]
    adjusted = dict(skeleton)

    for parent_name, child_name, a, b in segments:
        dists = np.zeros(n_verts, dtype=float)
        for vi in range(n_verts):
            d, _ = _distance_to_segment(vertices[vi], a, b)
            dists[vi] = d

        threshold = float(np.percentile(dists, 15.0)) + 0.01
        nearby = dists < threshold
        if np.sum(nearby) < 3:
            nearby = dists < float(np.percentile(dists, 30.0)) + 0.01

        if np.sum(nearby) < 1:
            continue

        centroid = np.mean(vertices[nearby], axis=0)
        ab = b - a
        denom = float(np.dot(ab, ab))
        if denom < 1e-12:
            continue
        t = float(np.dot(centroid - a, ab)) / denom
        t = max(0.0, min(1.0, t))
        fitted = a + t * ab

        parent_pos = np.array(skeleton[parent_name], dtype=float)
        child_pos = np.array(skeleton[child_name], dtype=float)
        old_center = (parent_pos + child_pos) * 0.5
        new_center = (parent_pos + child_pos + fitted) / 3.0

        blend = 0.5
        final = old_center * (1.0 - blend) + fitted * blend

        adjusted[parent_name] = (
            float(final[0]), float(final[1]), float(final[2]),
        )

    return adjusted


def _build_vertex_graph(
    vertices: np.ndarray,
    triangles: np.ndarray,
) -> list[list[int]]:
    n = vertices.shape[0]
    adj: list[set[int]] = [set() for _ in range(n)]
    if triangles.ndim == 1:
        triangles = triangles.reshape(-1, 3)
    for tri in triangles:
        for i in range(3):
            j = (i + 1) % 3
            a, b = int(tri[i]), int(tri[j])
            if a != b:
                adj[a].add(b)
                adj[b].add(a)
    return [sorted(s) for s in adj]


def _diffuse_field(
    field: np.ndarray,
    adj: list[list[int]],
    iterations: int = 8,
    lambda_: float = 0.3,
) -> np.ndarray:
    result = field.copy()
    for _ in range(iterations):
        new_field = result.copy()
        for vi in range(len(result)):
            neighbors = adj[vi]
            if not neighbors:
                continue
            avg = sum(result[nb] for nb in neighbors) / len(neighbors)
            new_field[vi] = (1.0 - lambda_) * result[vi] + lambda_ * avg
        result = new_field
    return result


def compute_heat_weights(
    vertices: np.ndarray,
    triangles: np.ndarray,
    skeleton: dict[str, tuple[float, float, float]],
    hierarchy: list[tuple[str, str | None]],
    sigma: float = 0.15,
    iterations: int = 8,
    lambda_: float = 0.3,
) -> tuple[list[list[tuple[int, float]]], dict[str, np.ndarray]]:
    segments = build_segments(skeleton, hierarchy)
    bone_names: list[str] = []
    bone_a: list[np.ndarray] = []
    bone_b: list[np.ndarray] = []

    for parent, child, a, b in segments:
        if parent in TWIST_BONES or child in TWIST_BONES:
            continue
        bone_names.append(child)
        bone_a.append(a)
        bone_b.append(b)

    if not bone_names:
        return [], {}

    n_verts = vertices.shape[0]
    n_bones = len(bone_names)
    weights = np.zeros((n_verts, n_bones), dtype=float)

    for bi in range(n_bones):
        a = bone_a[bi]
        b = bone_b[bi]
        for vi in range(n_verts):
            d, _ = _distance_to_segment(vertices[vi], a, b)
            weights[vi, bi] = d

    min_dist = weights.min(axis=1, keepdims=True)
    weights = np.exp(-((weights - min_dist) ** 2) / (sigma ** 2))

    row_sums = weights.sum(axis=1, keepdims=True)
    row_sums = np.maximum(row_sums, 1e-12)
    weights = weights / row_sums

    if triangles.shape[0] > 0:
        adj = _build_vertex_graph(vertices, triangles)
        for bi in range(n_bones):
            weights[:, bi] = _diffuse_field(
                weights[:, bi], adj, iterations, lambda_,
            )

    row_sums = weights.sum(axis=1, keepdims=True)
    row_sums = np.maximum(row_sums, 1e-12)
    weights = weights / row_sums

    per_vertex: list[list[tuple[int, float]]] = []
    for vi in range(n_verts):
        entries = [(bi, float(weights[vi, bi])) for bi in range(n_bones)]
        entries.sort(key=lambda x: -x[1])
        per_vertex.append(entries)

    bone_to_idx = {name: i for i, name in enumerate(bone_names)}
    field_map = {name: weights[:, bi] for name, bi in bone_to_idx.items()}

    return per_vertex, field_map


def enforce_max_four_bones(
    per_vertex: list[list[tuple[int, float]]],
) -> tuple[list[int], list[float]]:
    n_verts = len(per_vertex)
    joints: list[int] = [0] * (n_verts * 4)
    weights: list[float] = [0.0] * (n_verts * 4)

    for vi in range(n_verts):
        entries = per_vertex[vi]
        top = entries[:4]
        total = sum(w for _, w in top)
        if total < 1e-12:
            if top:
                top = [(top[0][0], 1.0)] + [(0, 0.0)] * 3
                total = 1.0
            else:
                top = [(0, 1.0)] * 4
                total = 1.0

        for ki in range(4):
            if ki < len(top):
                joints[vi * 4 + ki] = top[ki][0]
                weights[vi * 4 + ki] = top[ki][1] / total
            else:
                joints[vi * 4 + ki] = 0
                weights[vi * 4 + ki] = 0.0

    return joints, weights


def bind_heat_skinning(
    positions: list[float],
    normals: list[float],
    indices: list[int],
    skeleton: dict[str, tuple[float, float, float]],
) -> dict[str, Any]:
    n_verts = len(positions) // 3
    n_idx = len(indices)

    vertices = np.array(positions, dtype=float).reshape(-1, 3)
    normals_arr = np.array(normals, dtype=float).reshape(-1, 3)
    triangles = np.array(indices, dtype=int).reshape(-1, 3)

    adjusted_skel = compute_volumetric_joints(
        vertices, skeleton, BONE_HIERARCHY,
    )

    per_vertex, field_map = compute_heat_weights(
        vertices, triangles, adjusted_skel, BONE_HIERARCHY,
    )

    joints_list, weights_list = enforce_max_four_bones(per_vertex)

    result: dict[str, Any] = {
        "all_pos": positions,
        "all_nrm": normals,
        "all_jnt": joints_list,
        "all_wgt": weights_list,
        "all_idx": indices,
        "num_verts": n_verts,
        "num_idx": n_idx,
        "skeleton": adjusted_skel,
    }
    return result
