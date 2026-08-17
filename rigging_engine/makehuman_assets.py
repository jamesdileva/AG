from __future__ import annotations

import json
import math
import os
from typing import Any

import numpy as np

# CC0 assets bundled from makehumancommunity/makehuman + mpfb2.
# Base mesh + targets + Mixamo/Unity rig + weights are CC0 1.0 (see LICENSE.md).
_ASSET_DIR = os.path.join(os.path.dirname(__file__), "..", "assets", "makehuman")

_base_cache: dict[str, Any] | None = None
_base_orig_map: dict[int, list[int]] | None = None
_base_groups: dict[str, set[int]] | None = None
_rig_cache: dict[str, Any] | None = None
_weights_cache: dict[str, Any] | None = None
_target_cache: dict[str, dict[int, tuple[float, float, float]]] = {}

# MakeHuman's base.obj carries invisible helper/proxy geometry (clothing-fit
# "tights"/"skirt", hair/eyelash/teeth/tongue/genital proxies) and tiny 6-face
# "joint-*" cubes used by its own tools. Rendering them produces overlapping
# shells around the body. Only the real skin ("body") plus the eyeballs
# ("helper-l-eye"/"helper-r-eye") are part of the visible character.
_RENDER_GROUPS = {"body", "helper-l-eye", "helper-r-eye"}
_EYE_GROUPS = {"helper-l-eye", "helper-r-eye"}


def asset_dir() -> str:
    return os.path.abspath(_ASSET_DIR)


def _read_text(rel: str) -> str:
    with open(os.path.join(asset_dir(), rel), encoding="utf-8", errors="replace") as fh:
        return fh.read()


def load_base_mesh() -> tuple[np.ndarray, np.ndarray, list[int], np.ndarray]:
    """Load the MakeHuman base mesh.

    Returns ``(positions, uvs, indices, raw_normals)`` where positions/uvs are
    ``(N,3)`` / ``(N,2)`` numpy arrays and indices is a flat list of triangle
    vertex references. Texture-coordinate seams are split (a geometric vertex
    referenced with different UVs becomes distinct vertices) so the embedded UVs
    are honoured; the original->compact vertex map is cached so the CC0
    vertex-weight file can be remapped onto the split mesh. N-gons are
    fan-triangulated.
    """
    global _base_cache, _base_orig_map, _base_groups
    if _base_cache is not None:
        return _base_cache  # type: ignore[return-value]

    text = _read_text("base.obj")
    v_of: list[list[float]] = []
    vt_of: list[list[float]] = []
    orig_to_compact: dict[int, list[int]] = {}
    groups: dict[str, set[int]] = {}
    out_pos: list[float] = []
    out_uv: list[float] = []

    def _ensure_v(vi: int, ti: int | None) -> int:
        if (vi, ti) in _compact_lookup:
            return _compact_lookup[(vi, ti)]
        x, y, z = v_of[vi - 1]
        out_pos.extend([x, y, z])
        if ti is not None and ti - 1 < len(vt_of):
            u, vv = vt_of[ti - 1]
        else:
            u, vv = 0.0, 0.0
        out_uv.extend([u, vv])
        new_idx = len(out_pos) // 3 - 1
        _compact_lookup[(vi, ti)] = new_idx
        orig_to_compact.setdefault(vi, []).append(new_idx)
        return new_idx

    _compact_lookup: dict[tuple[int, int], int] = {}
    idx: list[int] = []
    cur_group = "body"
    for line in text.splitlines():
        if not line:
            continue
        if line.startswith("v "):
            parts = line.split()
            v_of.append([float(parts[1]), float(parts[2]), float(parts[3])])
        elif line.startswith("vt "):
            parts = line.split()
            vt_of.append([float(parts[1]), float(parts[2])])
        elif line.startswith("g "):
            cur_group = line[2:].strip()
        elif line.startswith("f "):
            # Skip invisible helper/proxy + joint-cube geometry — only the real
            # skin and eyeballs are rendered.
            if cur_group not in _RENDER_GROUPS:
                continue
            parts = line.split()[1:]
            face = []
            for tok in parts:
                bits = tok.split("/")
                vi = int(bits[0])
                ti = int(bits[1]) if len(bits) > 1 and bits[1] else None
                face.append(_ensure_v(vi, ti))
            gset = groups.setdefault(cur_group, set())
            gset.update(face)
            for k in range(1, len(face) - 1):
                idx.extend([face[0], face[k], face[k + 1]])

    positions = np.array(out_pos, dtype=float).reshape(-1, 3)
    uv = np.array(out_uv, dtype=float).reshape(-1, 2) if out_uv else np.zeros((0, 2))
    _base_orig_map = orig_to_compact
    _base_groups = groups
    _base_cache = (positions, uv, idx, np.zeros((0, 3)))
    return _base_cache  # type: ignore[return-value]


def eye_vertex_indices() -> set[int]:
    """Compact vertex indices belonging to the eyeball groups (for eye color)."""
    if _base_cache is None:
        load_base_mesh()
    out: set[int] = set()
    if _base_groups:
        for g in _EYE_GROUPS:
            out |= _base_groups.get(g, set())
    return out


def base_orig_map() -> dict[int, list[int]]:
    """Return the original-OBJ-vertex -> compact-split-vertex index map."""
    if _base_cache is None:
        load_base_mesh()
    return _base_orig_map


def load_rig() -> list[dict[str, Any]]:
    """Load the Mixamo/Unity rig: list of bones with name/parent/head/tail/roll."""
    global _rig_cache
    if _rig_cache is not None:
        return _rig_cache
    data = json.loads(_read_text(os.path.join("rigs", "rig.mixamo_unity.json")))
    bones: list[dict[str, Any]] = []
    for name, spec in data.items():
        bones.append({
            "name": name,
            "parent": spec.get("parent") or None,
            "head": spec["head"]["default_position"],
            "tail": spec["tail"]["default_position"],
            "roll": float(spec.get("roll", 0.0)),
        })
    _rig_cache = bones
    return bones


def load_weights() -> dict[str, list[tuple[int, float]]]:
    """Load CC0 vertex weights: ``{bone_name: [(vertex_index, weight), ...]}``."""
    global _weights_cache
    if _weights_cache is not None:
        return _weights_cache
    data = json.loads(_read_text(os.path.join("rigs", "weights.mixamo_unity.json")))
    out: dict[str, list[tuple[int, float]]] = {}
    for bone, verts in data["weights"].items():
        out[bone] = [(int(v[0]), float(v[1])) for v in verts]
    _weights_cache = out
    return out


def load_target(rel_path: str) -> dict[int, tuple[float, float, float]]:
    """Parse a ``.target`` file into ``{vertex_index: (dx, dy, dz)}`` (sparse)."""
    if rel_path in _target_cache:
        return _target_cache[rel_path]
    text = _read_text(os.path.join("targets", rel_path))
    out: dict[int, tuple[float, float, float]] = {}
    for line in text.splitlines():
        if not line or line.lstrip().startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        try:
            vi = int(parts[0])
            dx, dy, dz = float(parts[1]), float(parts[2]), float(parts[3])
        except ValueError:
            continue
        if dx == 0.0 and dy == 0.0 and dz == 0.0:
            continue
        out[vi] = (dx, dy, dz)
    _target_cache[rel_path] = out
    return out


def apply_targets(
    base_positions: np.ndarray,
    targets: list[tuple[dict[int, tuple[float, float, float]], float]],
) -> np.ndarray:
    """Blend MakeHuman morph targets onto the base mesh.

    ``targets`` is a list of ``(target_dict, alpha)`` pairs. Result is
    ``base + sum(alpha * delta)`` applied only to the affected vertices
    (sparse add). Returns a new ``(N,3)`` array.
    """
    pos = base_positions.copy()
    # Target files index vertices by their ORIGINAL OBJ id, but ``base_positions``
    # is the UV-split compact mesh. One original vertex maps to several compact
    # (seam-split) vertices via ``base_orig_map``. Apply the delta to EVERY mapped
    # compact index so seam twins move together (otherwise the morph tears the
    # mesh open along UV seams → cracks down the midline, broken fingers/toes).
    if _base_orig_map is None:
        load_base_mesh()
    orig_map = _base_orig_map or {}
    for tgt, alpha in targets:
        if alpha == 0.0 or not tgt:
            continue
        for vi, (dx, dy, dz) in tgt.items():
            dests = orig_map.get(vi)
            if not dests:
                # Fallback: caller may have passed already-compact indices.
                if 0 <= vi < pos.shape[0]:
                    dests = [vi]
                else:
                    continue
            for di in dests:
                if 0 <= di < pos.shape[0]:
                    pos[di, 0] += dx * alpha
                    pos[di, 1] += dy * alpha
                    pos[di, 2] += dz * alpha
    return pos


def iter_targets(folder: str):
    """Yield ``(relative_path, filename)`` for every ``.target`` under a folder."""
    root = os.path.join(asset_dir(), "targets", folder)
    if not os.path.isdir(root):
        return
    for fn in sorted(os.listdir(root)):
        if fn.endswith(".target"):
            yield os.path.join(folder, fn), fn
