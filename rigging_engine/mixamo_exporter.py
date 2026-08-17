from __future__ import annotations

import base64
import json
import struct
from typing import Any

import numpy as np


def _mixamo_hierarchy(rig: list[dict[str, Any]]) -> list[tuple[str, str | None]]:
    """Build a (name, parent) hierarchy from the Mixamo rig bone list."""
    by_name = {b["name"]: b for b in rig}
    out: list[tuple[str, str | None]] = []
    for b in rig:
        out.append((b["name"], b["parent"]))
    return out


def _compute_node_world(
    hierarchy: list[tuple[str, str | None]],
    head_positions: dict[str, list[float]],
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Compute world-space transforms + node indices for the rig.

    Returns ``(world_matrix, node_index)`` where world_matrix[name] is a 4x4
    numpy matrix (column-major via @) and node_index maps bone name -> glTF node id.
    """
    node_index: dict[str, int] = {}
    for i, (name, _) in enumerate(hierarchy):
        node_index[name] = i

    world: dict[str, np.ndarray] = {}
    remaining = list(hierarchy)
    # Process in dependency order (parent resolved before child).
    while remaining:
        progressed = False
        still = []
        for name, parent in remaining:
            if parent is None or parent not in node_index or parent in world:
                head = np.array(head_positions.get(name, [0.0, 0.0, 0.0]), dtype=float)
                if parent is None or parent not in node_index:
                    m = np.eye(4)
                    m[:3, 3] = head
                else:
                    pm = world[parent]
                    local = np.eye(4)
                    ph = np.array(head_positions.get(parent, [0.0, 0.0, 0.0]), dtype=float)
                    local[:3, 3] = head - ph
                    m = pm @ local
                world[name] = m
                progressed = True
            else:
                still.append((name, parent))
        if not progressed:
            # Break cycles defensively.
            for name, parent in still:
                head = np.array(head_positions.get(name, [0.0, 0.0, 0.0]), dtype=float)
                m = np.eye(4)
                m[:3, 3] = head
                world[name] = m
            break
        remaining = still
    return world, node_index


def _inverse_bind(world: dict[str, np.ndarray], bone_names: list[str]) -> list[np.ndarray]:
    ibm = []
    for n in bone_names:
        m = world.get(n, np.eye(4))
        ibm.append(np.linalg.inv(m))
    return ibm


def build_mixamo_gltf(
    body: dict[str, Any],
    rig: list[dict[str, Any]] | None = None,
    texture_pngs: list[dict[str, Any]] | None = None,
    global_scale: float = 1.0,
) -> tuple[dict[str, Any], bytes]:
    """Build a glTF 2.0 dict + GLB bytes from a MakeHuman body dict.

    ``body`` is the dict returned by ``makehuman_body.build_makehuman_body`` with
    keys ``positions, normals, uvs, indices, joints, weights, bone_names``.
    ``rig`` is the Mixamo rig list (defaults to the bundled one). The mesh is
    skinned with 4 influences per vertex referencing the mixamo node indices.
    """
    from rigging_engine import makehuman_assets as mh

    if rig is None:
        rig = mh.load_rig()

    bone_names = body["bone_names"]
    hierarchy = _mixamo_hierarchy(rig)
    head_positions = {b["name"]: list(b["head"]) for b in rig}
    world, node_index = _compute_node_world(hierarchy, head_positions)

    # Build glTF nodes (parent -> child linking).
    nodes: list[dict[str, Any]] = []
    for name, parent in hierarchy:
        node: dict[str, Any] = {"name": name}
        head = np.array(head_positions.get(name, [0.0, 0.0, 0.0]), dtype=float)
        if parent is None or parent not in node_index:
            node["translation"] = (head * global_scale).tolist()
        else:
            ph = np.array(head_positions.get(parent, [0.0, 0.0, 0.0]), dtype=float)
            node["translation"] = ((head - ph) * global_scale).tolist()
        node["rotation"] = [0.0, 0.0, 0.0, 1.0]
        nodes.append(node)
    for name, parent in hierarchy:
        if parent is not None and parent in node_index:
            pidx = node_index[parent]
            nodes[pidx].setdefault("children", []).append(node_index[name])

    # Mesh accessors (positions/normals/uvs/indices/joints/weights).
    pos = np.array(body["positions"], dtype=np.float32).reshape(-1, 3)
    nrm = np.array(body["normals"], dtype=np.float32).reshape(-1, 3)
    uvs = np.array(body.get("uvs", []), dtype=np.float32).reshape(-1, 2) if body.get("uvs") else None
    idx = np.array(body["indices"], dtype=np.uint32)
    joints = np.array(body["joints"], dtype=np.uint16).reshape(-1, 4)
    weights = np.array(body["weights"], dtype=np.float32).reshape(-1, 4)
    # Remap body joint indices (bone_names order) -> glTF node indices.
    bone_to_node = {n: node_index[n] for n in bone_names if n in node_index}
    joints_remapped = np.array([bone_to_node.get(bone_names[j], 0) for j in joints.flatten()],
                               dtype=np.uint16).reshape(-1, 4)

    def _minmax(a):
        return float(a.min()), float(a.max())

    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "AG MakeHuman Pipeline"},
        "scene": 0,
        "scenes": [{"nodes": [node_index["mixamorig:Hips"]] if "mixamorig:Hips" in node_index else [0]}],
        "nodes": nodes,
        "meshes": [],
        "materials": [],
        "accessors": [],
        "bufferViews": [],
        "buffers": [],
        "skins": [],
        "images": [],
        "textures": [],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
    }

    # Assemble binary buffer.
    bin_chunks: list[bytes] = []
    buffer_views: list[dict[str, Any]] = []

    def _add_view(arr: np.ndarray, target: int | None) -> int:
        raw = arr.tobytes()
        # 4-byte alignment for all attributes.
        pad = (4 - (len(raw) % 4)) % 4
        if pad:
            raw = raw + b"\x00" * pad
        offset = sum(len(c) for c in bin_chunks)
        bin_chunks.append(raw)
        view = {"buffer": 0, "byteOffset": offset, "byteLength": len(raw)}
        if target is not None:
            view["target"] = target
        buffer_views.append(view)
        return len(buffer_views) - 1

    # Accessor helper.
    def _add_accessor(view_idx: int, comp_type: int, comp_count: int, count: int,
                      kind: str, arr: np.ndarray) -> int:
        a: dict[str, Any] = {
            "bufferView": view_idx,
            "componentType": comp_type,
            "count": count,
            "type": kind,
        }
        if kind == "SCALAR":
            a["min"] = [_minmax(arr)[0]]
            a["max"] = [_minmax(arr)[1]]
        else:
            mn = arr.reshape(-1, comp_count).min(axis=0).tolist()
            mx = arr.reshape(-1, comp_count).max(axis=0).tolist()
            a["min"] = mn
            a["max"] = mx
        gltf["accessors"].append(a)
        return len(gltf["accessors"]) - 1

    # POSITION
    v_pos = _add_view(np.ascontiguousarray(pos), 34962)
    a_pos = _add_accessor(v_pos, 5126, 3, pos.shape[0], "VEC3", pos)
    # NORMAL
    v_nrm = _add_view(np.ascontiguousarray(nrm), 34962)
    a_nrm = _add_accessor(v_nrm, 5126, 3, nrm.shape[0], "VEC3", nrm)
    # UV
    if uvs is not None and uvs.shape[0] == pos.shape[0]:
        v_uv = _add_view(np.ascontiguousarray(uvs), 34962)
        a_uv = _add_accessor(v_uv, 5126, 2, uvs.shape[0], "VEC2", uvs)
    else:
        a_uv = None
    # JOINTS (uint16, VEC4)
    v_jnt = _add_view(np.ascontiguousarray(joints_remapped), 34963)
    a_jnt = _add_accessor(v_jnt, 5123, 4, joints_remapped.shape[0], "VEC4", joints_remapped)
    # WEIGHTS (float, VEC4)
    v_wgt = _add_view(np.ascontiguousarray(weights), 34962)
    a_wgt = _add_accessor(v_wgt, 5126, 4, weights.shape[0], "VEC4", weights)
    # INDICES
    v_idx = _add_view(np.ascontiguousarray(idx), 34963)
    a_idx = _add_accessor(v_idx, 5125, 1, idx.shape[0], "SCALAR", idx)

    primitive: dict[str, Any] = {
        "attributes": {
            "POSITION": a_pos,
            "NORMAL": a_nrm,
            "JOINTS_0": a_jnt,
            "WEIGHTS_0": a_wgt,
        },
        "indices": a_idx,
        "mode": 4,
    }
    if a_uv is not None:
        primitive["attributes"]["TEXCOORD_0"] = a_uv
    if texture_pngs:
        gltf["materials"].append({
            "name": "makehuman_skin",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.8, 0.6, 0.5, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.8,
            },
        })
        primitive["material"] = 0

    gltf["meshes"].append({"primitives": [primitive]})

    # Skin.
    ibm = _inverse_bind(world, bone_names)
    ibm_flat = np.array([m.flatten() for m in ibm], dtype=np.float32).reshape(-1, 16)
    v_ibm = _add_view(np.ascontiguousarray(ibm_flat), None)
    a_ibm = _add_accessor(v_ibm, 5126, 16, len(bone_names), "MAT4", ibm_flat)
    gltf["skins"].append({
        "inverseBindMatrices": a_ibm,
        "joints": [node_index[n] for n in bone_names if n in node_index],
        "skeleton": node_index.get("mixamorig:Hips", 0),
    })
    gltf["nodes"][node_index.get("mixamorig:Hips", 0)]["mesh"] = 0
    gltf["nodes"][node_index.get("mixamorig:Hips", 0)]["skin"] = 0

    # Finalize buffer.
    bin_data = b"".join(bin_chunks)
    gltf["bufferViews"] = buffer_views
    gltf["buffers"].append({"byteLength": len(bin_data)})

    # Serialize glTF JSON + GLB container.
    gltf_json = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    # 4-byte alignment for JSON chunk.
    pad = (4 - (len(gltf_json) % 4)) % 4
    gltf_json = gltf_json + b" " * pad
    total = 12 + 8 + len(gltf_json) + 8 + len(bin_data)
    out = struct.pack("<4sII", b"glTF", 2, total)
    out += struct.pack("<I4s", len(gltf_json), b"JSON") + gltf_json
    out += struct.pack("<I4s", len(bin_data), b"BIN\x00") + bin_data
    return gltf, out
