from __future__ import annotations
import copy
import io
import json
import math
import struct
from typing import Any
import numpy as np

from .config import MECANIM_BONES, unity_bone_name, INTERNAL_FROM_UNITY, UNITY_HUMANOID_BONES

BONE_HIERARCHY: list[tuple[str, str | None]] = [
    ("Hips", None),
    ("Spine", "Hips"),
    ("Chest", "Spine"),
    ("Neck", "Chest"),
    ("Head", "Neck"),
    ("LeftShoulder", "Chest"),
    ("LeftUpperArm", "LeftShoulder"),
    ("LeftUpperArmTwist", "LeftUpperArm"),
    ("LeftLowerArm", "LeftUpperArm"),
    ("LeftHand", "LeftLowerArm"),
    ("RightShoulder", "Chest"),
    ("RightUpperArm", "RightShoulder"),
    ("RightUpperArmTwist", "RightUpperArm"),
    ("RightLowerArm", "RightUpperArm"),
    ("RightHand", "RightLowerArm"),
    ("LeftUpperLeg", "Hips"),
    ("LeftUpperLegTwist", "LeftUpperLeg"),
    ("LeftLowerLeg", "LeftUpperLeg"),
    ("LeftFoot", "LeftLowerLeg"),
    ("RightUpperLeg", "Hips"),
    ("RightUpperLegTwist", "RightUpperLeg"),
    ("RightLowerLeg", "RightUpperLeg"),
    ("RightFoot", "RightLowerLeg"),
    # Optional species-anatomy bones (only present when a species requests them).
    ("Tail", "Hips"),
    ("TailMid", "Tail"),
    ("TailEnd", "TailMid"),
    ("LeftEar", "Head"),
    ("RightEar", "Head"),
    ("Snout", "Head"),
    ("Brow", "Head"),
    ("Jaw", "Head"),
]

TWIST_BONE_PARENTS: dict[str, str] = {
    "LeftUpperArmTwist": "LeftUpperArm",
    "RightUpperArmTwist": "RightUpperArm",
    "LeftUpperLegTwist": "LeftUpperLeg",
    "RightUpperLegTwist": "RightUpperLeg",
}

TWIST_BONE_CHILDREN: dict[str, str] = {
    "LeftUpperArmTwist": "LeftLowerArm",
    "RightUpperArmTwist": "RightLowerArm",
    "LeftUpperLegTwist": "LeftLowerLeg",
    "RightUpperLegTwist": "RightLowerLeg",
}


def _interpolate_twist_bones(
    points_3d: dict[str, tuple[float, float, float]],
) -> dict[str, tuple[float, float, float]]:
    """Fill in twist bone positions as midpoints of parent→child segments."""
    result = dict(points_3d)
    for twist_name, parent_name in TWIST_BONE_PARENTS.items():
        child_name = TWIST_BONE_CHILDREN.get(twist_name)
        if parent_name in result and child_name in result:
            px, py, pz = result[parent_name]
            cx, cy, cz = result[child_name]
            result[twist_name] = (
                (px + cx) * 0.5,
                (py + cy) * 0.5,
                (pz + cz) * 0.5,
            )
    return result


MECANIM_REQUIRED_15 = [
    "Hips", "Spine", "Chest", "Neck", "Head",
    "LeftShoulder", "LeftUpperArm", "LeftLowerArm", "LeftHand",
    "RightShoulder", "RightUpperArm", "RightLowerArm", "RightHand",
    "LeftUpperLeg", "LeftLowerLeg", "LeftFoot",
    "RightUpperLeg", "RightLowerLeg", "RightFoot",
]


def _is_dark_color(color: list[float]) -> bool:
    return sum(color[:3]) / 3.0 < 0.35


def _normalize(v: tuple[float, float, float]) -> tuple[float, float, float]:
    length = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
    if length < 1e-10:
        return (0.0, 1.0, 0.0)
    return (v[0] / length, v[1] / length, v[2] / length)


def _quaternion_from_to(
    from_dir: tuple[float, float, float],
    to_dir: tuple[float, float, float],
) -> list[float]:
    f = _normalize(from_dir)
    t = _normalize(to_dir)
    dot = f[0] * t[0] + f[1] * t[1] + f[2] * t[2]
    if abs(dot - (-1.0)) < 1e-6:
        axis = _normalize((1.0, 0.0, 0.0))
        return [axis[0], axis[1], axis[2], 0.0]
    if abs(dot - 1.0) < 1e-6:
        return [0.0, 0.0, 0.0, 1.0]
    s = math.sqrt(2.0 * (1.0 + dot))
    inv_s = 1.0 / s
    cross = (
        f[1] * t[2] - f[2] * t[1],
        f[2] * t[0] - f[0] * t[2],
        f[0] * t[1] - f[1] * t[0],
    )
    return [cross[0] * inv_s, cross[1] * inv_s, cross[2] * inv_s, s * 0.5]


def _compute_local_transforms(
    points_3d: dict[str, tuple[float, float, float]],
) -> dict[str, dict[str, Any]]:
    transforms: dict[str, dict[str, Any]] = {}
    for bone_name, parent_name in BONE_HIERARCHY:
        if bone_name not in points_3d:
            continue
        wp = points_3d[bone_name]
        if parent_name is None or parent_name not in transforms:
            local_pos = list(wp)
        else:
            pp = points_3d[parent_name]
            local_pos = [wp[0] - pp[0], wp[1] - pp[1], wp[2] - pp[2]]

        rotation = [0.0, 0.0, 0.0, 1.0]

        transforms[bone_name] = {
            "translation": local_pos,
            "rotation": rotation,
            "world_position": list(wp),
        }
    return transforms


def _find_child(bone: str) -> str | None:
    for child, parent in BONE_HIERARCHY:
        if parent == bone:
            return child
    return None


def _to_native(v: Any) -> Any:
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, list):
        return [_to_native(x) for x in v]
    if isinstance(v, dict):
        return {k: _to_native(val) for k, val in v.items()}
    return v


def build_gltf(
    points_3d: dict[str, tuple[float, float, float]],
    y_up: bool = True,
    global_scale: float = 1.0,
) -> dict[str, Any]:
    missing = [b for b in MECANIM_REQUIRED_15 if b not in points_3d]
    if missing:
        raise ValueError(f"Missing required bones: {missing}")

    points_3d = _interpolate_twist_bones(points_3d)
    transforms = _compute_local_transforms(points_3d)

    if not y_up:
        for t in transforms.values():
            wx, wy, wz = t["world_position"]
            t["world_position"] = [wx, wz, -wy]
            tx, ty, tz = t["translation"]
            t["translation"] = [tx, tz, -ty]
            qx, qy, qz, qw = t["rotation"]
            t["rotation"] = [qx, qz, -qy, qw]

    nodes: list[dict[str, Any]] = []
    node_indices: dict[str, int] = {}
    for bone_name, _ in BONE_HIERARCHY:
        if bone_name not in transforms:
            continue
        idx = len(nodes)
        node_indices[bone_name] = idx
        t = transforms[bone_name]
        tr = [v * global_scale for v in t["translation"]]
        node = {
            "name": unity_bone_name(bone_name),
            "translation": tr,
            "rotation": t["rotation"],
        }
        nodes.append(node)

    for bone_name, parent_name in BONE_HIERARCHY:
        if bone_name not in node_indices:
            continue
        if parent_name is not None and parent_name in node_indices:
            parent_idx = node_indices[parent_name]
            if "children" not in nodes[parent_idx]:
                nodes[parent_idx]["children"] = []
            nodes[parent_idx]["children"].append(node_indices[bone_name])

    parent_map = {child: parent for child, parent in BONE_HIERARCHY}
    root_indices = sorted([v for k, v in node_indices.items() if parent_map.get(k) is None])

    joint_indices = [node_indices[b] for b, _ in BONE_HIERARCHY if b in node_indices]
    from .mesh_builder import compute_inverse_bind_matrices
    present_hierarchy = [(b, p) for b, p in BONE_HIERARCHY if b in node_indices]
    joint_matrices = compute_inverse_bind_matrices(nodes, present_hierarchy, node_indices)
    matrix_data = struct.pack(f"<{16 * len(joint_indices)}f", *joint_matrices)
    matrix_bytes = list(matrix_data)

    gltf: dict[str, Any] = {
        "asset": {
            "version": "2.0",
            "generator": "AG-Rigging-Engine",
        },
        "scene": 0,
        "scenes": [
            {
                "nodes": root_indices,
                "name": "Scene",
            }
        ],
        "nodes": nodes,
    }

    if y_up:
        gltf["asset"]["extras"] = {"up_axis": "Y"}
    else:
        gltf["asset"]["extras"] = {"up_axis": "Z"}

    return _to_native(gltf)


def build_gltf_with_mesh(
    points_3d: dict[str, tuple[float, float, float]],
    y_up: bool = True,
    global_scale: float = 1.0,
    thickness_ratio: float = 0.08,
    clothing_meshes: list[dict[str, Any]] | None = None,
    face_meshes: list[dict[str, Any]] | None = None,
    hair_meshes: list[dict[str, Any]] | None = None,
    accessory_meshes: list[dict[str, Any]] | None = None,
    source_image_path: str | None = None,
    lrm_mesh_data: dict[str, Any] | None = None,
    character_dna: dict | None = None,
    use_heat_skinning: bool = False,
    subdivide: int = 0,
    uvs: list[float] | None = None,
    procedural_textures: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], bytes]:
    from .mesh_builder import _build_bone_boxes, compute_inverse_bind_matrices

    gltf = build_gltf(points_3d, y_up=y_up, global_scale=global_scale)
    nodes = gltf["nodes"]
    # Node display names are Unity Humanoid names; keep internal ids as keys so
    # downstream lookups (node_indices["LeftUpperArm"]) still work.
    node_indices = {
        INTERNAL_FROM_UNITY.get(n["name"], n["name"]): idx
        for idx, n in enumerate(nodes)
    }

    from .physics_bones import build_physics_bones, get_physics_hierarchy
    physics_points = build_physics_bones(
        points_3d, hair_meshes=hair_meshes, clothing_meshes=clothing_meshes,
    )
    if physics_points:
        physics_hierarchy = get_physics_hierarchy(physics_points, points_3d)
        for child_name, parent_name in physics_hierarchy:
            if parent_name not in node_indices or child_name not in physics_points:
                continue
            parent_idx = node_indices[parent_name]
            child_pos = physics_points[child_name]
            parent_pos = points_3d.get(parent_name, (0.0, 0.0, 0.0))
            tx = (child_pos[0] - parent_pos[0]) * global_scale
            ty = (child_pos[1] - parent_pos[1]) * global_scale
            tz = (child_pos[2] - parent_pos[2]) * global_scale
            if not y_up:
                tx, ty, tz = tx, tz, -ty
            idx = len(nodes)
            node_indices[child_name] = idx
            nodes[parent_idx].setdefault("children", []).append(idx)
            nodes.append({
                "name": child_name,
                "translation": [tx, ty, tz],
                "rotation": [0.0, 0.0, 0.0, 1.0],
            })

    if lrm_mesh_data is not None:
        positions = lrm_mesh_data["all_pos"]
        normals = lrm_mesh_data["all_nrm"]
        joints = lrm_mesh_data["all_jnt"]
        weights = lrm_mesh_data["all_wgt"]
        indices = lrm_mesh_data["all_idx"]

        if use_heat_skinning:
            from .heat_skin_binder import bind_heat_skinning
            result = bind_heat_skinning(positions, normals, indices, points_3d)
            positions = result["all_pos"]
            normals = result["all_nrm"]
            joints = result["all_jnt"]
            weights = result["all_wgt"]
            indices = result["all_idx"]
            points_3d = result["skeleton"]
    else:
        if use_heat_skinning:
            import warnings
            warnings.warn("--heat-skinning requires --lrm; ignoring for procedural mesh")
        positions, normals, joints, weights, indices = _build_bone_boxes(
            points_3d, BONE_HIERARCHY, node_indices, thickness_ratio,
        )
        if subdivide and subdivide > 0:
            from .mesh_builder import subdivide_mesh
            positions, normals, indices, joints, weights = subdivide_mesh(
                positions, normals, indices, joints, weights, levels=subdivide,
            )

    _TWIST_NAMES = {"LeftUpperArmTwist", "RightUpperArmTwist", "LeftUpperLegTwist", "RightUpperLegTwist"}
    auto_bones = [b for b, _ in BONE_HIERARCHY if b in points_3d and b not in _TWIST_NAMES]
    auto_to_node = {i: node_indices[b] for i, b in enumerate(auto_bones) if b in node_indices}
    if auto_to_node:
        for i in range(len(joints)):
            j = joints[i]
            if j > 0 and j in auto_to_node:
                joints[i] = auto_to_node[j]
            elif j > 0:
                joints[i] = 0

    from .mesh_builder import compute_smooth_weights
    joints, weights = compute_smooth_weights(
        positions, joints, weights, points_3d, BONE_HIERARCHY, node_indices,
    )

    num_verts = len(positions) // 3

    has_sf3d_tex = bool(lrm_mesh_data and lrm_mesh_data.get("textures"))

    vertex_colors = []
    if not has_sf3d_tex and source_image_path:
        from .texture_generator import compute_vertex_colors
        vertex_colors = compute_vertex_colors(
            positions, source_image_path,
            normals=normals, character_dna=character_dna,
            indices=indices,
        )

    ibm = compute_inverse_bind_matrices(nodes, BONE_HIERARCHY, node_indices)

    all_pos = list(positions)
    all_nrm = list(normals)
    all_jnt = list(joints)
    all_wgt = list(weights)
    all_idx = list(indices)
    all_col = list(vertex_colors)
    clothing_ranges: list[dict[str, Any]] = []

    if clothing_meshes:
        for cm in clothing_meshes:
            start_vert = len(all_pos) // 3
            start_idx = len(all_idx)
            base_idx = start_idx
            all_pos.extend(cm["positions"])
            all_nrm.extend(cm["normals"])
            all_jnt.extend(cm["joints"])
            all_wgt.extend(cm["weights"])
            cm_indices = cm["indices"]
            all_idx.extend(int(i) + start_vert for i in cm_indices)
            nv = len(cm["positions"]) // 3
            ni = len(cm_indices)
            color = cm.get("color", [0.5, 0.5, 0.5])
            clothing_ranges.append({
                "name": cm["name"],
                "start_vert": start_vert,
                "num_verts": nv,
                "start_idx": start_idx,
                "num_indices": ni,
                "color": color,
                "indices": list(cm_indices),
            })

    face_ranges: list[dict[str, Any]] = []
    if face_meshes:
        for fm in face_meshes:
            start_vert = len(all_pos) // 3
            start_idx = len(all_idx)
            all_pos.extend(fm["positions"])
            all_nrm.extend(fm["normals"])
            all_jnt.extend(fm["joints"])
            all_wgt.extend(fm["weights"])
            fm_indices = fm["indices"]
            all_idx.extend(int(i) + start_vert for i in fm_indices)
            nv = len(fm["positions"]) // 3
            ni = len(fm_indices)
            color = fm.get("color", [0.8, 0.7, 0.6])
            face_ranges.append({
                "name": fm["name"],
                "start_vert": start_vert,
                "num_verts": nv,
                "start_idx": start_idx,
                "num_indices": ni,
                "color": color,
                "emissive": fm.get("emissive", 0.0),
                "material_hint": fm.get("material"),
                "indices": list(fm_indices),
            })

    hair_ranges: list[dict[str, Any]] = []
    if hair_meshes:
        for hm in hair_meshes:
            start_vert = len(all_pos) // 3
            start_idx = len(all_idx)
            all_pos.extend(hm["positions"])
            all_nrm.extend(hm["normals"])
            all_jnt.extend(hm["joints"])
            all_wgt.extend(hm["weights"])
            hm_indices = hm["indices"]
            all_idx.extend(int(i) + start_vert for i in hm_indices)
            nv = len(hm["positions"]) // 3
            ni = len(hm_indices)
            color = hm.get("color", [0.1, 0.1, 0.1])
            hair_ranges.append({
                "name": hm["name"],
                "start_vert": start_vert,
                "num_verts": nv,
                "start_idx": start_idx,
                "num_indices": ni,
                "color": color,
                "indices": list(hm_indices),
            })

    num_all_verts = len(all_pos) // 3

    accessory_ranges: list[dict[str, Any]] = []
    if accessory_meshes:
        for am in accessory_meshes:
            start_vert = len(all_pos) // 3
            start_idx = len(all_idx)
            all_pos.extend(am["positions"])
            all_nrm.extend(am["normals"])
            all_jnt.extend(am["joints"])
            all_wgt.extend(am["weights"])
            am_indices = am["indices"]
            all_idx.extend(int(i) + start_vert for i in am_indices)
            nv = len(am["positions"]) // 3
            ni = len(am_indices)
            color = am.get("color", [0.5, 0.5, 0.5])
            accessory_ranges.append({
                "name": am["name"],
                "start_vert": start_vert,
                "num_verts": nv,
                "start_idx": start_idx,
                "num_indices": ni,
                "color": color,
                "indices": list(am_indices),
            })

    num_body_verts = len(positions) // 3
    num_body_indices = len(indices)

    from .texture_generator import generate_uv_coordinates
    uvs = generate_uv_coordinates(all_pos, all_nrm, all_jnt, all_wgt)
    if has_sf3d_tex:
        sf3d_uvs = np.array(lrm_mesh_data["uvs"], dtype=np.float32).reshape(-1, 2)
        if sf3d_uvs.shape[0] >= num_body_verts:
            uvs_arr = np.array(uvs, dtype=np.float32).reshape(-1, 2)
            uvs_arr[:num_body_verts] = sf3d_uvs[:num_body_verts]
            uvs = uvs_arr.flatten().tolist()
    uv_bytes = struct.pack(f"<{len(uvs)}f", *uvs) if uvs else b""

    pos_bytes = struct.pack(f"<{len(all_pos)}f", *all_pos)
    nrm_bytes = struct.pack(f"<{len(all_nrm)}f", *all_nrm)
    jnt_bytes = struct.pack(f"<{len(all_jnt)}B", *all_jnt)
    wgt_bytes = struct.pack(f"<{len(all_wgt)}f", *all_wgt)
    col_bytes = struct.pack(f"<{len(all_col)}f", *all_col) if all_col else b""
    idx_bytes = struct.pack(f"<{len(all_idx)}H", *all_idx)
    ibm_bytes = struct.pack(f"<{len(ibm)}f", *ibm)

    has_uv = len(uvs) > 0

    pos_off = 0
    nrm_off = pos_off + len(pos_bytes)
    jnt_off = nrm_off + len(nrm_bytes)
    wgt_off = jnt_off + len(jnt_bytes)
    col_off = wgt_off + len(wgt_bytes) if all_col else wgt_off
    uv_off = (col_off + len(col_bytes)) if all_col else wgt_off + len(wgt_bytes)
    idx_off = uv_off + len(uv_bytes) if has_uv else (col_off + len(col_bytes) if all_col else wgt_off + len(wgt_bytes))
    ibm_off = idx_off + len(idx_bytes)
    padding = (4 - ibm_off % 4) % 4
    if padding:
        idx_bytes += b"\x00" * padding
        ibm_off += padding

    binary_parts = [pos_bytes, nrm_bytes, jnt_bytes, wgt_bytes]
    if all_col:
        binary_parts.append(col_bytes)
    if has_uv:
        binary_parts.append(uv_bytes)
    binary_parts.extend([idx_bytes, ibm_bytes])
    binary = b"".join(binary_parts)
    byte_buffer_mutable = bytearray(binary)

    xs = [all_pos[i] for i in range(0, len(all_pos), 3)]
    ys = [all_pos[i] for i in range(1, len(all_pos), 3)]
    zs = [all_pos[i] for i in range(2, len(all_pos), 3)]

    bv_list = [
        {"buffer": 0, "byteOffset": pos_off, "byteLength": len(pos_bytes)},
        {"buffer": 0, "byteOffset": nrm_off, "byteLength": len(nrm_bytes)},
        {"buffer": 0, "byteOffset": jnt_off, "byteLength": len(jnt_bytes)},
        {"buffer": 0, "byteOffset": wgt_off, "byteLength": len(wgt_bytes)},
    ]
    next_bv = 4

    accessors = [
        {"bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": num_all_verts, "type": "VEC3",
         "min": [min(xs), min(ys), min(zs)], "max": [max(xs), max(ys), max(zs)]},
        {"bufferView": 1, "byteOffset": 0, "componentType": 5126, "count": num_all_verts, "type": "VEC3"},
        {"bufferView": 2, "byteOffset": 0, "componentType": 5121, "count": num_all_verts, "type": "VEC4"},
        {"bufferView": 3, "byteOffset": 0, "componentType": 5126, "count": num_all_verts, "type": "VEC4"},
    ]
    next_acc = 4

    col_acc_idx = None
    if all_col:
        col_acc_idx = next_acc
        accessors.append(
            {"bufferView": next_bv, "byteOffset": 0, "componentType": 5126, "count": num_all_verts, "type": "VEC3"}
        )
        bv_list.append({"buffer": 0, "byteOffset": col_off, "byteLength": len(col_bytes)})
        next_bv += 1
        next_acc += 1

    uv_acc_idx = None
    if has_uv:
        uv_acc_idx = next_acc
        accessors.append(
            {"bufferView": next_bv, "byteOffset": 0, "componentType": 5126, "count": num_all_verts, "type": "VEC2"}
        )
        bv_list.append({"buffer": 0, "byteOffset": uv_off, "byteLength": len(uv_bytes)})
        next_bv += 1
        next_acc += 1

    body_idx_acc_idx = next_acc
    accessors.append(
        {"bufferView": next_bv, "byteOffset": 0, "componentType": 5123, "count": num_body_indices, "type": "SCALAR"}
    )
    bv_list.append({"buffer": 0, "byteOffset": idx_off, "byteLength": len(idx_bytes)})
    next_bv += 1
    next_acc += 1

    ibm_acc_idx = next_acc
    accessors.append(
        {"bufferView": next_bv, "byteOffset": 0, "componentType": 5126, "count": len(ibm) // 16, "type": "MAT4"}
    )
    bv_list.append({"buffer": 0, "byteOffset": ibm_off, "byteLength": len(ibm_bytes)})
    buffer_views = bv_list

    if all_col and has_uv:
        sm_bv_col = 4
        sm_bv_idx = 6
        sm_bv_ibm = 7
    elif all_col and not has_uv:
        sm_bv_col = 4
        sm_bv_idx = 5
        sm_bv_ibm = 6
    elif not all_col and has_uv:
        sm_bv_col = None
        sm_bv_idx = 5
        sm_bv_ibm = 6
    else:
        sm_bv_col = None
        sm_bv_idx = 4
        sm_bv_ibm = 5

    joint_node_indices = [node_indices[b] for b, _ in BONE_HIERARCHY if b in node_indices]

    from .material_generator import make_material, embed_image_as_texture, render_diffuse_texture, generate_normal_map, generate_metallic_roughness_map
    from .texture_generator import generate_uv_coordinates

    body_color: list[float] = [0.7, 0.7, 0.7]
    if not has_sf3d_tex and source_image_path and len(all_pos) >= 3:
        from .texture_generator import compute_vertex_colors
        center_idx = len(all_pos) // 3 // 2
        tmp_colors = compute_vertex_colors(all_pos, source_image_path, default_color=(0.7, 0.7, 0.7))
        if tmp_colors and len(tmp_colors) >= 3:
            body_color = [tmp_colors[0], tmp_colors[1], tmp_colors[2]]

    body_material_idx = None
    has_submeshes = bool(clothing_meshes or face_meshes or hair_meshes or lrm_mesh_data)
    if has_submeshes:
        body_material_idx = 0
        gltf["materials"] = [make_material("skin", base_color=body_color)]
        for cr in clothing_ranges:
            preset = "leather" if _is_dark_color(cr["color"]) else "cloth"
            gltf["materials"].append(make_material(preset, base_color=cr["color"]))
        for fr in face_ranges:
            gltf["materials"].append(make_material(
                "skin", base_color=fr["color"],
                emissive=fr.get("emissive", 0.0),
                emissive_color=[1.0, 1.0, 1.0] if fr.get("material_hint") == "eye" else None,
            ))
        for hr in hair_ranges:
            gltf["materials"].append(make_material("hair", base_color=hr["color"]))
        for ar in accessory_ranges:
            gltf["materials"].append(make_material("accessory", base_color=ar["color"]))

    if has_sf3d_tex:
        tex_list = lrm_mesh_data["textures"]
        for ti, tex_data in enumerate(tex_list):
            try:
                img_bytes = tex_data["data"]
                mime = tex_data.get("mimeType", "image/png")
                bv_idx = len(bv_list)
                img_off = len(byte_buffer_mutable)
                byte_buffer_mutable.extend(img_bytes)
                pad_img = (4 - len(img_bytes) % 4) % 4
                byte_buffer_mutable.extend(b"\x00" * pad_img)
                bv_list.append({"buffer": 0, "byteOffset": img_off, "byteLength": len(img_bytes)})
                img_idx = len(gltf.get("images", []))
                gltf.setdefault("images", []).append({"mimeType": mime, "bufferView": bv_idx})
                tex_idx = len(gltf.get("textures", []))
                gltf.setdefault("textures", []).append({"sampler": 0, "source": img_idx})
                gltf.setdefault("samplers", []).append({
                    "magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497,
                })
                if gltf.get("materials") and len(gltf["materials"]) > 0:
                    body_mat = gltf["materials"][0]
                    body_mat.setdefault("pbrMetallicRoughness", {})
                    if ti == 0:
                        body_mat["pbrMetallicRoughness"]["baseColorTexture"] = {"index": tex_idx, "texCoord": 0}
                    elif ti == 1:
                        body_mat["normalTexture"] = {"index": tex_idx, "texCoord": 0}
            except Exception:
                pass
    elif source_image_path and has_submeshes:
        try:
            png_data = render_diffuse_texture(source_image_path, uvs)
            bv_idx = len(bv_list)
            img_off = len(byte_buffer_mutable)
            byte_buffer_mutable.extend(png_data)
            pad_img = (4 - len(png_data) % 4) % 4
            byte_buffer_mutable.extend(b"\x00" * pad_img)
            bv_list.append({"buffer": 0, "byteOffset": img_off, "byteLength": len(png_data)})
            img_idx = len(gltf.get("images", []))
            gltf.setdefault("images", []).append({"mimeType": "image/png", "bufferView": bv_idx})
            tex_idx = len(gltf.get("textures", []))
            gltf.setdefault("textures", []).append({"sampler": 0, "source": img_idx})
            gltf.setdefault("samplers", []).append({
                "magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497,
            })
            if gltf.get("materials") and len(gltf["materials"]) > 0:
                body_mat = gltf["materials"][0]
                body_mat.setdefault("pbrMetallicRoughness", {})
                body_mat["pbrMetallicRoughness"]["baseColorTexture"] = {"index": tex_idx, "texCoord": 0}

            try:
                normal_png = generate_normal_map(source_image_path)
                bv_idx = len(bv_list)
                img_off = len(byte_buffer_mutable)
                byte_buffer_mutable.extend(normal_png)
                pad_img = (4 - len(normal_png) % 4) % 4
                byte_buffer_mutable.extend(b"\x00" * pad_img)
                bv_list.append({"buffer": 0, "byteOffset": img_off, "byteLength": len(normal_png)})
                img_idx = len(gltf.get("images", []))
                gltf.setdefault("images", []).append({"mimeType": "image/png", "bufferView": bv_idx})
                tex_nrm_idx = len(gltf.get("textures", []))
                gltf.setdefault("textures", []).append({"sampler": 0, "source": img_idx})
                gltf.setdefault("samplers", []).append({
                    "magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497,
                })
                if gltf.get("materials") and len(gltf["materials"]) > 0:
                    gltf["materials"][0]["normalTexture"] = {"index": tex_nrm_idx, "texCoord": 0}
            except Exception:
                pass

            try:
                mr_png = generate_metallic_roughness_map(source_image_path, character_dna=character_dna)
                bv_idx = len(bv_list)
                img_off = len(byte_buffer_mutable)
                byte_buffer_mutable.extend(mr_png)
                pad_img = (4 - len(mr_png) % 4) % 4
                byte_buffer_mutable.extend(b"\x00" * pad_img)
                bv_list.append({"buffer": 0, "byteOffset": img_off, "byteLength": len(mr_png)})
                img_idx = len(gltf.get("images", []))
                gltf.setdefault("images", []).append({"mimeType": "image/png", "bufferView": bv_idx})
                tex_mr_idx = len(gltf.get("textures", []))
                gltf.setdefault("textures", []).append({"sampler": 0, "source": img_idx})
                gltf.setdefault("samplers", []).append({
                    "magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497,
                })
                if gltf.get("materials") and len(gltf["materials"]) > 0:
                    gltf["materials"][0].setdefault("pbrMetallicRoughness", {})
                    gltf["materials"][0]["pbrMetallicRoughness"]["metallicRoughnessTexture"] = {"index": tex_mr_idx, "texCoord": 0}
            except Exception:
                pass
        except Exception:
            pass
    elif procedural_textures and has_submeshes and uvs and len(uvs) >= 3:
        # Pure procedural character (no source image, no SF3D): embed the
        # generated detail albedo + normal so the GLB ships a textured skin
        # instead of flat COLOR_0 only. Mirrors the SF3D/image texture wiring.
        try:
            tex_indices: dict[str, int] = {}
            for tex in procedural_textures:
                kind = tex.get("kind")
                data = tex.get("data")
                if not data:
                    continue
                mime = tex.get("mimeType", "image/png")
                bv_idx = len(bv_list)
                img_off = len(byte_buffer_mutable)
                byte_buffer_mutable.extend(data)
                pad_img = (4 - len(data) % 4) % 4
                byte_buffer_mutable.extend(b"\x00" * pad_img)
                bv_list.append({"buffer": 0, "byteOffset": img_off, "byteLength": len(data)})
                img_idx = len(gltf.get("images", []))
                gltf.setdefault("images", []).append({"mimeType": mime, "bufferView": bv_idx})
                tex_idx = len(gltf.get("textures", []))
                gltf.setdefault("textures", []).append({"sampler": 0, "source": img_idx})
                gltf.setdefault("samplers", []).append({
                    "magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497,
                })
                tex_indices[kind] = tex_idx
            if gltf.get("materials") and len(gltf["materials"]) > 0:
                body_mat = gltf["materials"][0]
                body_mat.setdefault("pbrMetallicRoughness", {})
                if "albedo" in tex_indices:
                    body_mat["pbrMetallicRoughness"]["baseColorTexture"] = {
                        "index": tex_indices["albedo"], "texCoord": 0}
                if "normal" in tex_indices:
                    body_mat["normalTexture"] = {"index": tex_indices["normal"], "texCoord": 0}
        except Exception:
            pass

    meshes: list[dict[str, Any]] = []

    body_attrs = {"POSITION": 0, "NORMAL": 1, "JOINTS_0": 2, "WEIGHTS_0": 3}
    if col_acc_idx is not None:
        body_attrs["COLOR_0"] = col_acc_idx
    if uv_acc_idx is not None:
        body_attrs["TEXCOORD_0"] = uv_acc_idx
    body_prims = [{
        "attributes": body_attrs,
        "indices": body_idx_acc_idx,
    }]
    if body_material_idx is not None:
        body_prims[0]["material"] = body_material_idx
    meshes.append({"primitives": body_prims})

    mesh_node_idx = len(nodes)
    nodes.append({
        "name": "SkeletonMesh",
        "mesh": 0,
        "skin": 0,
    })
    gltf["scenes"][0]["nodes"].append(mesh_node_idx)


    def _add_sub_mesh_accessors(
        ranges: list[dict[str, Any]],
        mat_base: int,
    ) -> None:
        nonlocal byte_buffer_mutable
        for i, r in enumerate(ranges):
            sv = r["start_vert"]
            nv = r["num_verts"]
            ni = r["num_indices"]

            bv_pos = len(bv_list)
            bv_list.append({"buffer": 0, "byteOffset": pos_off + sv * 12, "byteLength": nv * 12})
            bv_nrm = len(bv_list)
            bv_list.append({"buffer": 0, "byteOffset": nrm_off + sv * 12, "byteLength": nv * 12})
            bv_jnt = len(bv_list)
            bv_list.append({"buffer": 0, "byteOffset": jnt_off + sv * 4, "byteLength": nv * 4})
            bv_wgt = len(bv_list)
            bv_list.append({"buffer": 0, "byteOffset": wgt_off + sv * 16, "byteLength": nv * 16})

            a_pos = len(accessors)
            accessors.append({"bufferView": bv_pos, "byteOffset": 0, "componentType": 5126, "count": nv, "type": "VEC3"})
            a_nrm = len(accessors)
            accessors.append({"bufferView": bv_nrm, "byteOffset": 0, "componentType": 5126, "count": nv, "type": "VEC3"})
            a_jnt = len(accessors)
            accessors.append({"bufferView": bv_jnt, "byteOffset": 0, "componentType": 5121, "count": nv, "type": "VEC4"})
            a_wgt = len(accessors)
            accessors.append({"bufferView": bv_wgt, "byteOffset": 0, "componentType": 5126, "count": nv, "type": "VEC4"})

            attrs = {"POSITION": a_pos, "NORMAL": a_nrm, "JOINTS_0": a_jnt, "WEIGHTS_0": a_wgt}

            orig_idx = struct.pack(f"<{ni}H", *r["indices"])
            idx_off = len(byte_buffer_mutable)
            byte_buffer_mutable += orig_idx
            bv_idx = len(bv_list)
            bv_list.append({"buffer": 0, "byteOffset": idx_off, "byteLength": len(orig_idx)})
            a_idx = len(accessors)
            accessors.append({"bufferView": bv_idx, "byteOffset": 0, "componentType": 5123, "count": ni, "type": "SCALAR"})

            mesh_name = r["name"]
            midx = len(meshes)
            meshes.append({
                "primitives": [{
                    "attributes": attrs,
                    "indices": a_idx,
                    "material": mat_base + i,
                }],
            })
            mesh_node = len(nodes)
            nodes.append({"name": mesh_name, "mesh": midx, "skin": 0})
            gltf["scenes"][0]["nodes"].append(mesh_node)

    _add_sub_mesh_accessors(clothing_ranges, 1)
    mat_offset = len(clothing_ranges) + 1
    _add_sub_mesh_accessors(face_ranges, mat_offset)
    mat_offset = mat_offset + len(face_ranges)
    _add_sub_mesh_accessors(hair_ranges, mat_offset)
    mat_offset = mat_offset + len(hair_ranges)
    _add_sub_mesh_accessors(accessory_ranges, mat_offset)

    gltf["nodes"] = nodes
    gltf["meshes"] = meshes
    gltf["skins"] = [{
        "inverseBindMatrices": ibm_acc_idx,
        "joints": joint_node_indices,
        "skeleton": node_indices.get("Hips", 0),
    }]
    final_binary = bytes(byte_buffer_mutable)
    gltf["accessors"] = accessors
    gltf["bufferViews"] = buffer_views
    gltf["buffers"] = [{"byteLength": len(final_binary)}]

    return _to_native(gltf), final_binary


def gltf_to_json(gltf: dict[str, Any]) -> str:
    return json.dumps(gltf, indent=2)


def write_glb(
    gltf: dict[str, Any],
    binary_data: bytes,
    output_path: str,
) -> str:
    gltf = copy.deepcopy(gltf)
    gltf.pop("buffers", None)
    gltf["buffers"] = [{"byteLength": len(binary_data)}]

    json_str = json.dumps(gltf, indent=2)
    json_bytes = json_str.encode("utf-8")
    json_pad = (4 - len(json_bytes) % 4) % 4
    json_bytes += b" " * json_pad

    bin_pad = (4 - len(binary_data) % 4) % 4
    binary_padded = binary_data + b"\x00" * bin_pad

    header = struct.pack("<I", 0x46546C67) + struct.pack("<II", 2, 0)
    json_chunk = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    bin_chunk = struct.pack("<II", len(binary_padded), 0x004E4942) + binary_padded
    total = 12 + len(json_chunk) + len(bin_chunk)
    header = struct.pack("<I", 0x46546C67) + struct.pack("<II", 2, total)

    with open(output_path, "wb") as f:
        f.write(header + json_chunk + bin_chunk)
    return output_path


def load_glb(path: str) -> tuple[dict[str, Any], bytes]:
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"glTF":
        raise ValueError(f"Not a GLB file: {path}")
    ver, length = struct.unpack_from("<II", data, 4)
    if ver != 2:
        raise ValueError(f"Unsupported GLB version: {ver}")
    pos = 12
    json_data = None
    bin_data = b""
    while pos < len(data):
        chunk_len, chunk_type = struct.unpack_from("<II", data, pos)
        pos += 8
        chunk_data = data[pos : pos + chunk_len]
        pos += chunk_len
        if chunk_type == 0x4E4F534A:
            json_data = json.loads(chunk_data.decode("utf-8").rstrip(" \n\r\t"))
        elif chunk_type == 0x004E4942:
            bin_data = chunk_data
    if json_data is None:
        raise ValueError(f"No JSON chunk in GLB: {path}")
    return json_data, bin_data


def export_gltf_file(
    points_3d: dict[str, tuple[float, float, float]],
    output_path: str,
    y_up: bool = True,
    global_scale: float = 1.0,
) -> str:
    gltf = build_gltf(points_3d, y_up=y_up, global_scale=global_scale)
    with open(output_path, "w") as f:
        json.dump(gltf, f, indent=2)
    return output_path


def validate_mecanim_compliance(
    gltf: dict[str, Any],
) -> dict[str, Any]:
    # glTF node names are Unity Humanoid names; validate against that set.
    node_names = {n.get("name", "") for n in gltf.get("nodes", [])}
    required = UNITY_HUMANOID_BONES
    found = [b for b in required if b in node_names]
    missing = [b for b in required if b not in node_names]
    return {
        "total_required": len(required),
        "bones_found": len(found),
        "bones_missing": missing,
        "compliant": len(missing) == 0,
        "found_bones": found,
    }
