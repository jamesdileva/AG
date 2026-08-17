from __future__ import annotations
import math
import struct
from typing import Any
import numpy as np

from .config import MECANIM_BONES
from .gltf_exporter import BONE_HIERARCHY, _find_child, _quaternion_from_to, _normalize, _to_native, build_gltf, build_gltf_with_mesh

REST_POSE_BONES = [
    "Hips", "Spine", "Chest", "Neck", "Head",
    "LeftShoulder", "LeftUpperArm", "LeftLowerArm", "LeftHand",
    "RightShoulder", "RightUpperArm", "RightLowerArm", "RightHand",
    "LeftUpperLeg", "LeftLowerLeg", "LeftFoot",
    "RightUpperLeg", "RightLowerLeg", "RightFoot",
]

PARENT_MAP = {child: parent for child, parent in BONE_HIERARCHY if parent is not None and child in REST_POSE_BONES}


def compute_bone_directions(
    points_3d: dict[str, tuple[float, float, float]],
) -> dict[str, tuple[float, float, float]]:
    directions: dict[str, tuple[float, float, float]] = {}
    for child, parent in PARENT_MAP.items():
        if child in points_3d and parent in points_3d:
            cx, cy, cz = points_3d[child]
            px, py, pz = points_3d[parent]
            dx, dy, dz = cx - px, cy - py, cz - pz
            directions[child] = _normalize((dx, dy, dz))
    return directions


def compute_bone_lengths_map(
    points_3d: dict[str, tuple[float, float, float]],
) -> dict[str, float]:
    lengths: dict[str, float] = {}
    for child, parent in PARENT_MAP.items():
        if child in points_3d and parent in points_3d:
            cx, cy, cz = points_3d[child]
            px, py, pz = points_3d[parent]
            d = math.sqrt((cx - px) ** 2 + (cy - py) ** 2 + (cz - pz) ** 2)
            lengths[child] = d
    return lengths


def lock_bone_lengths(
    action_pose: dict[str, tuple[float, float, float]],
    rest_lengths: dict[str, float],
) -> dict[str, tuple[float, float, float]]:
    result = dict(action_pose)
    for child, parent in PARENT_MAP.items():
        if child not in action_pose or parent not in action_pose:
            continue
        if child not in rest_lengths:
            continue
        target_len = rest_lengths[child]
        if target_len < 1e-8:
            continue
        px, py, pz = result[parent]
        cx, cy, cz = result[child]
        dx, dy, dz = cx - px, cy - py, cz - pz
        current_len = math.sqrt(dx * dx + dy * dy + dz * dz)
        if current_len < 1e-8:
            continue
        scale = target_len / current_len
        result[child] = (
            px + dx * scale,
            py + dy * scale,
            pz + dz * scale,
        )
    return result


def _find_first_child(
    bone_name: str,
    points_3d: dict[str, tuple[float, float, float]],
) -> str | None:
    """Find the first child of bone_name in BONE_HIERARCHY that exists in points_3d.
    This avoids _find_child which returns twist bones that may not be in points_3d."""
    for child, parent in BONE_HIERARCHY:
        if parent == bone_name and child in points_3d:
            return child
    return None


def compute_bone_rest_rotations(
    points_3d: dict[str, tuple[float, float, float]],
) -> dict[str, list[float]]:
    """Compute rest-pose quaternion for each bone using bone→child direction.
    Matches _compute_local_transforms in gltf_exporter.py so that the
    returned rotations are identical to the node bind rotations."""
    rotations: dict[str, list[float]] = {}
    for bone_name, _ in BONE_HIERARCHY:
        if bone_name not in points_3d:
            continue
        wp = points_3d[bone_name]
        child = _find_first_child(bone_name, points_3d)
        if child and child in points_3d:
            cp = points_3d[child]
            direction = (cp[0] - wp[0], cp[1] - wp[1], cp[2] - wp[2])
            rotations[bone_name] = _quaternion_from_to((0.0, 1.0, 0.0), direction)
        else:
            rotations[bone_name] = [0.0, 0.0, 0.0, 1.0]
    return rotations


def _quaternion_multiply(
    q1: list[float], q2: list[float]
) -> list[float]:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return [
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ]


def _quaternion_conjugate(q: list[float]) -> list[float]:
    return [-q[0], -q[1], -q[2], q[3]]


def compute_pose_deltas(
    action_pose: dict[str, tuple[float, float, float]],
    rest_pose: dict[str, tuple[float, float, float]],
    rest_rotations: dict[str, list[float]],
) -> dict[str, list[float]]:
    deltas: dict[str, list[float]] = {}
    action_rots = compute_bone_rest_rotations(action_pose)

    for bone_name in REST_POSE_BONES:
        if bone_name not in action_rots or bone_name not in rest_rotations:
            continue
        r_rest = rest_rotations[bone_name]
        r_action = action_rots[bone_name]
        r_rest_conj = _quaternion_conjugate(r_rest)
        delta = _quaternion_multiply(r_action, r_rest_conj)
        mag = math.sqrt(sum(v * v for v in delta))
        if mag > 1e-8:
            delta = [v / mag for v in delta]
        else:
            delta = [0.0, 0.0, 0.0, 1.0]
        deltas[bone_name] = delta

    return deltas


def unwrap_quaternion_frames(
    bone_quats: list[list[float]], num_frames: int,
) -> list[list[float]]:
    result = []
    for bq in bone_quats:
        frames = [bq[i*4:(i+1)*4] for i in range(num_frames)]
        for i in range(1, num_frames):
            dot = frames[i-1][0]*frames[i][0] + frames[i-1][1]*frames[i][1] \
                + frames[i-1][2]*frames[i][2] + frames[i-1][3]*frames[i][3]
            if dot < 0.0:
                frames[i] = [-v for v in frames[i]]
        result.append([v for f in frames for v in f])
    return result


def lock_foot_contact_frames(
    frames: list[dict[str, tuple[float, float, float]]],
    rest_lengths: dict[str, float],
) -> list[dict[str, tuple[float, float, float]]]:
    foot_bones = ["LeftFoot", "RightFoot"]
    leg_upper = {"LeftFoot": "LeftUpperLeg", "RightFoot": "RightUpperLeg"}
    leg_lower = {"LeftFoot": "LeftLowerLeg", "RightFoot": "RightLowerLeg"}

    ground_y = float("inf")
    if frames:
        for fb in foot_bones:
            if fb in frames[0]:
                ground_y = min(ground_y, frames[0][fb][1])

    result = []
    for frame in frames:
        frame = dict(frame)
        for fb in foot_bones:
            if fb not in frame:
                continue
            fx, fy, fz = frame[fb]
            dy = ground_y - fy
            if abs(dy) < 0.005:
                continue
            if fy <= ground_y:
                upper = leg_upper.get(fb)
                lower = leg_lower.get(fb)
                if lower in frame:
                    lx, ly, lz = frame[lower]
                    frame[lower] = (lx, ly + dy, lz)
                if upper in frame:
                    ux, uy, uz = frame[upper]
                    frame[upper] = (ux, uy + dy, uz)
                frame[fb] = (fx, ground_y, fz)
        result.append(frame)
    return result


def compute_root_motion(
    frames: list[dict[str, tuple[float, float, float]]],
) -> list[tuple[float, float, float]]:
    displacements: list[tuple[float, float, float]] = []
    prev_hips = None
    for frame in frames:
        hips = frame.get("Hips", (0.0, 0.0, 0.0))
        if prev_hips is None:
            displacements.append((0.0, 0.0, 0.0))
        else:
            displacements.append((
                hips[0] - prev_hips[0],
                hips[1] - prev_hips[1],
                hips[2] - prev_hips[2],
            ))
        prev_hips = hips
    return displacements


def _twist_from_parent(parent_q: list[float]) -> list[float]:
    """Extract Y-axis twist component from a parent bone quaternion.
    Uses atan2(y, w) to get the Y-twist angle, which correctly
    returns 0 for identity quaternions (vs the previous broken formula
    that returned pi for identity, causing twist bones to snap 180deg at frame 0).
    """
    x, y, z, w = parent_q
    twist_y = 2.0 * math.atan2(y, w)
    half = twist_y * 0.5
    return [0.0, math.sin(half), 0.0, math.cos(half)]


def _build_animated_gltf_data(
    rest_skeleton: dict[str, tuple[float, float, float]],
    action_frames: list[dict[str, tuple[float, float, float]]],
    frame_steps: list[int] | None = None,
    y_up: bool = True,
    global_scale: float = 1.0,
    animation_name: str = "Action",
    build_mesh: bool = False,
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
    root_motion: bool = False,
) -> tuple[dict[str, Any], bytes]:
    if not action_frames:
        raise ValueError("action_frames must contain at least one frame")

    if build_mesh:
        base_gltf, mesh_binary = build_gltf_with_mesh(
            rest_skeleton, y_up=y_up, global_scale=global_scale, thickness_ratio=thickness_ratio,
            clothing_meshes=clothing_meshes,
            face_meshes=face_meshes,
            hair_meshes=hair_meshes,
            accessory_meshes=accessory_meshes,
            source_image_path=source_image_path,
            lrm_mesh_data=lrm_mesh_data,
            character_dna=character_dna,
            use_heat_skinning=use_heat_skinning,
            subdivide=subdivide,
            uvs=uvs,
            procedural_textures=procedural_textures,
        )
        mesh_size = len(mesh_binary)
    else:
        base_gltf = build_gltf(rest_skeleton, y_up=y_up, global_scale=global_scale)
        mesh_binary = b""
        mesh_size = 0

    node_list = base_gltf["nodes"]
    node_indices = {n["name"]: i for i, n in enumerate(node_list)}

    rest_rotations = compute_bone_rest_rotations(rest_skeleton)
    rest_lengths = compute_bone_lengths_map(rest_skeleton)

    processed_frames = []
    for frame in action_frames:
        locked = lock_bone_lengths(frame, rest_lengths)
        processed_frames.append(locked)

    processed_frames = lock_foot_contact_frames(processed_frames, rest_lengths)

    if frame_steps is None:
        frame_steps = list(range(len(processed_frames)))

    num_frames = len(processed_frames)

    times = [float(t) for t in frame_steps]

    anim_bones = [b for b in REST_POSE_BONES if b in node_indices]

    TWIST_PARENT: dict[str, str] = {
        "LeftUpperArmTwist": "LeftUpperArm",
        "RightUpperArmTwist": "RightUpperArm",
        "LeftUpperLegTwist": "LeftUpperLeg",
        "RightUpperLegTwist": "RightUpperLeg",
    }
    twist_bones = [b for b in TWIST_PARENT if b in node_indices and TWIST_PARENT[b] in node_indices]

    # Compute absolute animation rotations (not deltas) for each frame
    # by calling compute_pose_deltas with the full frame skeleton,
    # then multiplying each delta by the bind-pose rest rotation.
    bone_quats: list[list[float]] = [[] for _ in range(len(anim_bones))]
    for frame_idx in range(num_frames):
        frame = processed_frames[frame_idx]
        deltas = compute_pose_deltas(frame, rest_skeleton, rest_rotations)
        for bi, bone_name in enumerate(anim_bones):
            delta = deltas.get(bone_name, [0.0, 0.0, 0.0, 1.0])
            rest_q = rest_rotations.get(bone_name, [0.0, 0.0, 0.0, 1.0])
            q = _quaternion_multiply(delta, rest_q)
            bone_quats[bi].extend(q)

    bone_quats = unwrap_quaternion_frames(bone_quats, num_frames)

    for twist_name in twist_bones:
        parent_name = TWIST_PARENT[twist_name]
        parent_idx = anim_bones.index(parent_name) if parent_name in anim_bones else -1
        if parent_idx < 0:
            continue
        frames_q: list[float] = []
        for fi in range(num_frames):
            base = bone_quats[parent_idx][fi * 4 : (fi + 1) * 4]
            frames_q.extend(_twist_from_parent(base))
        bone_quats.append(frames_q)
        anim_bones.append(twist_name)

    time_bytes = len(times) * 4
    per_bone_bytes = num_frames * 4 * 4
    total_data_bytes = time_bytes + len(bone_quats) * per_bone_bytes
    pad = (4 - total_data_bytes % 4) % 4

    byte_buffer = b""
    for t in times:
        byte_buffer += struct.pack("<f", t)
    for bq in bone_quats:
        for v in bq:
            byte_buffer += struct.pack("<f", v)
    byte_buffer += b"\x00" * pad

    anim_bv_idx = len(base_gltf.get("bufferViews", []))
    anim_acc_base = len(base_gltf.get("accessors", []))

    accessors = [
        {
            "bufferView": anim_bv_idx,
            "byteOffset": 0,
            "componentType": 5126,
            "count": len(times),
            "type": "SCALAR",
            "min": [min(times)],
            "max": [max(times)],
        },
    ]
    for bi in range(len(anim_bones)):
        accessors.append({
            "bufferView": anim_bv_idx,
            "byteOffset": time_bytes + bi * per_bone_bytes,
            "componentType": 5126,
            "count": num_frames,
            "type": "VEC4",
        })

    anim = {
        "name": animation_name,
        "channels": [],
        "samplers": [],
    }
    for si, bone_name in enumerate(anim_bones):
        node_idx = node_indices[bone_name]
        anim["channels"].append({
            "sampler": si,
            "target": {"node": node_idx, "path": "rotation"},
        })
        anim["samplers"].append({
            "input": anim_acc_base,
            "interpolation": "LINEAR",
            "output": anim_acc_base + si + 1,
        })

    # Root motion: Hips translation channel (relative to first frame).
    if root_motion and "Hips" in node_indices and len(processed_frames) >= 2:
        root_node = node_indices["Hips"]
        root_rest = rest_skeleton.get("Hips", (0.0, 0.0, 0.0))
        root_first = processed_frames[0].get("Hips", root_rest)
        hip_trans: list[float] = []
        for frame in processed_frames:
            hp = frame.get("Hips", root_rest)
            hip_trans.extend([
                (hp[0] - root_first[0]) * global_scale,
                (hp[1] - root_first[1]) * global_scale,
                (hp[2] - root_first[2]) * global_scale,
            ])
        # Pack translation data into byte buffer
        trans_offset = len(byte_buffer)
        for v in hip_trans:
            byte_buffer += struct.pack("<f", v)
        trans_bytes = len(hip_trans) * 4
        pad2 = (4 - trans_bytes % 4) % 4
        byte_buffer += b"\x00" * pad2
        total_data_bytes += trans_bytes + pad2

        trans_bv_idx = len(base_gltf.get("bufferViews", []))
        base_gltf.setdefault("bufferViews", []).append(
            {"buffer": 0, "byteOffset": mesh_size + trans_offset, "byteLength": trans_bytes},
        )
        trans_acc_idx = len(base_gltf.get("accessors", []))
        base_gltf.setdefault("accessors", []).append({
            "bufferView": trans_bv_idx,
            "byteOffset": 0,
            "componentType": 5126,
            "count": num_frames,
            "type": "VEC3",
        })
        trans_sampler_idx = len(anim["samplers"])
        anim["channels"].append({
            "sampler": trans_sampler_idx,
            "target": {"node": root_node, "path": "translation"},
        })
        anim["samplers"].append({
            "input": anim_acc_base,
            "interpolation": "LINEAR",
            "output": trans_acc_idx,
        })

    combined_binary = mesh_binary + byte_buffer
    gltf = dict(base_gltf)
    gltf.setdefault("accessors", []).extend(accessors)
    gltf.setdefault("bufferViews", []).append(
        {"buffer": 0, "byteOffset": mesh_size, "byteLength": total_data_bytes},
    )
    gltf["buffers"] = [{"byteLength": len(combined_binary)}]
    gltf.setdefault("animations", []).append(anim)

    return _to_native(gltf), combined_binary


def build_animated_gltf(
    rest_skeleton: dict[str, tuple[float, float, float]],
    action_frames: list[dict[str, tuple[float, float, float]]],
    frame_steps: list[int] | None = None,
    y_up: bool = True,
    global_scale: float = 1.0,
    animation_name: str = "Action",
    build_mesh: bool = False,
    thickness_ratio: float = 0.08,
    root_motion: bool = False,
) -> dict[str, Any]:
    import base64
    gltf, byte_buffer = _build_animated_gltf_data(
        rest_skeleton, action_frames,
        frame_steps=frame_steps, y_up=y_up,
        global_scale=global_scale, animation_name=animation_name,
        build_mesh=build_mesh, thickness_ratio=thickness_ratio,
        root_motion=root_motion,
    )
    uri = base64.b64encode(byte_buffer).decode("ascii")
    gltf["buffers"][0]["uri"] = f"data:application/octet-stream;base64,{uri}"
    return gltf


def export_animated_gltf_file(
    rest_skeleton: dict[str, tuple[float, float, float]],
    action_frames: list[dict[str, tuple[float, float, float]]],
    output_path: str,
    frame_steps: list[int] | None = None,
    y_up: bool = True,
    global_scale: float = 1.0,
    animation_name: str = "Action",
    build_mesh: bool = False,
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
    root_motion: bool = False,
) -> str:
    from .gltf_exporter import write_glb
    gltf, byte_buffer = _build_animated_gltf_data(
        rest_skeleton, action_frames,
        frame_steps=frame_steps,
        y_up=y_up,
        global_scale=global_scale,
        animation_name=animation_name,
        build_mesh=build_mesh,
        thickness_ratio=thickness_ratio,
        clothing_meshes=clothing_meshes,
        face_meshes=face_meshes,
        hair_meshes=hair_meshes,
        accessory_meshes=accessory_meshes,
        source_image_path=source_image_path,
        lrm_mesh_data=lrm_mesh_data,
        character_dna=character_dna,
        use_heat_skinning=use_heat_skinning,
        subdivide=subdivide,
        uvs=uvs,
        procedural_textures=procedural_textures,
        root_motion=root_motion,
    )
    if output_path.lower().endswith(".gltf"):
        output_path = output_path.rsplit(".", 1)[0] + ".glb"
    return write_glb(gltf, byte_buffer, output_path)
