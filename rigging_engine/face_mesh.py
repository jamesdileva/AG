from __future__ import annotations
import math
from typing import Any


FACE_COLORS: dict[str, list[float]] = {
    "eye_white": [0.95, 0.95, 0.95],
    "eye_pupil": [0.1, 0.1, 0.1],
    "nose": [0.85, 0.65, 0.55],
    "mouth": [0.6, 0.2, 0.2],
    "ear": [0.82, 0.62, 0.52],
    "jaw": [0.85, 0.65, 0.55],
}


def _sphere(
    center: tuple[float, float, float],
    radius: float,
    joint_idx: int,
    segments: int = 8,
    rings: int = 4,
) -> tuple[list[float], list[float], list[float], list[int], list[float]]:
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
) -> tuple[list[float], list[float], list[float], list[int], list[float]]:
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


def _quad(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    p3: tuple[float, float, float],
    joint_idx: int,
) -> tuple[list[float], list[float], list[float], list[int], list[float]]:
    cx = (p0[0] + p1[0] + p2[0] + p3[0]) / 4
    cy = (p0[1] + p1[1] + p2[1] + p3[1]) / 4
    cz = (p0[2] + p1[2] + p2[2] + p3[2]) / 4
    e1x = p1[0] - p0[0]; e1y = p1[1] - p0[1]; e1z = p1[2] - p0[2]
    e2x = p3[0] - p0[0]; e2y = p3[1] - p0[1]; e2z = p3[2] - p0[2]
    nx = e1y * e2z - e1z * e2y
    ny = e1z * e2x - e1x * e2z
    nz = e1x * e2y - e1y * e2x
    nm = math.sqrt(nx * nx + ny * ny + nz * nz)
    if nm > 1e-10:
        nx /= nm; ny /= nm; nz /= nm
    else:
        nx, ny, nz = 0, 0, 1
    positions: list[float] = []
    normals: list[float] = []
    joints: list[int] = []
    weights: list[float] = []
    for v in (p0, p1, p2, p3):
        positions.extend([v[0], v[1], v[2]])
        normals.extend([nx, ny, nz])
        joints.extend([joint_idx, 0, 0, 0])
        weights.extend([1.0, 0.0, 0.0, 0.0])
    indices = [0, 1, 2, 0, 2, 3]
    return positions, normals, indices, joints, weights


def build_face_meshes(
    rest_skeleton: dict[str, tuple[float, float, float]],
    bone_hierarchy: list[tuple[str, str | None]],
    node_indices: dict[str, int],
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

    meshes: list[dict[str, Any]] = []

    def _make_mesh(
        name: str,
        positions: list[float],
        normals: list[float],
        indices: list[int],
        joints: list[int],
        weights: list[float],
        color: list[float],
    ) -> None:
        if len(indices) < 3:
            return
        meshes.append({
            "name": name,
            "positions": positions,
            "normals": normals,
            "indices": indices,
            "joints": joints,
            "weights": weights,
            "color": color,
        })

    eye_r = r * 0.12
    eye_z = rz * 0.85
    eye_y = ry * 0.15
    eye_x = rx * 0.28

    # Left eye
    p, n, idx, j, w = _sphere(
        (head_pos[0] - eye_x, head_pos[1] + eye_y, head_pos[2] + eye_z),
        eye_r, joint_idx, 6, 3,
    )
    _make_mesh("LeftEye", p, n, idx, j, w, FACE_COLORS["eye_white"])

    # Right eye
    p, n, idx, j, w = _sphere(
        (head_pos[0] + eye_x, head_pos[1] + eye_y, head_pos[2] + eye_z),
        eye_r, joint_idx, 6, 3,
    )
    _make_mesh("RightEye", p, n, idx, j, w, FACE_COLORS["eye_white"])

    # Pupils (small dark spheres slightly in front of eyes)
    pupil_r = eye_r * 0.5
    pupil_z = eye_z + eye_r * 0.8
    p, n, idx, j, w = _sphere(
        (head_pos[0] - eye_x, head_pos[1] + eye_y, head_pos[2] + pupil_z),
        pupil_r, joint_idx, 6, 2,
    )
    _make_mesh("LeftPupil", p, n, idx, j, w, FACE_COLORS["eye_pupil"])

    p, n, idx, j, w = _sphere(
        (head_pos[0] + eye_x, head_pos[1] + eye_y, head_pos[2] + pupil_z),
        pupil_r, joint_idx, 6, 2,
    )
    _make_mesh("RightPupil", p, n, idx, j, w, FACE_COLORS["eye_pupil"])

    # Nose (small cone made of quads)
    nose_z = rz * 0.9
    nose_y = ry * -0.05
    nose_r = r * 0.06
    nose_h = r * 0.12
    nose_tip = (head_pos[0], head_pos[1] + nose_y, head_pos[2] + nose_z + nose_h)
    nose_base: list[tuple[float, float, float]] = []
    for i in range(4):
        a = 2 * math.pi * i / 4
        nose_base.append((
            head_pos[0] + nose_r * math.cos(a),
            head_pos[1] + nose_y + nose_r * math.sin(a),
            head_pos[2] + nose_z,
        ))
    np_pos: list[float] = []
    np_nrm: list[float] = []
    np_idx: list[int] = []
    np_jnt: list[int] = []
    np_wgt: list[float] = []
    for i in range(4):
        p0 = nose_base[i]
        p1 = nose_base[(i + 1) % 4]
        pos, nrm, idx, j, w = _quad(p0, p1, nose_tip, nose_tip, joint_idx)
        np_pos.extend(pos)
        np_nrm.extend(nrm)
        np_idx.extend(len(np_jnt) // 4 + ii for ii in idx)
        np_jnt.extend(j)
        np_wgt.extend(w)
    _make_mesh("Nose", np_pos, np_nrm, np_idx, np_jnt, np_wgt, FACE_COLORS["nose"])

    # Mouth (thin curved box)
    mouth_z = rz * 0.82
    mouth_y = ry * -0.22
    mouth_w = r * 0.2
    mouth_h = r * 0.03
    mouth_d = r * 0.04
    m_verts = [
        (head_pos[0] - mouth_w, head_pos[1] + mouth_y - mouth_h, head_pos[2] + mouth_z - mouth_d),
        (head_pos[0] + mouth_w, head_pos[1] + mouth_y - mouth_h, head_pos[2] + mouth_z - mouth_d),
        (head_pos[0] + mouth_w, head_pos[1] + mouth_y + mouth_h, head_pos[2] + mouth_z - mouth_d),
        (head_pos[0] - mouth_w, head_pos[1] + mouth_y + mouth_h, head_pos[2] + mouth_z - mouth_d),
        (head_pos[0] - mouth_w, head_pos[1] + mouth_y - mouth_h, head_pos[2] + mouth_z + mouth_d),
        (head_pos[0] + mouth_w, head_pos[1] + mouth_y - mouth_h, head_pos[2] + mouth_z + mouth_d),
        (head_pos[0] + mouth_w, head_pos[1] + mouth_y + mouth_h, head_pos[2] + mouth_z + mouth_d),
        (head_pos[0] - mouth_w, head_pos[1] + mouth_y + mouth_h, head_pos[2] + mouth_z + mouth_d),
    ]
    m_faces = [
        (0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1),
        (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0),
    ]
    mp_pos: list[float] = []
    mp_nrm: list[float] = []
    mp_idx: list[int] = []
    mp_jnt: list[int] = []
    mp_wgt: list[float] = []
    for f in m_faces:
        pos, nrm, idx, j, w = _quad(
            m_verts[f[0]], m_verts[f[1]], m_verts[f[2]], m_verts[f[3]], joint_idx
        )
        mp_pos.extend(pos)
        mp_nrm.extend(nrm)
        mp_idx.extend(len(mp_jnt) // 4 + ii for ii in idx)
        mp_jnt.extend(j)
        mp_wgt.extend(w)
    _make_mesh("Mouth", mp_pos, mp_nrm, mp_idx, mp_jnt, mp_wgt, FACE_COLORS["mouth"])

    # Ears
    ear_z = rz * 0.3
    ear_rx = r * 0.15
    ear_ry = r * 0.22
    ear_rz = r * 0.06
    p, n, idx, j, w = _ellipsoid(
        (head_pos[0] - rx * 0.95, head_pos[1], head_pos[2] + ear_z),
        ear_rx, ear_ry, ear_rz, joint_idx, 6, 3,
    )
    _make_mesh("LeftEar", p, n, idx, j, w, FACE_COLORS["ear"])

    p, n, idx, j, w = _ellipsoid(
        (head_pos[0] + rx * 0.95, head_pos[1], head_pos[2] + ear_z),
        ear_rx, ear_ry, ear_rz, joint_idx, 6, 3,
    )
    _make_mesh("RightEar", p, n, idx, j, w, FACE_COLORS["ear"])

    # Jaw (chin extension)
    jaw_z = rz * 0.65
    jaw_y = ry * -0.35
    jaw_rx = r * 0.2
    jaw_ry = r * 0.12
    jaw_rz = r * 0.18
    p, n, idx, j, w = _ellipsoid(
        (head_pos[0], head_pos[1] + jaw_y, head_pos[2] + jaw_z),
        jaw_rx, jaw_ry, jaw_rz, joint_idx, 6, 3,
    )
    _make_mesh("Jaw", p, n, idx, j, w, FACE_COLORS["jaw"])

    return meshes
