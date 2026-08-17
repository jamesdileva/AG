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


SKIN_COLORS: dict[str, list[float]] = {
    "light": [0.85, 0.66, 0.54],
    "medium": [0.72, 0.52, 0.38],
    "tan": [0.62, 0.43, 0.30],
    "dark": [0.42, 0.27, 0.18],
    "pale": [0.92, 0.80, 0.72],
}


EYE_COLORS: dict[str, list[float]] = {
    "brown": [0.30, 0.18, 0.10],
    "blue": [0.25, 0.45, 0.75],
    "green": [0.25, 0.60, 0.40],
    "hazel": [0.45, 0.35, 0.18],
    "gray": [0.55, 0.55, 0.58],
    "black": [0.08, 0.08, 0.10],
}


def _parse_color(value: Any) -> list[float] | None:
    """Accept a [r,g,b] list (0-1) or a hex string or a named color key."""
    if value is None:
        return None
    if isinstance(value, (list, tuple)) and len(value) >= 3:
        return [float(value[0]), float(value[1]), float(value[2])]
    if isinstance(value, str):
        s = value.strip().lower()
        if s in SKIN_COLORS:
            return SKIN_COLORS[s]
        if s in EYE_COLORS:
            return EYE_COLORS[s]
        if s.startswith("#") and len(s) in (7, 9):
            try:
                r = int(s[1:3], 16) / 255.0
                g = int(s[3:5], 16) / 255.0
                b = int(s[5:7], 16) / 255.0
                return [r, g, b]
            except ValueError:
                return None
    return None


from .primitives import sphere as _sphere, ellipsoid as _ellipsoid
from .mesh_builder import head_radius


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
    face_dna: dict | None = None,
    features: dict | None = None,
    eye_glow: float = 0.6,
) -> list[dict[str, Any]]:
    if "Head" not in rest_skeleton or "Head" not in node_indices:
        return []

    face_dna = face_dna or {}
    # DNA may be nested (character_templates.DEFAULT_DNA puts nose/jaw under a
    # "face" sub-dict) or flat (viewer panel char_dna). Resolve either form
    # without losing the top-level skin/eye colors when nested.
    top_dna = face_dna
    if isinstance(face_dna.get("face"), dict):
        face_dna = face_dna["face"]
    skin = _parse_color(top_dna.get("skin_color")) or FACE_COLORS["nose"]
    eye_color = _parse_color(top_dna.get("eye_color")) or EYE_COLORS["brown"]
    eye_glow = float(top_dna.get("eye_glow", eye_glow))
    nose_scale = float(face_dna.get("nose_size", 1.0))
    jaw_scale = float(face_dna.get("jaw_size", 1.0))
    eye_spacing = float(face_dna.get("eye_spacing", 1.0))
    features = features or {}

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
    r = head_radius(bone_len)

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
        material: str | None = None,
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
            "material": material,
        })

    eye_r = r * 0.22
    # Features sit ON the skull surface (slightly proud) so they never bury
    # inside the head sphere. rz is the front surface radius; place features at
    # ~0.97 of it so the eye/nose/mouth centers just kiss the surface and their
    # own protrusion carries them outside.
    eye_z = rz * 0.97
    eye_y = ry * 0.12
    eye_x = rx * 0.30 * eye_spacing

    # Big stylized eyes: white sclera (slightly flattened sphere) + colored
    # iris disc + dark pupil + a small specular highlight. The sclera carries
    # an emissive material hint so the viewer/GLB make eyes glow.
    def _eye_layers(side: float) -> None:
        cx = head_pos[0] + side * eye_x
        cy = head_pos[1] + eye_y
        cz = head_pos[2] + eye_z
        # Sclera — flattened sphere, emissive so it reads as a glowing eye.
        p, n, idx, j, w = _ellipsoid((cx, cy, cz), eye_r, eye_r * 0.9, eye_r * 0.55,
                                     joint_idx, 10, 6)
        _make_mesh("EyeSclera", p, n, idx, j, w, FACE_COLORS["eye_white"], "eye")
        # Iris — colored sphere cap filling most of the sclera front.
        iris_r = eye_r * 0.85
        p, n, idx, j, w = _sphere((cx, cy, cz + eye_r * 0.35), iris_r, joint_idx, 10, 4)
        _make_mesh("Iris", p, n, idx, j, w, eye_color, "eye")
        # Pupil — dark, smaller, sitting just in front of the iris.
        pupil_r = iris_r * 0.45
        p, n, idx, j, w = _sphere((cx, cy, cz + eye_r * 0.6), pupil_r, joint_idx, 8, 3)
        _make_mesh("Pupil", p, n, idx, j, w, FACE_COLORS["eye_pupil"], "eye")
        # Specular highlight — tiny white sphere, upper-left of the pupil.
        hl_r = pupil_r * 0.35
        p, n, idx, j, w = _sphere(
            (cx - iris_r * 0.3, cy + iris_r * 0.3, cz + eye_r * 0.75),
            hl_r, joint_idx, 6, 2,
        )
        _make_mesh("EyeHighlight", p, n, idx, j, w, [1.0, 1.0, 1.0], "eye")

    _eye_layers(-1.0)
    _eye_layers(1.0)

    # Store the eye glow so downstream exporters can set emissiveFactor.
    for m in meshes:
        if m.get("material") == "eye":
            m["emissive"] = eye_glow
        if m.get("material") == "skin":
            m["is_skin"] = True

    # Nose (small cone made of quads)
    nose_z = rz * 0.98
    nose_y = ry * -0.05
    nose_r = r * 0.06 * nose_scale
    nose_h = r * 0.12 * nose_scale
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
    _make_mesh("Nose", np_pos, np_nrm, np_idx, np_jnt, np_wgt, skin, "skin")

    # Mouth (thin curved box)
    mouth_z = rz * 0.96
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
    _make_mesh("Mouth", mp_pos, mp_nrm, mp_idx, mp_jnt, mp_wgt, FACE_COLORS["mouth"], "skin")

    # Ears
    ear_z = rz * 0.3
    ear_rx = r * 0.15
    ear_ry = r * 0.22
    ear_rz = r * 0.06
    p, n, idx, j, w = _ellipsoid(
        (head_pos[0] - rx * 0.95, head_pos[1], head_pos[2] + ear_z),
        ear_rx, ear_ry, ear_rz, joint_idx, 6, 3,
    )
    _make_mesh("LeftEar", p, n, idx, j, w, skin, "skin")

    p, n, idx, j, w = _ellipsoid(
        (head_pos[0] + rx * 0.95, head_pos[1], head_pos[2] + ear_z),
        ear_rx, ear_ry, ear_rz, joint_idx, 6, 3,
    )
    _make_mesh("RightEar", p, n, idx, j, w, skin, "skin")

    # Jaw (chin extension)
    jaw_z = rz * 0.65
    jaw_y = ry * -0.35
    jaw_rx = r * 0.2 * jaw_scale
    jaw_ry = r * 0.12 * jaw_scale
    jaw_rz = r * 0.18 * jaw_scale
    p, n, idx, j, w = _ellipsoid(
        (head_pos[0], head_pos[1] + jaw_y, head_pos[2] + jaw_z),
        jaw_rx, jaw_ry, jaw_rz, joint_idx, 6, 3,
    )
    _make_mesh("Jaw", p, n, idx, j, w, skin, "skin")

    # --- Species anatomy (driven by `features`) ----------------------------- #
    if features.get("snout"):
        snout_len = r * 0.5
        snout_z = rz * 0.7
        snout_y = ry * -0.1
        snout_r = r * 0.28
        sp, sn, sidx, sj, sw = _ellipsoid(
            (head_pos[0], head_pos[1] + snout_y, head_pos[2] + snout_z + snout_len * 0.5),
            snout_r, snout_r * 0.8, snout_len, joint_idx, 8, 4,
        )
        _make_mesh("Muzzle", sp, sn, sidx, sj, sw, skin, "skin")
        # Nostrils
        for sx in (-1, 1):
            nz_x = head_pos[0] + sx * snout_r * 0.4
            nz_y = head_pos[1] + snout_y - snout_r * 0.2
            nz_z = head_pos[2] + snout_z + snout_len
            p, n, idx, j, w = _sphere((nz_x, nz_y, nz_z), r * 0.05, joint_idx, 5, 2)
            _make_mesh("Nostril", p, n, idx, j, w, FACE_COLORS["mouth"], "skin")

    if features.get("brow"):
        brow_y = ry * 0.32
        brow_r = r * 0.22 * jaw_scale
        for sx in (-1, 1):
            p, n, idx, j, w = _ellipsoid(
                (head_pos[0] + sx * rx * 0.4, head_pos[1] + brow_y, head_pos[2] + rz * 0.8),
                brow_r, brow_r * 0.45, r * 0.1, joint_idx, 6, 3,
            )
            _make_mesh("Brow", p, n, idx, j, w, skin, "skin")

    if features.get("extra_eyes"):
        # Central third eye for fantasy species (e.g. ogre/cyclops variants).
        cx = head_pos[0]
        cy = head_pos[1] + ry * 0.4
        cz = head_pos[2] + rz * 0.85
        p, n, idx, j, w = _ellipsoid((cx, cy, cz), eye_r, eye_r * 0.9, eye_r * 0.55,
                                     joint_idx, 10, 6)
        _make_mesh("ThirdEye", p, n, idx, j, w, FACE_COLORS["eye_white"], "eye")
        p, n, idx, j, w = _sphere((cx, cy, cz + eye_r * 0.6), eye_r * 0.85 * 0.45,
                                  joint_idx, 8, 3)
        _make_mesh("ThirdPupil", p, n, idx, j, w, FACE_COLORS["eye_pupil"], "eye")

    return meshes
