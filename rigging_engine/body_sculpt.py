from __future__ import annotations
import math
from typing import Any

import numpy as np

from .gltf_exporter import BONE_HIERARCHY
from .mesh_builder import head_radius, compute_smooth_normals, _build_bone_boxes  # type: ignore
from .implicit_mesh import _auto_skin_simple  # type: ignore
from .uv_unwrapper import unwrap_mesh  # type: ignore


def _weld(positions: list[float], indices: list[int],
          joints: list[int] | None = None, weights: list[float] | None = None):
    """Merge coincident vertices (same rounded coord) into one vertex and remap
    indices. Coincident verts share a position, so their skinning is identical —
    we keep the FIRST occurrence's full 4 joints + 4 weights unchanged (no
    averaging of bone indices, which are IDs and must not be summed). This is
    what lets the welded mesh shade and deform seamlessly across the previously
    disjoint pieces (torso rings, joint spheres, limb caps, hands/feet)."""
    nv = len(positions) // 3
    pos = np.array(positions, dtype=float).reshape(-1, 3)
    key_to_new: dict[tuple, int] = {}
    new_pos: list[list[float]] = []
    remap = np.empty(nv, dtype=int)
    rep_raw: list[int] = []  # first raw vertex of each merged group
    for i in range(nv):
        key = (round(float(pos[i, 0]), 4), round(float(pos[i, 1]), 4), round(float(pos[i, 2]), 4))
        if key in key_to_new:
            remap[i] = key_to_new[key]
        else:
            tgt = len(new_pos)
            key_to_new[key] = tgt
            remap[i] = tgt
            new_pos.append([float(pos[i, 0]), float(pos[i, 1]), float(pos[i, 2])])
            rep_raw.append(i)
    out_idx = [remap[k] for k in indices]
    out_pos = [c for v in new_pos for c in v]
    out_joints: list[int] | None = None
    out_weights: list[float] | None = None
    if joints is not None and weights is not None:
        out_joints = []
        out_weights = []
        for r in rep_raw:
            out_joints.extend([joints[r * 4], joints[r * 4 + 1],
                               joints[r * 4 + 2], joints[r * 4 + 3]])
            out_weights.extend([weights[r * 4], weights[r * 4 + 1],
                                weights[r * 4 + 2], weights[r * 4 + 3]])
    return out_pos, out_idx, out_joints, out_weights


def _torso_profile(base: float, body_shape: str, belly: float, girth: float):
    """Torso control points (t, half_x, half_z) for the vertical loft.

    Feminine: narrow shoulders, wide hips, pinched waist, full bust/glutes.
    Masculine: V-taper (broad shoulders, narrow hips).
    Androgynous: in between.
    """
    g = max(0.5, girth)
    bs = body_shape or "androgynous"

    if bs == "feminine":
        hips_x = base * 2.4 * belly * g * 1.25
        hips_z = base * 1.7 * belly * g * 1.15
        waist_x = base * 1.35 * g
        waist_z = base * 1.15 * g
        chest_x = base * 2.1 * g
        chest_z = base * 1.45 * g
        neck_x = base * 0.85 * g
        neck_z = base * 0.7 * g
        shoulder_x = base * 2.35 * g
        bust_z = base * 0.45 * g
        glute_z = base * 0.4 * g
    elif bs == "masculine":
        hips_x = base * 2.0 * belly * g * 0.9
        hips_z = base * 1.5 * belly * g * 0.9
        waist_x = base * 1.7 * g
        waist_z = base * 1.25 * g
        chest_x = base * 2.5 * g
        chest_z = base * 1.6 * g
        neck_x = base * 0.95 * g
        neck_z = base * 0.75 * g
        shoulder_x = base * 2.9 * g
        bust_z = base * 0.18 * g
        glute_z = base * 0.18 * g
    else:  # androgynous
        hips_x = base * 2.2 * belly * g * 1.05
        hips_z = base * 1.6 * belly * g * 1.05
        waist_x = base * 1.5 * g
        waist_z = base * 1.2 * g
        chest_x = base * 2.3 * g
        chest_z = base * 1.5 * g
        neck_x = base * 0.9 * g
        neck_z = base * 0.72 * g
        shoulder_x = base * 2.6 * g
        bust_z = base * 0.30 * g
        glute_z = base * 0.28 * g

    return [
        (0.00, hips_x, hips_z, -glute_z * 0.5),
        (0.30, hips_x * 0.95, hips_z * 0.95, -glute_z),
        (0.45, waist_x, waist_z, 0.0),
        (0.62, chest_x * 0.92, chest_z * 0.9, bust_z * 0.6),
        (0.78, chest_x, chest_z, bust_z),
        (0.90, chest_x * 0.8, chest_z * 0.8, bust_z * 0.5),
        (1.00, neck_x, neck_z, 0.0),
    ]


def _limb_profile(base: float, seg: str, body_shape: str, girth: float):
    g = max(0.5, girth)
    bs = body_shape or "androgynous"
    mul = 1.12 if bs == "masculine" else (0.9 if bs == "feminine" else 1.0)
    base *= mul * g
    if seg in ("LeftUpperArm", "RightUpperArm"):
        return base * 0.55, base * 0.45, base * 0.42, base * 0.36, 1.15
    if seg in ("LeftLowerArm", "RightLowerArm"):
        return base * 0.42, base * 0.36, base * 0.30, base * 0.26, 1.2
    if seg in ("LeftUpperLeg", "RightUpperLeg"):
        return base * 0.78, base * 0.62, base * 0.55, base * 0.46, 1.18
    if seg in ("LeftLowerLeg", "RightLowerLeg"):
        return base * 0.55, base * 0.46, base * 0.34, base * 0.30, 1.25
    return base * 0.4, base * 0.4, base * 0.4, base * 0.4, 1.0


def _ring(cx, cy, cz, nx, ny, nz, half_x, half_z, z_off, segments):
    """A ring of vertices on an ellipse in the plane perpendicular to (nx,ny,nz)."""
    if abs(nx) < 0.9:
        ux, uy, uz = 1.0, 0.0, 0.0
    else:
        ux, uy, uz = 0.0, 1.0, 0.0
    xx = uy * nz - uz * ny
    xy = uz * nx - ux * nz
    xz = ux * ny - uy * nx
    xm = math.sqrt(xx * xx + xy * xy + xz * xz) or 1.0
    xx, xy, xz = xx / xm, xy / xm, xz / xm
    zx = ny * xz - nz * xy
    zy = nz * xx - nx * xz
    zz = nx * xy - ny * xx
    verts = []
    for i in range(segments):
        a = 2 * math.pi * i / segments
        ca, sa = math.cos(a), math.sin(a)
        px = cx + xx * half_x * ca + zx * half_z * sa
        py = cy + xy * half_x * ca + zy * half_z * sa
        pz = cz + xz * half_x * ca + zz * half_z * sa + z_off
        verts.append((px, py, pz))
    return verts


def _joint_sphere(all_pos, all_idx, pos, radius, segs=10):
    rings = 8
    base_v = len(all_pos) // 3
    for r in range(rings + 1):
        theta = math.pi * r / rings
        for s in range(segs):
            phi = 2 * math.pi * s / segs
            x = pos[0] + radius * math.sin(theta) * math.cos(phi)
            y = pos[1] + radius * math.cos(theta)
            z = pos[2] + radius * math.sin(theta) * math.sin(phi)
            all_pos.extend([x, y, z])
    for r in range(rings):
        for s in range(segs):
            s2 = (s + 1) % segs
            a0 = base_v + r * segs + s
            a1 = base_v + (r + 1) * segs + s
            a2 = base_v + (r + 1) * segs + s2
            a3 = base_v + r * segs + s2
            all_idx.extend([a0, a1, a2, a0, a2, a3])


def _head_shape(all_pos, all_idx, center, neck, radius, segs=18, rings=14):
    """A stylized (PS3/PS4) head: ellipsoid base, but with a *flatter face plane*
    at the front, a *defined jaw/chin* (lower-front narrows and drops), a slight
    *brow/forehead bulge*, and a *rounder back skull*. Not a plain egg."""
    # Head local frame: up = +Y, forward (face) = +Z (skeleton head is above/forward
    # of neck along +Z and +Y). Build an orthonormal basis.
    up = np.array([0.0, 1.0, 0.0])
    fwd = np.array([center[0] - neck[0], 0.0, center[2] - neck[2]], dtype=float)
    fl = math.sqrt(fwd[0] * fwd[0] + fwd[2] * fwd[2])
    if fl < 1e-6:
        fwd = np.array([0.0, 0.0, 1.0])
    else:
        fwd = fwd / fl
    right = np.cross(up, fwd)
    rl = math.sqrt(right[0] ** 2 + right[1] ** 2 + right[2] ** 2) or 1.0
    right = right / rl
    back = -fwd

    base_v = len(all_pos) // 3
    # rx: side (x) half-width, ry: vertical. Front and back differ: a rounder,
    # deeper back skull and a flatter, shorter face plane (not a symmetric egg).
    rx = radius * 1.00
    ry = radius * 1.05
    rz_back = radius * 1.10   # back of skull bulges out
    rz_front = radius * 0.90  # face is flatter / set back
    for r in range(rings + 1):
        v = r / rings  # 0 (top) .. 1 (bottom/chin)
        # Vertical position: top is +ry, chin is -ry*1.05 (jaw drops slightly).
        py = center[1] + ry * math.cos(math.pi * (1.0 - v)) - (v > 0.78) * radius * 0.06 * ((v - 0.78) / 0.22)
        # Cross-section radii per ring.
        # Brow/forehead bulge near v~0.26 (upper front); cheeks sit back; jaw
        # narrows toward the chin.
        jaw = 1.0 - 0.42 * max(0.0, (v - 0.55) / 0.45) ** 1.3  # narrow lower face
        brow = 1.0 + 0.12 * math.exp(-((v - 0.26) ** 2) / 0.02)  # forehead/brow forward
        cx = rx * jaw
        front_r = rz_front * (brow if v < 0.5 else 1.0)
        back_r = rz_back
        for s in range(segs):
            a = 2 * math.pi * s / segs
            ca, sa = math.cos(a), math.sin(a)
            # sa>0 → front (flatter), sa<0 → back (rounder/deeper).
            radial = front_r if sa >= 0 else back_r
            dir_x = right * (cx * ca)
            dir_z = (fwd if sa >= 0 else back) * (radial * abs(sa))
            px = center[0] + dir_x[0] + dir_z[0]
            pz = center[2] + dir_x[2] + dir_z[2]
            # Flatten the front face plane further: push mid-face front verts
            # slightly back so the face reads as a plane, not a wrapped ball.
            face_flat = max(0.0, sa) * (1.0 - abs(v - 0.5) * 2.0) * 0.10 * radius
            pz = pz - face_flat
            all_pos.extend([px, py, pz])
    for r in range(rings):
        for s in range(segs):
            s2 = (s + 1) % segs
            a0 = base_v + r * segs + s
            a1 = base_v + (r + 1) * segs + s
            a2 = base_v + (r + 1) * segs + s2
            a3 = base_v + r * segs + s2
            all_idx.extend([a0, a1, a2, a0, a2, a3])


def _deltoid_shape(all_pos, all_idx, shoulder, chest, arm, radius, body_shape, segs=12):
    """A deltoid: an ellipsoid oriented from the chest toward the arm, fatter on
    the chest side and tapering toward the arm — reads as a rounded shoulder,
    not a sphere."""
    g = max(0.5, 1.0)
    bs = body_shape or "androgynous"
    mul = 1.3 if bs == "masculine" else (0.95 if bs == "feminine" else 1.1)
    dir_arm = np.array([arm[0] - shoulder[0], arm[1] - shoulder[1], arm[2] - shoulder[2]], float)
    la = math.sqrt(dir_arm @ dir_arm) or 1.0
    dir_arm = dir_arm / la
    dir_chest = np.array([chest[0] - shoulder[0], chest[1] - shoulder[1], chest[2] - shoulder[2]], float)
    lc = math.sqrt(dir_chest @ dir_chest) or 1.0
    dir_chest = dir_chest / lc
    # Basis: long axis = blend of chest→arm (the deltoid spans shoulder to upper arm)
    axis = (dir_chest + dir_arm)
    la2 = math.sqrt(axis @ axis) or 1.0
    axis = axis / la2
    # perpendicular basis
    tmp = np.array([0.0, 1.0, 0.0]) if abs(axis[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    perp1 = np.cross(axis, tmp); perp1 /= (math.sqrt(perp1 @ perp1) or 1.0)
    perp2 = np.cross(axis, perp1); perp2 /= (math.sqrt(perp2 @ perp2) or 1.0)
    rings = 10
    base_v = len(all_pos) // 3
    # Long radius along axis (chest→arm), shorter across.
    r_long = radius * 1.05 * mul
    r_short = radius * 0.78 * mul
    for r in range(rings + 1):
        v = r / rings
        # Taper toward the arm end (v large) so it necks into the upper arm.
        taper = 1.0 - 0.35 * v
        for s in range(segs):
            a = 2 * math.pi * s / segs
            ca, sa = math.cos(a), math.sin(a)
            off = shoulder + axis * (r_long * (v - 0.5) * 2.0) \
                  + perp1 * (r_short * taper * ca) + perp2 * (r_short * taper * sa)
            all_pos.extend([float(off[0]), float(off[1]), float(off[2])])
    for r in range(rings):
        for s in range(segs):
            s2 = (s + 1) % segs
            a0 = base_v + r * segs + s
            a1 = base_v + (r + 1) * segs + s
            a2 = base_v + (r + 1) * segs + s2
            a3 = base_v + r * segs + s2
            all_idx.extend([a0, a1, a2, a0, a2, a3])


def _cyl_loft(all_pos, all_idx, p, c, seg_name, base, body_shape, girth):
    dx = c[0] - p[0]; dy = c[1] - p[1]; dz = c[2] - p[2]
    length = math.sqrt(dx * dx + dy * dy + dz * dz)
    if length < 1e-8:
        return
    nx, ny, nz = dx / length, dy / length, dz / length
    hx0, hz0, hx1, hz1, bulge = _limb_profile(base, seg_name, body_shape, girth)
    rings_n = 14
    segs = 12
    base_v = len(all_pos) // 3
    # Muscle profile along the segment (t: 0=root, 1=tip):
    #  - gentle bulge peaking ~40% along (thigh/calf/upper-arm mass),
    #  - a pinch near the joint end (~0.85) so the elbow/knee reads as a joint
    #    rather than a uniform pipe,
    #  - cross-section is slightly wider front-to-back than side-to-side for
    #    thighs/calves (anatomical), and rounder for arms.
    is_leg = seg_name in ("LeftUpperLeg", "RightUpperLeg", "LeftLowerLeg", "RightLowerLeg")
    z_bias = 1.12 if is_leg else 1.0
    for ri in range(rings_n):
        t = ri / (rings_n - 1)
        mass = 1.0 + (bulge - 1.0) * math.sin(min(1.0, t * 1.2) * math.pi * 0.5)
        # mid-bulge (calf/thigh/forearm muscle)
        mid = 1.0 + 0.10 * math.exp(-((t - 0.42) ** 2) / 0.05)
        # joint pinch near the far end
        pinch = 1.0 - 0.18 * math.exp(-((t - 0.86) ** 2) / 0.02)
        scale = mass * mid * pinch
        hx = (hx0 * (1 - t) + hx1 * t) * scale
        hz = (hz0 * (1 - t) + hz1 * t) * scale * z_bias
        cx = p[0] + dx * t; cy = p[1] + dy * t; cz = p[2] + dz * t
        for (x, y, z) in _ring(cx, cy, cz, nx, ny, nz, hx, hz, 0.0, segs):
            all_pos.extend([x, y, z])
    for ri in range(rings_n - 1):
        a0 = base_v + ri * segs
        a1 = base_v + (ri + 1) * segs
        for i in range(segs):
            i2 = (i + 1) % segs
            all_idx.extend([a0 + i, a0 + i2, a1 + i2,
                            a0 + i, a1 + i2, a1 + i])


def build_sculpted_body(
    rest_skeleton: dict[str, tuple[float, float, float]],
    node_indices: dict[str, int],
    thickness_ratio: float = 0.08,
    belly: float = 1.0,
    girth: float = 1.0,
    body_shape: str = "androgynous",
) -> tuple[Any, Any, Any, Any, list[int]]:
    """Sculpted, lofted humanoid body. Returns (positions, normals, joints,
    weights, indices) — same shape consumers expect from the old capsule
    builder, but with an art-directed silhouette (waist pinch, bust/hip mass,
    tapered limbs)."""
    all_pos: list[float] = []
    all_idx: list[int] = []

    hips = rest_skeleton["Hips"]
    spine = rest_skeleton["Spine"]
    chest = rest_skeleton["Chest"]
    neck = rest_skeleton["Neck"]
    head = rest_skeleton["Head"]

    spine_curve = [hips, spine, chest, neck]
    ctrl_ts = [0.0, 0.45, 0.78, 1.0]
    base = 0.12
    profile = _torso_profile(base, body_shape, belly, girth)

    def _profile_at(t):
        for i in range(len(profile) - 1):
            t0, x0, z0, o0 = profile[i]
            t1, x1, z1, o1 = profile[i + 1]
            if t0 <= t <= t1:
                f = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
                return x0 + (x1 - x0) * f, z0 + (z1 - z0) * f, o0 + (o1 - o0) * f
        return profile[-1][1], profile[-1][2], profile[-1][3]

    N = 26
    segs = 16
    rings = []
    for ri in range(N):
        t = ri / (N - 1)
        seg = min(2, int(t * 3))
        local = t * 3 - seg
        a = spine_curve[seg]
        b = spine_curve[seg + 1]
        cx = a[0] + (b[0] - a[0]) * local
        cy = a[1] + (b[1] - a[1]) * local
        cz = a[2] + (b[2] - a[2]) * local
        hx, hz, zo = _profile_at(t)
        rings.append((cx, cy, cz, hx, hz, zo))
    base_v = len(all_pos) // 3
    for (cx, cy, cz, hx, hz, zo) in rings:
        for i in range(segs):
            a = 2 * math.pi * i / segs
            c, s = math.cos(a), math.sin(a)
            x = cx + hx * c
            y = cy + hz * 0.35 * s
            z = cz + hz * s + zo
            all_pos.extend([x, y, z])
    for ri in range(N - 1):
        a0 = base_v + ri * segs
        a1 = base_v + (ri + 1) * segs
        for i in range(segs):
            i2 = (i + 1) % segs
            all_idx.extend([a0 + i, a0 + i2, a1 + i2,
                            a0 + i, a1 + i2, a1 + i])

    for sh in ("LeftShoulder", "RightShoulder"):
        if sh in rest_skeleton:
            partner_chest = "Chest"
            partner_arm = "LeftUpperArm" if sh == "LeftShoulder" else "RightUpperArm"
            if partner_arm in rest_skeleton:
                _deltoid_shape(all_pos, all_idx, rest_skeleton[sh],
                               rest_skeleton.get(partner_chest, rest_skeleton[sh]),
                               rest_skeleton[partner_arm],
                               base * 0.62 * max(0.6, girth), body_shape)

    head_base = (head[0], head[1] - head_radius(math.dist(head, neck), thickness_ratio) * 0.9, head[2])
    _cyl_loft(all_pos, all_idx, neck, head_base, "Neck", base * 0.9, body_shape, girth)

    hr = head_radius(math.dist(head, neck), thickness_ratio)
    _head_shape(all_pos, all_idx, head, neck, hr)

    limb_segs = [
        ("LeftUpperArm", "LeftLowerArm", "LeftShoulder", "LeftUpperArm"),
        ("RightUpperArm", "RightLowerArm", "RightShoulder", "RightUpperArm"),
        ("LeftUpperLeg", "LeftLowerLeg", "Hips", "LeftUpperLeg"),
        ("RightUpperLeg", "RightLowerLeg", "Hips", "RightUpperLeg"),
    ]
    for upper, lower, root, upper_seg in limb_segs:
        if upper in rest_skeleton and lower in rest_skeleton and root in rest_skeleton:
            # Loft the whole limb from the ROOT bone (shoulder/hip) down to the
            # lower segment, so the limb connects seamlessly to the torso and
            # there is no floating-thigh / disconnected-arm gap.
            _cyl_loft(all_pos, all_idx, rest_skeleton[root], rest_skeleton[lower], upper_seg, base, body_shape, girth)
            _joint_sphere(all_pos, all_idx, rest_skeleton[upper], base * 0.5, segs=9)
            _joint_sphere(all_pos, all_idx, rest_skeleton[lower], base * 0.42, segs=9)

    # Hands & feet: reuse the polished shapes from the capsule builder.
    extras = _build_bone_boxes(
        rest_skeleton, BONE_HIERARCHY, node_indices,
        thickness_ratio=thickness_ratio, belly=belly, girth=girth,
        body_shape=body_shape, parts={"hands", "feet"},
    )
    if extras and extras[0]:
        bv = len(all_pos) // 3
        all_pos.extend(extras[0])
        all_idx.extend(i + bv for i in extras[4])

    # Weld coincident vertices (torso rings / joint spheres / limb caps / hands
    # / feet are separate vertex sets sharing coords) so the smooth-normal
    # pass averages across piece boundaries → no faceted "low-poly Paint" seams.
    # Skin on the pre-weld (raw) geometry, then weld the skinning weights along
    # with the positions so the welded mesh keeps correct bone bindings.
    raw_pos = np.array(all_pos, dtype=float).reshape(-1, 3)
    raw_joints, raw_weights = _auto_skin_simple(raw_pos, rest_skeleton)
    wel_pos, wel_idx, wel_j, wel_w = _weld(all_pos, all_idx, raw_joints, raw_weights)

    pos_arr = np.array(wel_pos, dtype=float).reshape(-1, 3)
    # compute_smooth_normals returns (positions, normals); keep the flat normals.
    _, nrm_arr = compute_smooth_normals(wel_pos, wel_idx)
    # Per-bone cylindrical UV unwrap (proper, distortion-free) instead of the
    # single-sphere projection that stretched the body into a texture blob.
    uvs = unwrap_mesh(wel_pos, nrm_arr, wel_j, wel_w, wel_idx, resolution=1024)
    return (pos_arr.flatten().tolist(), nrm_arr, wel_j, wel_w, wel_idx, uvs)


build_sculpted_body_mesh = build_sculpted_body
