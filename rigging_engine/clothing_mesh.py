from __future__ import annotations
import math
from typing import Any


CLOTHING_COLORS: dict[str, list[float]] = {
    "shirt": [0.2, 0.4, 0.8],
    "shirtsleeve": [0.2, 0.4, 0.8],
    "pants": [0.3, 0.3, 0.6],
    "shoe": [0.4, 0.2, 0.1],
    "hat": [0.8, 0.2, 0.2],
    "hatbrim": [0.7, 0.2, 0.2],
}


def _make_cylinder(
    p: tuple[float, float, float],
    c: tuple[float, float, float],
    radius: float,
    segments: int = 8,
) -> tuple[list[float], list[float], list[float]]:
    dx = c[0] - p[0]; dy = c[1] - p[1]; dz = c[2] - p[2]
    length = math.sqrt(dx * dx + dy * dy + dz * dz)
    if length < 1e-8:
        return [p[0]], [p[1]], [p[2]]

    yx = dx / length; yy = dy / length; yz = dz / length

    if abs(yx) < 0.9:
        ux, uy, uz = 1.0, 0.0, 0.0
    else:
        ux, uy, uz = 0.0, 1.0, 0.0
    xx = uy * yz - uz * yy
    xy = uz * yx - ux * yz
    xz = ux * yy - uy * yx
    xm = math.sqrt(xx * xx + xy * xy + xz * xz)
    if xm > 1e-10:
        xx /= xm; xy /= xm; xz /= xm
    else:
        xx, xy, xz = 1.0, 0.0, 0.0
    zx = yy * xz - yz * xy
    zy = yz * xx - yx * xz
    zz = yx * xy - yy * xx

    pos_out: list[float] = []
    nrm_out: list[float] = []
    idx_out: list[float] = []
    base = 0
    for i in range(segments):
        a1 = 2 * math.pi * i / segments
        a2 = 2 * math.pi * (i + 1) / segments
        c1, s1 = math.cos(a1), math.sin(a1)
        c2, s2 = math.cos(a2), math.sin(a2)
        r1x = c1 * xx + s1 * zx; r1y = c1 * xy + s1 * zy; r1z = c1 * xz + s1 * zz
        r2x = c2 * xx + s2 * zx; r2y = c2 * xy + s2 * zy; r2z = c2 * xz + s2 * zz
        fnx = r1x + r2x; fny = r1y + r2y; fnz = r1z + r2z
        fm = math.sqrt(fnx*fnx + fny*fny + fnz*fnz)
        if fm > 1e-10:
            fnx /= fm; fny /= fm; fnz /= fm
        else:
            fnx, fny, fnz = r1x, r1y, r1z
        p1r1 = (p[0] + radius * r1x, p[1] + radius * r1y, p[2] + radius * r1z)
        p1r2 = (p[0] + radius * r2x, p[1] + radius * r2y, p[2] + radius * r2z)
        p2r1 = (c[0] + radius * r1x, c[1] + radius * r1y, c[2] + radius * r1z)
        p2r2 = (c[0] + radius * r2x, c[1] + radius * r2y, c[2] + radius * r2z)
        for (vx, vy, vz) in (p1r1, p2r1, p2r2, p1r2):
            pos_out.extend([vx, vy, vz])
            nrm_out.extend([fnx, fny, fnz])
        idx_out.extend([base, base + 1, base + 2, base, base + 2, base + 3])
        base += 4
    return pos_out, nrm_out, idx_out


def _make_sphere(
    center: tuple[float, float, float],
    radius: float,
    segments: int = 8,
    rings: int = 3,
) -> tuple[list[float], list[float], list[float]]:
    pos_out: list[float] = []
    nrm_out: list[float] = []
    idx_out: list[float] = []
    base = 0
    for ring in range(rings):
        t1 = math.pi * ring / rings
        t2 = math.pi * (ring + 1) / rings
        for seg in range(segments):
            p1 = 2 * math.pi * seg / segments
            p2 = 2 * math.pi * (seg + 1) / segments
            for theta, phi in [(t1, p1), (t2, p1), (t2, p2), (t1, p2)]:
                nx = math.sin(theta) * math.cos(phi)
                ny = math.cos(theta)
                nz = math.sin(theta) * math.sin(phi)
                pos_out.extend([
                    center[0] + radius * nx,
                    center[1] + radius * ny,
                    center[2] + radius * nz,
                ])
                nrm_out.extend([nx, ny, nz])
            idx_out.extend([base, base + 1, base + 2, base, base + 2, base + 3])
            base += 4
    return pos_out, nrm_out, idx_out


def build_clothing_meshes(
    rest_skeleton: dict[str, tuple[float, float, float]],
    bone_hierarchy: list[tuple[str, str | None]],
    node_indices: dict[str, int],
    character_dna: dict[str, Any] | None = None,
    thickness_ratio: float = 0.08,
) -> list[dict[str, Any]]:
    clothing_list: list[dict[str, Any]] = []

    shirt_dna = (character_dna or {}).get("clothing", {}).get("shirt")
    pants_dna = (character_dna or {}).get("clothing", {}).get("pants")
    shoes_dna = (character_dna or {}).get("clothing", {}).get("shoes")
    hat_dna = (character_dna or {}).get("clothing", {}).get("hat")

    skel = rest_skeleton

    def _joint_for(bone: str) -> int:
        return node_indices.get(bone, 0)

    def _clothing_color(name: str) -> list[float]:
        low = name.lower()
        for key, color in CLOTHING_COLORS.items():
            if key in low:
                return color
        return [0.5, 0.5, 0.5]

    def _pack_clothing(
        name: str,
        positions: list[float],
        normals: list[float],
        indices: list[float],
        joint_bone: str,
    ) -> dict[str, Any]:
        nv = len(positions) // 3
        joints: list[int] = []
        weights: list[float] = []
        ji = _joint_for(joint_bone)
        for _ in range(nv):
            joints.extend([ji, 0, 0, 0])
            weights.extend([1.0, 0.0, 0.0, 0.0])
        return {
            "name": name,
            "color": _clothing_color(name),
            "positions": positions,
            "normals": normals,
            "indices": indices,
            "joints": joints,
            "weights": weights,
        }

    def _cylinder_between(parent: str, child: str, radius: float, segs: int = 8):
        if parent not in skel or child not in skel:
            return None
        p = skel[parent]
        c = skel[child]
        dx = c[0] - p[0]; dy = c[1] - p[1]; dz = c[2] - p[2]
        bl = math.sqrt(dx*dx + dy*dy + dz*dz)
        if bl < 1e-8:
            return None
        pos, nrm, idx = _make_cylinder(p, c, radius, segs)
        return pos, nrm, idx

    if shirt_dna:
        shirt_segs = 10
        chest = skel.get("Chest")
        hips = skel.get("Hips")
        if chest and hips:
            dx = chest[0] - hips[0]; dy = chest[1] - hips[1]; dz = chest[2] - hips[2]
            torso_len = math.sqrt(dx*dx + dy*dy + dz*dz)
            shirt_rad = torso_len * thickness_ratio * 0.5 * 3.5
            c = _cylinder_between("Hips", "Chest", shirt_rad, shirt_segs)
            if c:
                pos, nrm, idx = c
                clothing_list.append(_pack_clothing("Shirt", pos, nrm, idx, "Spine"))

        left_shoulder = skel.get("LeftShoulder")
        left_upper = skel.get("LeftUpperArm")
        if left_shoulder and left_upper:
            dx = left_upper[0] - left_shoulder[0]
            dy = left_upper[1] - left_shoulder[1]
            dz = left_upper[2] - left_shoulder[2]
            arm_len = math.sqrt(dx*dx + dy*dy + dz*dz)
            sleeve_rad = arm_len * thickness_ratio * 0.5 * 1.5
            c = _cylinder_between("LeftShoulder", "LeftUpperArm", sleeve_rad, 6)
            if c:
                pos, nrm, idx = c
                clothing_list.append(_pack_clothing("ShirtSleeveL", pos, nrm, idx, "LeftShoulder"))
            c = _cylinder_between("RightShoulder", "RightUpperArm", sleeve_rad, 6)
            if c:
                pos, nrm, idx = c
                clothing_list.append(_pack_clothing("ShirtSleeveR", pos, nrm, idx, "RightShoulder"))

    if pants_dna:
        pants_segs = 8
        for side, bone in [("L", "LeftUpperLeg"), ("R", "RightUpperLeg")]:
            parent = "Hips"
            if parent in skel and bone in skel:
                p = skel[parent]
                c = skel[bone]
                dx = c[0] - p[0]; dy = c[1] - p[1]; dz = c[2] - p[2]
                leg_len = math.sqrt(dx*dx + dy*dy + dz*dz)
                pants_rad = leg_len * thickness_ratio * 0.5 * 2.5
                pos, nrm, idx = _make_cylinder(p, c, pants_rad, pants_segs)
                clothing_list.append(_pack_clothing(f"Pants{side}", pos, nrm, idx, bone))

    if shoes_dna:
        for side, bone in [("L", "LeftFoot"), ("R", "RightFoot")]:
            if bone in skel:
                pos = skel[bone]
                d = _terminal_dir(bone, skel)
                up = (0.0, 1.0, 0.0) if abs(d[1]) < 0.9 else (1.0, 0.0, 0.0)
                right = (
                    d[1] * up[2] - d[2] * up[1],
                    d[2] * up[0] - d[0] * up[2],
                    d[0] * up[1] - d[1] * up[0],
                )
                rm = math.sqrt(right[0]*right[0] + right[1]*right[1] + right[2]*right[2])
                if rm > 1e-10:
                    right = (right[0]/rm, right[1]/rm, right[2]/rm)
                else:
                    right = (1.0, 0.0, 0.0)
                px, py, pz = pos
                flen = 0.04; fwid = 0.03; fht = 0.02
                pos_out: list[float] = []; nrm_out: list[float] = []; idx_out: list[float] = []
                base = 0
                for i in range(6):
                    a1 = 2 * math.pi * i / 6
                    a2 = 2 * math.pi * (i + 1) / 6
                    c1, s1 = math.cos(a1), math.sin(a1)
                    c2, s2 = math.cos(a2), math.sin(a2)
                    r1x = c1 * right[0] + s1 * up[0]
                    r1y = c1 * right[1] + s1 * up[1]
                    r1z = c1 * right[2] + s1 * up[2]
                    r2x = c2 * right[0] + s2 * up[0]
                    r2y = c2 * right[1] + s2 * up[1]
                    r2z = c2 * right[2] + s2 * up[2]
                    fnx = r1x + r2x; fny = r1y + r2y; fnz = r1z + r2z
                    fm = math.sqrt(fnx*fnx + fny*fny + fnz*fnz)
                    if fm > 1e-10:
                        fnx /= fm; fny /= fm; fnz /= fm
                    else:
                        fnx, fny, fnz = r1x, r1y, r1z
                    for r in ((c1, s1), (c2, s2)):
                        cr, sr = r
                        rw = fwid * 0.5
                        for t, rw2 in ((-flen, rw), (flen * 0.4, rw * 0.8)):
                            vx = px + t * d[0] + cr * rw2 * right[0] + sr * fht * up[0]
                            vy = py + t * d[1] + cr * rw2 * right[1] + sr * fht * up[1]
                            vz = pz + t * d[2] + cr * rw2 * right[2] + sr * fht * up[2]
                            pos_out.extend([vx, vy, vz])
                            nrm_out.extend([fnx, fny, fnz])
                    idx_out.extend([base, base+1, base+2, base, base+2, base+3])
                    base += 4
                clothing_list.append(_pack_clothing(f"Shoe{side}", pos_out, nrm_out, idx_out, bone))

    if hat_dna and "Head" in skel and "Neck" in skel:
        head = skel["Head"]
        neck = skel["Neck"]
        dx = head[0] - neck[0]; dy = head[1] - neck[1]; dz = head[2] - neck[2]
        head_r = max(math.sqrt(dx*dx + dy*dy + dz*dz) * 0.32, 0.04)
        top = (head[0], head[1] + head_r * 0.6, head[2])
        pos, nrm, idx = _make_cylinder(head, top, head_r * 0.9, 8)
        clothing_list.append(_pack_clothing("Hat", pos, nrm, idx, "Head"))
        brim_pos, brim_nrm, brim_idx = _make_cylinder(
            (head[0], head[1] - head_r * 0.1, head[2]),
            head,
            head_r * 1.3,
            8,
        )
        clothing_list.append(_pack_clothing("HatBrim", brim_pos, brim_nrm, brim_idx, "Head"))

    return clothing_list


def _terminal_dir(bone_name: str, skel: dict) -> tuple[float, float, float]:
    if bone_name in skel:
        return (0.0, -1.0, 0.0)
    return (0.0, -1.0, 0.0)
