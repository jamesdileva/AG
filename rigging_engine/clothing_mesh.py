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
    "jacket": [0.3, 0.5, 0.2],
    "jacketsleeve": [0.35, 0.45, 0.25],
    "hoodie": [0.5, 0.5, 0.5],
    "hoodiesleeve": [0.5, 0.5, 0.5],
    "hood": [0.45, 0.45, 0.45],
}

# ---------------------------------------------------------------------------
# Data-driven garment registry.
#
# Adding a new garment is now a DATA entry, not a code change: pick a name, the
# DNA key that toggles it (`character_dna["clothing"][key]`), the set of body
# bones it wraps, the outward offset (`margin`, in world units), and a `kind`.
#   - "shell": exact-fit shell built from the body mesh (torso/limb garments).
#   - "shape": explicit primitive built by bespoke code (shoes/hat/collar/hood).
# `material` names the URP material slot (Phase 2/3); `uv_region` reserves an
# atlas tile so per-garment textures stay independent.
# ---------------------------------------------------------------------------
_TOP_BONES = {
    "Hips", "Spine", "Chest",
    "LeftShoulder", "RightShoulder",
    "LeftUpperArm", "RightUpperArm",
    "LeftLowerArm", "RightLowerArm",
}
_PANTS_BONES = {
    "Hips", "LeftUpperLeg", "RightUpperLeg",
    "LeftLowerLeg", "RightLowerLeg",
}

GARMENT_REGISTRY: dict[str, dict] = {
    "Shirt":  {"dna_key": "shirt",  "kind": "shell", "bones": _TOP_BONES,   "margin": 0.042, "material": "cloth",  "uv_region": (0.0, 0.0)},
    "Jacket": {"dna_key": "jacket", "kind": "shell", "bones": _TOP_BONES,   "margin": 0.05,  "material": "cloth",  "uv_region": (0.5, 0.0)},
    "Hoodie": {"dna_key": "hoodie", "kind": "shell", "bones": _TOP_BONES,   "margin": 0.046, "material": "cloth",  "uv_region": (0.0, 0.5)},
    "Pants":  {"dna_key": "pants",  "kind": "shell", "bones": _PANTS_BONES, "margin": 0.045, "material": "cloth",  "uv_region": (0.5, 0.5)},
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


def _make_capsule(
    p: tuple[float, float, float],
    c: tuple[float, float, float],
    radius: float,
    segments: int = 8,
) -> tuple[list[float], list[float], list[float]]:
    """A cylinder with a hemispherical cap at each end — closes the open tube
    ends so adjacent clothing segments meet seamlessly at a joint."""
    pos, nrm, idx = _make_cylinder(p, c, radius, segments)
    sp, sn, si = _make_sphere(p, radius, segments, 2)
    pos.extend(sp); nrm.extend(sn); idx.extend(i + (len(pos) // 3 - len(sp) // 3) for i in si)
    sc, scn, sci = _make_sphere(c, radius, segments, 2)
    pos.extend(sc); nrm.extend(scn); idx.extend(i + (len(pos) // 3 - len(sc) // 3) for i in sci)
    return pos, nrm, idx


# Mirror of mesh_builder._radius_for so clothing can be guaranteed thicker
# than the body's bone/joint radii at every point.
_BODY_RADIUS_MULT: dict[str, float] = {
    "Hips": 3.0, "Spine": 1.6, "Chest": 2.2, "Neck": 4.0,
    "Shoulder": 0.9, "UpperArm": 0.85, "LowerArm": 0.75,
    "UpperLeg": 0.9, "LowerLeg": 0.8,
}
_BODY_JOINT_MULT = 1.6


def _body_radius_at(bone: str, child: str, thickness_ratio: float) -> float:
    """Body cylinder radius for the bone→child segment."""
    mult = _BODY_RADIUS_MULT.get(bone, 0.5)
    dist = math.sqrt(
        (child[0] - bone[0]) ** 2 + (child[1] - bone[1]) ** 2 + (child[2] - bone[2]) ** 2
    )
    return dist * thickness_ratio * 0.5 * mult


def _body_joint_radius(bone: str, skel, children_of, parents_of, thickness_ratio: float) -> float:
    """Body's joint-sphere radius at `bone` (max adjacent cylinder radius)."""
    r = 0.0
    parent = parents_of.get(bone)
    if parent and parent in skel:
        r = max(r, _body_radius_at(skel[parent], skel[bone], thickness_ratio))
    for ch in children_of.get(bone, []):
        if ch in skel:
            r = max(r, _body_radius_at(skel[bone], skel[ch], thickness_ratio))
    jm = _BODY_JOINT_MULT if bone != "Hips" else 2.5
    return max(r, 0.012) * jm


def build_clothing_meshes(
    rest_skeleton: dict[str, tuple[float, float, float]],
    bone_hierarchy: list[tuple[str, str | None]],
    node_indices: dict[str, int],
    character_dna: dict[str, Any] | None = None,
    thickness_ratio: float = 0.08,
    body_mesh: dict | None = None,
) -> list[dict[str, Any]]:
    clothing_list: list[dict[str, Any]] = []

    _clothing = (character_dna or {}).get("clothing", {}) or {}
    shirt_dna = _clothing.get("shirt")
    pants_dna = _clothing.get("pants")
    shoes_dna = _clothing.get("shoes")
    hat_dna = _clothing.get("hat")
    jacket_dna = _clothing.get("jacket")
    hoodie_dna = _clothing.get("hoodie")

    skel = rest_skeleton

    # Belly / weight factor (1.0 = average). Fattens the torso/hip clothing so
    # a heavy body_type + belly slider never lets skin peek through the shirt.
    belly = float((character_dna or {}).get("belly", 1.0)) or 1.0

    # Hierarchy maps so we can compute the body's joint radius at each bone
    # and guarantee clothing is always thicker than the body there.
    children_of: dict[str, list[str]] = {}
    parents_of: dict[str, str | None] = {}
    for b, par in bone_hierarchy:
        children_of.setdefault(b, [])
        parents_of[b] = par
        if par:
            children_of.setdefault(par, []).append(b)

    # Clothing radius = body joint radius × margin (always covers the body,
    # including transition gaps at armpits / hip width).
    CLOTHING_MARGIN = 1.8

    def _cloth_radius(bone: str) -> float:
        base = _body_joint_radius(bone, skel, children_of, parents_of, thickness_ratio)
        if bone in ("Hips", "Spine"):
            base *= belly
        return base * CLOTHING_MARGIN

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
            "material": "cloth",
            "positions": positions,
            "normals": normals,
            "indices": indices,
            "joints": joints,
            "weights": weights,
        }

    def _capsule_between(parent: str, child: str, radius: float, segs: int = 8):
        if parent not in skel or child not in skel:
            return None
        p = skel[parent]
        c = skel[child]
        dx = c[0] - p[0]; dy = c[1] - p[1]; dz = c[2] - p[2]
        bl = math.sqrt(dx*dx + dy*dy + dz*dz)
        if bl < 1e-8:
            return None
        # Capsule = cylinder + spherical caps at both ends → adjacent
        # segments meet at a shared-radius joint sphere (seamless, hides bone).
        pos, nrm, idx = _make_capsule(p, c, radius, segs)
        return pos, nrm, idx

    def _build_torso_sleeves(
        name_prefix: str,
        mult_torso: float,
        mult_sleeve: float,
    ) -> None:
        segs = 10
        # Use the joint radius (× margin) so clothing always covers the body's
        # joint bulge. Take the MAX over each segment's two endpoints so the
        # capsule is fat enough at the fatter junction (e.g. the hip end of the
        # leg, the shoulder end of the arm), not just the distal joint. The
        # mult args make jacket/hoodie bulkier than a shirt.
        arm_r = max(_cloth_radius("Shoulder"), _cloth_radius("UpperArm")) * mult_sleeve
        leg_r = max(_cloth_radius("Hips"), _cloth_radius("UpperLeg"))
        torso_r = max(_cloth_radius("Hips"), _cloth_radius("Chest")) * mult_torso

        chest = skel.get("Chest")
        hips = skel.get("Hips")
        if chest and hips:
            c = _capsule_between("Hips", "Chest", torso_r, segs)
            if c:
                pos, nrm, idx = c
                clothing_list.append(_pack_clothing(f"{name_prefix}", pos, nrm, idx, "Spine"))

        left_shoulder = skel.get("LeftShoulder")
        left_upper = skel.get("LeftUpperArm")
        if left_shoulder and left_upper:
            c = _capsule_between("LeftShoulder", "LeftUpperArm", arm_r, 8)
            if c:
                pos, nrm, idx = c
                clothing_list.append(_pack_clothing(f"{name_prefix}SleeveL", pos, nrm, idx, "LeftShoulder"))
            c = _capsule_between("RightShoulder", "RightUpperArm", arm_r, 8)
            if c:
                pos, nrm, idx = c
                clothing_list.append(_pack_clothing(f"{name_prefix}SleeveR", pos, nrm, idx, "RightShoulder"))

        # Forearm sleeves: LeftUpperArm (elbow) → LeftLowerArm (wrist). Same
        # radius as the upper arm so the elbow joint is seamless.
        left_lower = skel.get("LeftLowerArm")
        if left_upper and left_lower:
            c = _capsule_between("LeftUpperArm", "LeftLowerArm", arm_r, 8)
            if c:
                pos, nrm, idx = c
                clothing_list.append(_pack_clothing(f"{name_prefix}ForearmL", pos, nrm, idx, "LeftLowerArm"))
        right_lower = skel.get("RightLowerArm")
        right_upper = skel.get("RightUpperArm")
        if right_upper and right_lower:
            c = _capsule_between("RightUpperArm", "RightLowerArm", arm_r, 8)
            if c:
                pos, nrm, idx = c
                clothing_list.append(_pack_clothing(f"{name_prefix}ForearmR", pos, nrm, idx, "RightLowerArm"))

    # ------------------------------------------------------------------
    # Shell-based clothing (preferred when the body mesh is available).
    # A shell is the body surface offset outward along its normals, so it
    # wraps the body EXACTLY — skin can never peek through, and a fat belly
    # (body_type + belly) is followed automatically because the body is
    # already inflated. Each entry is driven by GARMENT_REGISTRY (data), so
    # adding a garment needs no code change here. Shoes/hat/collar/ankle stay
    # as explicit shapes (below).
    # ------------------------------------------------------------------
    def _build_shell(bone_set: set[str], margin: float, name: str) -> None:
        if body_mesh is None:
            return
        bp = body_mesh.get("positions") or []
        bn = body_mesh.get("normals") or []
        bi = body_mesh.get("indices") or []
        bj = body_mesh.get("joints")
        bw = body_mesh.get("weights")
        if not bp or not bi:
            return
        # Normalize flat-list format (defensive).
        if isinstance(bp, tuple):
            bp = list(bp)
        if isinstance(bn, tuple):
            bn = list(bn)
        if isinstance(bi, tuple):
            bi = list(bi)
        if bj is not None and isinstance(bj, tuple):
            bj = list(bj)
        nv = len(bp) // 3
        # The body's joints are stored in FULL BONE_HIERARCHY order (0..M-1,
        # matching the viewer's skin joint list and the implicit-mesh skinner),
        # NOT in filtered/glTF node space. Compare both the per-vertex bone and
        # the garment's bone set in that same hierarchy-index space so left and
        # right limbs are kept symmetrically.
        bone_of = [bj[i * 4] for i in range(nv)] if bj else None
        bone_set_idx = {
            i for i, (b, _) in enumerate(bone_hierarchy) if b in bone_set
        }
        # Include a triangle only if the MAJORITY (>=2) of its vertices belong
        # to the garment's bones. Requiring "any" kept thin sliver triangles
        # that span a joint (e.g. UpperLeg<->LowerLeg at the knee), which then
        # offset along their normals and pinch/poke through the body. Requiring
        # 2 of 3 keeps the bulk of each garment and still closes most creases
        # (a triangle fully inside the region, or 2/3 on-bone, is retained).
        out_pos: list[float] = []
        out_nrm: list[float] = []
        out_idx: list[int] = []
        out_jnt: list[int] = []
        out_wgt: list[float] = []
        tri = 0
        while tri < len(bi):
            a, b_, c = bi[tri], bi[tri + 1], bi[tri + 2]
            tri += 3
            av = [bone_of[a], bone_of[b_], bone_of[c]] if bone_of else []
            if bone_of and sum(1 for v in av if v in bone_set_idx) < 2:
                continue
            for vi in (a, b_, c):
                out_pos.extend([
                    bp[vi * 3] + bn[vi * 3] * margin,
                    bp[vi * 3 + 1] + bn[vi * 3 + 1] * margin,
                    bp[vi * 3 + 2] + bn[vi * 3 + 2] * margin,
                ])
                out_nrm.extend([bn[vi * 3], bn[vi * 3 + 1], bn[vi * 3 + 2]])
                out_idx.append(len(out_pos) // 3 - 1)
                if bj:
                    out_jnt.extend([bj[vi * 4], bj[vi * 4 + 1], bj[vi * 4 + 2], bj[vi * 4 + 3]])
                    if bw:
                        out_wgt.extend([bw[vi * 4], bw[vi * 4 + 1], bw[vi * 4 + 2], bw[vi * 4 + 3]])
                    else:
                        out_wgt.extend([1.0, 0.0, 0.0, 0.0])
        if len(out_idx) < 3:
            return
        clothing_list.append({
            "name": name,
            "color": _clothing_color(name),
            "material": GARMENT_REGISTRY.get(name, {}).get("material", "cloth"),
            "positions": out_pos,
            "normals": out_nrm,
            "indices": out_idx,
            "joints": out_jnt,
            "weights": out_wgt,
        })

    _shells_built = False
    if body_mesh is not None:
        _shells_built = True
        # Build every shell-type garment present in the DNA, driven by the
        # registry. Adding a new shell garment = one GARMENT_REGISTRY entry.
        for name, spec in GARMENT_REGISTRY.items():
            if spec.get("kind") != "shell":
                continue
            dna_key = spec["dna_key"]
            if not _clothing.get(dna_key):
                continue
            _build_shell(set(spec["bones"]), float(spec["margin"]), name)

    if (shirt_dna or jacket_dna or hoodie_dna) and not _shells_built:
        _build_torso_sleeves("Shirt", 4.2, 1.8)

    if jacket_dna and not _shells_built:
        _build_torso_sleeves("Jacket", 4.8, 2.3)
        # Jacket collar — small ring at neck
        chest = skel.get("Chest")
        neck = skel.get("Neck")
        if chest and neck:
            dx = neck[0] - chest[0]; dy = neck[1] - chest[1]; dz = neck[2] - chest[2]
            neck_len = math.sqrt(dx*dx + dy*dy + dz*dz)
            collar_rad = _cloth_radius("Neck")
            c = _capsule_between("Chest", "Neck", collar_rad, 8)
            if c:
                pos, nrm, idx = c
                clothing_list.append(_pack_clothing("JacketCollar", pos, nrm, idx, "Neck"))

    if hoodie_dna and not _shells_built:
        _build_torso_sleeves("Hoodie", 4.8, 1.8)
        # Hood — cylinder behind the head
        head = skel.get("Head")
        neck = skel.get("Neck")
        if head and neck:
            dx = head[0] - neck[0]; dy = head[1] - neck[1]; dz = head[2] - neck[2]
            head_r = max(math.sqrt(dx*dx + dy*dy + dz*dz) * 0.32, 0.04)
            hood_base = (head[0], head[1] - head_r * 0.2, head[2] - head_r * 0.6)
            hood_top = (head[0], head[1] + head_r * 0.6, head[2] - head_r * 0.3)
            pos, nrm, idx = _make_cylinder(hood_base, hood_top, head_r * 0.8, 8)
            clothing_list.append(_pack_clothing("Hood", pos, nrm, idx, "Head"))

    # NOTE: shoulder/armpit/hip transitions are now covered automatically by the
    # body-derived shell (above) when a body mesh is available. The capsule
    # fillers were removed in favor of the exact-fit shell.

    if pants_dna and not _shells_built:
        pants_segs = 8
        leg_r = _cloth_radius("UpperLeg")
        # Compute upward offset: 40% from Hips toward Chest
        chest_pos = skel.get("Chest")
        hips_pos = skel.get("Hips")
        up_offset = (0.0, 0.0, 0.0)
        if chest_pos and hips_pos:
            up_offset = (
                (chest_pos[0] - hips_pos[0]) * 0.4,
                (chest_pos[1] - hips_pos[1]) * 0.4,
                (chest_pos[2] - hips_pos[2]) * 0.4,
            )
        for side, lower_bone in [("L", "LeftLowerLeg"), ("R", "RightLowerLeg")]:
            parent = "Hips"
            if parent in skel and lower_bone in skel:
                p = skel[parent]
                p_up = (p[0] + up_offset[0], p[1] + up_offset[1], p[2] + up_offset[2])
                c = skel[lower_bone]
                dx = c[0] - p[0]; dy = c[1] - p[1]; dz = c[2] - p[2]
                leg_len = math.sqrt(dx*dx + dy*dy + dz*dz)
                # One radius end-to-end → seamless knee; capsule hides the joint.
                pos, nrm, idx = _make_capsule(p_up, c, leg_r, pants_segs)
                upper_bone = "LeftUpperLeg" if side == "L" else "RightUpperLeg"
                clothing_list.append(_pack_clothing(f"Pants{side}", pos, nrm, idx, upper_bone))

        # Hip-width filler — short capsules from the Hips joint outward to each
        # UpperLeg start, sealing the hip-splay transition (the pant leg starts
        # at Hips, so the outer/upper hip needs coverage). NOT a between-legs
        # capsule (the body's natural leg gap stays open).
        for side, ul_bone in [("L", "LeftUpperLeg"), ("R", "RightUpperLeg")]:
            if hips_pos and ul_bone in skel:
                hip_r = _cloth_radius("Hips")
                ul_r = _cloth_radius("UpperLeg")
                c = _capsule_between("Hips", ul_bone, max(hip_r, ul_r), 8)
                if c:
                    pos, nrm, idx = c
                    clothing_list.append(_pack_clothing(f"Hip{side}", pos, nrm, idx, "Hips"))

    # Ankle capsules — bridge from LowerLeg to Foot (seamless, hides bone).
    # Only when there's a pant leg or shoe to connect to.
    if pants_dna or shoes_dna:
        for side, leg_bone, foot_bone in [("L", "LeftLowerLeg", "LeftFoot"), ("R", "RightLowerLeg", "RightFoot")]:
            if leg_bone in skel and foot_bone in skel:
                ankle_rad = max(_cloth_radius("Hips"), _cloth_radius("UpperLeg"), _cloth_radius("LowerLeg"))
                c = _capsule_between(leg_bone, foot_bone, ankle_rad, 6)
                if c:
                    pos, nrm, idx = c
                    clothing_list.append(_pack_clothing(f"Ankle{side}", pos, nrm, idx, foot_bone))

    if shoes_dna:
        for side, bone in [("L", "LeftFoot"), ("R", "RightFoot")]:
            if bone in skel:
                pos = skel[bone]
                # Flat, forward-facing shoe: forward = +Z, up = +Y, right = ±X.
                fwd = (0.0, 0.0, 1.0)
                upv = (0.0, 1.0, 0.0)
                right = (-1.0, 0.0, 0.0) if side == "L" else (1.0, 0.0, 0.0)
                px, py, pz = pos
                # Scale shoe by lower-leg length
                parent_leg = "LeftLowerLeg" if side == "L" else "RightLowerLeg"
                foot_scale = 1.0
                if parent_leg in skel:
                    pp = skel[parent_leg]
                    leg_len = math.sqrt((px-pp[0])**2 + (py-pp[1])**2 + (pz-pp[2])**2)
                    foot_scale = max(leg_len / 0.35, 0.5)
                flen = 0.05 * foot_scale; fwid = 0.035 * foot_scale; fht = 0.025 * foot_scale
                pos_out: list[float] = []; nrm_out: list[float] = []; idx_out: list[float] = []
                base = 0
                for i in range(6):
                    a1 = 2 * math.pi * i / 6
                    a2 = 2 * math.pi * (i + 1) / 6
                    c1, s1 = math.cos(a1), math.sin(a1)
                    c2, s2 = math.cos(a2), math.sin(a2)
                    r1x = c1 * right[0] + s1 * upv[0]
                    r1y = c1 * right[1] + s1 * upv[1]
                    r1z = c1 * right[2] + s1 * upv[2]
                    r2x = c2 * right[0] + s2 * upv[0]
                    r2y = c2 * right[1] + s2 * upv[1]
                    r2z = c2 * right[2] + s2 * upv[2]
                    fnx = r1x + r2x; fny = r1y + r2y; fnz = r1z + r2z
                    fm = math.sqrt(fnx*fnx + fny*fny + fnz*fnz)
                    if fm > 1e-10:
                        fnx /= fm; fny /= fm; fnz /= fm
                    else:
                        fnx, fny, fnz = r1x, r1y, r1z
                    for r in ((c1, s1), (c2, s2)):
                        cr, sr = r
                        rw_b = fwid * 0.5
                        rw_f = fwid * 0.35
                        for t, rw2 in ((-flen, rw_b), (flen * 0.6, rw_f)):
                            vx = px + t * fwd[0] + cr * rw2 * right[0] + sr * fht * upv[0]
                            vy = py + t * fwd[1] + cr * rw2 * right[1] + sr * fht * upv[1]
                            vz = pz + t * fwd[2] + cr * rw2 * right[2] + sr * fht * upv[2]
                            pos_out.extend([vx, vy, vz])
                            nrm_out.extend([fnx, fny, fnz])
                    idx_out.extend([base, base+1, base+2, base, base+2, base+3])
                    base += 4
                clothing_list.append(_pack_clothing(f"Shoe{side}", pos_out, nrm_out, idx_out, bone))

    if hat_dna and "Head" in skel and "Neck" in skel:
        head = skel["Head"]
        neck = skel["Neck"]
        dx = head[0] - neck[0]; dy = head[1] - neck[1]; dz = head[2] - neck[2]
        head_r = max(math.sqrt(dx*dx + dy*dy + dz*dz) * 0.55, 0.05)
        # Hat must fully cover the hair scalp: radius >= hair cap radius and
        # height tall enough to sit above the hair cap top.
        hat_r = head_r * 1.15
        # Cap from the scalp up past the top of the head.
        top = (head[0], head[1] + head_r * 1.5, head[2])
        pos, nrm, idx = _make_cylinder(head, top, hat_r, 10)
        clothing_list.append(_pack_clothing("Hat", pos, nrm, idx, "Head"))
        # Brim: a wide flat disc around the scalp base.
        brim_pos, brim_nrm, brim_idx = _make_cylinder(
            (head[0], head[1] - head_r * 0.15, head[2]),
            head,
            hat_r * 1.5,
            12,
        )
        clothing_list.append(_pack_clothing("HatBrim", brim_pos, brim_nrm, brim_idx, "Head"))

    return clothing_list


def _terminal_dir(bone_name: str, skel: dict) -> tuple[float, float, float]:
    if bone_name in skel:
        return (0.0, -1.0, 0.0)
    return (0.0, -1.0, 0.0)
