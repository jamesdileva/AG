from __future__ import annotations
import math
from typing import Any
import numpy as np


def radii_for(
    bone: str,
    base: float,
    girth: float = 1.0,
    body_shape: str = "androgynous",
    belly: float = 1.0,
) -> tuple[float, float]:
    """Tapered (r0 at parent end, r1 at child end) radii for a segment.

    Modified by *belly* (torso mass), *girth* (overall species mass) and
    *body_shape* (masculine/feminine silhouette). Shoulders widen on
    masculine, hips widen on feminine; a defined waist pinches the Spine.
    """
    g = max(0.5, girth)
    bs = body_shape or "androgynous"
    # Stronger sex read: males get broad shoulders + narrow hips; females
    # get narrow shoulders + wide hips + a pinched waist (hourglass).
    shoulder_mul = 1.3 if bs == "masculine" else (0.78 if bs == "feminine" else 1.0)
    hip_mul = 1.3 if bs == "feminine" else (0.85 if bs == "masculine" else 1.0)
    waist_pinch = 0.7 if bs == "feminine" else (0.95 if bs == "masculine" else 1.0)
    if bone == "Hips":
        return base * 3.4 * belly * g * hip_mul, base * 2.8 * belly * g * hip_mul
    if bone == "Spine":
        return (base * 2.0 * belly * g * waist_pinch, base * 2.5 * belly * g)
    if bone == "Chest":
        chest_mul = 1.25 if bs == "masculine" else (0.82 if bs == "feminine" else 1.0)
        return base * 2.4 * g * chest_mul, base * 1.7 * g * chest_mul
    if bone == "Neck":
        # Taper the neck so it is clearly NARROWER than the head sphere, even on
        # heavy bodies — otherwise the thick neck/upper-chest engulfs the head.
        neck_mul = 0.8 if bs == "masculine" else (0.68 if bs == "feminine" else 0.8)
        return base * 2.4 * neck_mul, base * 1.8 * neck_mul
    if "Shoulder" in bone:
        return base * 0.9 * shoulder_mul * g, base * 0.85 * shoulder_mul * g
    if "UpperArm" in bone:
        return base * 0.85 * g, base * 0.75 * g
    if "LowerArm" in bone:
        return base * 0.75 * g, base * 0.6 * g
    if "UpperLeg" in bone:
        return base * 0.9 * g * hip_mul, base * 0.8 * g * hip_mul
    if "LowerLeg" in bone:
        return base * 0.8 * g, base * 0.62 * g
    return base * 0.5 * g, base * 0.5 * g


def head_radius(
    neck_distance: float,
    thickness_ratio: float = 0.08,
) -> float:
    """Proportional head radius.

    Scales modestly with *thickness_ratio* (body mass) so a heavy body does
    not engulf a fixed-size head, while staying clearly larger than the neck
    tube. Shared by the body Head sphere and the face meshes so head + face
    stay consistent.
    """
    # Base proportion of the neck->head bone distance, larger than before so
    # the head reads as a head, not a ball on a stick.
    # Base proportion of the neck->head bone distance: a real head is roughly
    # the neck length in radius (not half of it), so it reads as a head.
    r = neck_distance * 0.85
    # Mild growth with body thickness (head fattens a little, not like torso).
    grow = 0.9 + 0.1 * (thickness_ratio / 0.08)
    r = r * grow
    # The head must be clearly WIDER than the (tapered) neck tube, otherwise a
    # heavy body's thick neck/upper-chest swallows it. Enforce a 1.4x margin.
    neck_r = radii_for("Neck", thickness_ratio)[1]
    r = max(r, neck_r * 1.4)
    return max(r, 0.12)


def _build_bone_boxes(
    rest_skeleton: dict[str, tuple[float, float, float]],
    bone_hierarchy: list[tuple[str, str | None]],
    node_indices: dict[str, int],
    thickness_ratio: float = 0.08,
    belly: float = 1.0,
    detail: float = 0.0,
    girth: float = 1.0,
    body_shape: str = "androgynous",
    parts: set[str] | None = None,
) -> tuple[list[float], list[float], list[int], list[int], list[int]]:
    """Build the capsule-union body. When `parts` is given (e.g. {"hands",
    "feet"}), only the matching terminal branches are emitted — used by the
    lofted body builder to reuse the polished hand/foot shapes."""
    _PART_HAND = "hands"
    _PART_FOOT = "feet"

    def _want(category: str) -> bool:
        if parts is None:
            return True
        return category in parts

    all_positions: list[float] = []
    all_normals: list[float] = []
    all_joints: list[int] = []
    all_weights: list[float] = []
    all_indices: list[int] = []

    children: dict[str, list[str]] = {}
    for child, parent in bone_hierarchy:
        if parent is not None:
            children.setdefault(parent, []).append(child)

    def _cylinder(p, c, radius, joint_idx, segments=8):
        dx = c[0] - p[0]; dy = c[1] - p[1]; dz = c[2] - p[2]
        length = math.sqrt(dx * dx + dy * dy + dz * dz)
        if length < 1e-8:
            return _sphere(p, radius * 2, joint_idx, max(segments, 4), 2)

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

        pos_out = []; nrm_out = []; idx_out = []
        base = 0
        for i in range(segments):
            a1 = 2 * math.pi * i / segments
            a2 = 2 * math.pi * (i + 1) / segments
            c1, s1 = math.cos(a1), math.sin(a1)
            c2, s2 = math.cos(a2), math.sin(a2)

            r1x = c1 * xx + s1 * zx; r1y = c1 * xy + s1 * zy; r1z = c1 * xz + s1 * zz
            r2x = c2 * xx + s2 * zx; r2y = c2 * xy + s2 * zy; r2z = c2 * xz + s2 * zz

            fnx = r1x + r2x; fny = r1y + r2y; fnz = r1z + r2z
            fm = math.sqrt(fnx * fnx + fny * fny + fnz * fnz)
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

            for _ in range(4):
                all_joints.extend([joint_idx, 0, 0, 0])
                all_weights.extend([1.0, 0.0, 0.0, 0.0])

        return pos_out, nrm_out, idx_out

    def _ellipsoid(center, rx, ry, rz, joint_idx, segments=8, rings=4):
        pos_out = []; nrm_out = []; idx_out = []
        base = 0
        for ring in range(rings):
            t1 = math.pi * ring / rings
            t2 = math.pi * (ring + 1) / rings
            for seg in range(segments):
                p1 = 2 * math.pi * seg / segments
                p2 = 2 * math.pi * (seg + 1) / segments
                corners = []
                for theta, phi in [(t1, p1), (t2, p1), (t2, p2), (t1, p2)]:
                    nx = math.sin(theta) * math.cos(phi)
                    ny = math.cos(theta)
                    nz = math.sin(theta) * math.sin(phi)
                    corners.append((
                        center[0] + rx * nx,
                        center[1] + ry * ny,
                        center[2] + rz * nz,
                        nx, ny, nz,
                    ))
                for (vx, vy, vz, nx, ny, nz) in corners:
                    pos_out.extend([vx, vy, vz])
                    nrm_out.extend([nx, ny, nz])

                idx_out.extend([base, base + 1, base + 2, base, base + 2, base + 3])
                base += 4

                for _ in range(4):
                    all_joints.extend([joint_idx, 0, 0, 0])
                    all_weights.extend([1.0, 0.0, 0.0, 0.0])

        return pos_out, nrm_out, idx_out

    def _sphere(center, radius, joint_idx, segments=8, rings=4):
        return _ellipsoid(center, radius, radius, radius, joint_idx, segments, rings)

    def _capsule(p, c, radius, joint_idx, segments=8):
        """Cylinder with spherical end caps ? seamless at joints, no gaps."""
        pos_out, nrm_out, idx_out = _cylinder(p, c, radius, joint_idx, segments)
        # Spherical caps at both endpoints
        sp, spn, spi = _sphere(p, radius, joint_idx, segments, 3)
        pos_out.extend(sp); nrm_out.extend(spn)
        idx_out.extend(i + (len(pos_out) // 3 - len(sp) // 3) for i in spi)
        sc, scn, sci = _sphere(c, radius, joint_idx, segments, 3)
        pos_out.extend(sc); nrm_out.extend(scn)
        idx_out.extend(i + (len(pos_out) // 3 - len(sc) // 3) for i in sci)
        return pos_out, nrm_out, idx_out

    def _tapered_capsule(p, c, r0, r1, joint_idx, segments=8):
        """Capsule with different radii at the two ends (smooth limb taper)."""
        dx = c[0] - p[0]; dy = c[1] - p[1]; dz = c[2] - p[2]
        length = math.sqrt(dx * dx + dy * dy + dz * dz)
        if length < 1e-8:
            return _sphere(p, max(r0, r1) * 2, joint_idx, max(segments, 4), 2)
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

        pos_out = []; nrm_out = []; idx_out = []
        base = 0
        for i in range(segments):
            a1 = 2 * math.pi * i / segments
            a2 = 2 * math.pi * (i + 1) / segments
            c1, s1 = math.cos(a1), math.sin(a1)
            c2, s2 = math.cos(a2), math.sin(a2)
            r1x = c1 * xx + s1 * zx; r1y = c1 * xy + s1 * zy; r1z = c1 * xz + s1 * zz
            r2x = c2 * xx + s2 * zx; r2y = c2 * xy + s2 * zy; r2z = c2 * xz + s2 * zz
            fnx = r1x + r2x; fny = r1y + r2y; fnz = r1z + r2z
            fm = math.sqrt(fnx * fnx + fny * fny + fnz * fnz)
            if fm > 1e-10:
                fnx /= fm; fny /= fm; fnz /= fm
            else:
                fnx, fny, fnz = r1x, r1y, r1z
            # four verts: p-side (r0) and c-side (r1)
            p1r1 = (p[0] + r0 * r1x, p[1] + r0 * r1y, p[2] + r0 * r1z)
            p1r2 = (p[0] + r0 * r2x, p[1] + r0 * r2y, p[2] + r0 * r2z)
            p2r1 = (c[0] + r1 * r1x, c[1] + r1 * r1y, c[2] + r1 * r1z)
            p2r2 = (c[0] + r1 * r2x, c[1] + r1 * r2y, c[2] + r1 * r2z)
            for (vx, vy, vz) in (p1r1, p2r1, p2r2, p1r2):
                pos_out.extend([vx, vy, vz])
                nrm_out.extend([fnx, fny, fnz])
            idx_out.extend([base, base + 1, base + 2, base, base + 2, base + 3])
            base += 4
            for _ in range(4):
                all_joints.extend([joint_idx, 0, 0, 0])
                all_weights.extend([1.0, 0.0, 0.0, 0.0])
        sp, spn, spi = _sphere(p, r0, joint_idx, segments, 3)
        pos_out.extend(sp); nrm_out.extend(spn)
        idx_out.extend(i + (len(pos_out) // 3 - len(sp) // 3) for i in spi)
        sc, scn, sci = _sphere(c, r1, joint_idx, segments, 3)
        pos_out.extend(sc); nrm_out.extend(scn)
        idx_out.extend(i + (len(pos_out) // 3 - len(sc) // 3) for i in sci)
        return pos_out, nrm_out, idx_out

    def _ear_shape(pos, forward, up, right, joint_idx):
        """Pointy/animal ear: a cone rising up and outward from the head."""
        segs = 8
        is_left = bone_name.startswith("Left")
        # Outward = horizontal component of the ear bone direction (away from skull).
        outward = (right[0] if (is_left and right[0] <= 0) or (not is_left and right[0] >= 0) else -right[0],
                   right[1], right[2])
        em = math.sqrt(outward[0]*outward[0] + outward[1]*outward[1] + outward[2]*outward[2]) or 1.0
        outx, outy, outz = outward[0]/em, outward[1]/em, outward[2]/em
        height = 0.060
        base_r = 0.028
        pos_out = []; nrm_out = []; idx_out = []
        tip = (pos[0] + outx * height, pos[1] + up[1] * height * 0.6 + outy * height * 0.4, pos[2] + outz * height)
        ring = []
        for i in range(segs):
            a = 2 * math.pi * i / segs
            c, s = math.cos(a) * base_r, math.sin(a) * base_r
            rx = pos[0] + c * right[0] + s * up[0]
            ry = pos[1] + c * right[1] + s * up[1]
            rz = pos[2] + c * right[2] + s * up[2]
            ring.append((rx, ry, rz))
        base_v = len(pos_out) // 3
        for x, y, z in ring:
            pos_out.extend([x, y, z]); nrm_out.extend([0.0, 0.0, 0.0])
        pos_out.extend([tip[0], tip[1], tip[2]]); nrm_out.extend([outx, outy, outz])
        tip_v = len(pos_out) // 3 - 1
        for i in range(segs):
            ncx = (ring[i][0] + ring[(i + 1) % segs][0]) * 0.5 - pos[0]
            ncz = (ring[i][2] + ring[(i + 1) % segs][2]) * 0.5 - pos[2]
            nm = math.sqrt(ncx*ncx + ncz*ncz) or 1.0
            nrm_out[base_v + i * 3: base_v + i * 3 + 3] = [ncx/nm, 0.0, ncz/nm]
            idx_out.extend([base_v + i, base_v + (i + 1) % segs, tip_v])
        nv = len(pos_out) // 3
        for _ in range(nv):
            all_joints.extend([joint_idx, 0, 0, 0])
            all_weights.extend([1.0, 0.0, 0.0, 0.0])
        return pos_out, nrm_out, idx_out

    def _hand_shape(pos, forward, up, right, joint_idx):
        """Polished hand: rounded palm + 4 tapered fingers + a thumb stub."""
        palm_len = 0.045
        palm_wid = 0.045
        palm_thick = 0.022
        pos_out = []; nrm_out = []; idx_out = []
        segs = 8

        def _append(verts, nrms, jnt_idx=joint_idx):
            bv = len(pos_out) // 3
            pos_out.extend(verts)
            nrm_out.extend(nrms)
            idx0 = len(idx_out)
            # Build a simple triangle fan strip for the incoming ring pairs.
            # Callers pass pre-built (pos,nrm,idx) tuples instead.
            return bv

        # Palm: a short rounded box (two rings along forward).
        base = 0
        for i in range(segs):
            a1 = 2 * math.pi * i / segs
            a2 = 2 * math.pi * (i + 1) / segs
            c1, s1 = math.cos(a1), math.sin(a1)
            c2, s2 = math.cos(a2), math.sin(a2)
            r1x = c1 * right[0] + s1 * up[0]
            r1y = c1 * right[1] + s1 * up[1]
            r1z = c1 * right[2] + s1 * up[2]
            r2x = c2 * right[0] + s2 * up[0]
            r2y = c2 * right[1] + s2 * up[1]
            r2z = c2 * right[2] + s2 * up[2]
            fnx = r1x + r2x; fny = r1y + r2y; fnz = r1z + r2z
            fm = math.sqrt(fnx*fnx + fny*fny + fnz*fnz) or 1.0
            fnx, fny, fnz = fnx/fm, fny/fm, fnz/fm
            for r in ((c1, s1), (c2, s2)):
                cr, sr = r
                rr = palm_wid * 0.5
                for t in (-palm_len, palm_len):
                    px = pos[0] + t * forward[0] + cr * rr * right[0] + sr * palm_thick * up[0]
                    py = pos[1] + t * forward[1] + cr * rr * right[1] + sr * palm_thick * up[1]
                    pz = pos[2] + t * forward[2] + cr * rr * right[2] + sr * palm_thick * up[2]
                    pos_out.extend([px, py, pz])
                    nrm_out.extend([fnx, fny, fnz])
            idx_out.extend([base, base + 1, base + 2, base, base + 2, base + 3])
            base += 4
            for _ in range(4):
                all_joints.extend([joint_idx, 0, 0, 0])
                all_weights.extend([1.0, 0.0, 0.0, 0.0])

        # Four fingers fanning across the front of the palm.
        palm_front = (pos[0] + palm_len * forward[0], pos[1] + palm_len * forward[1],
                      pos[2] + palm_len * forward[2])
        for fi in range(4):
            fwd = (fi - 1.5) / 3.2
            root = (palm_front[0] + fwd * palm_wid * right[0],
                    palm_front[1] + fwd * palm_wid * right[1],
                    palm_front[2] + fwd * palm_wid * right[2])
            tip = (root[0] + 0.050 * forward[0], root[1] + 0.050 * forward[1],
                   root[2] + 0.050 * forward[2])
            res = _tapered_capsule(root, tip, 0.012, 0.008, joint_idx, 6)
            if res:
                pd, nd, id_ = res
                bv = len(pos_out) // 3
                pos_out.extend(pd); nrm_out.extend(nd)
                idx_out.extend(i + bv for i in id_)
                # joints/weights already appended inside _tapered_capsule closure
        # Thumb: a stub angled off the side of the palm.
        thumb_root = (pos[0] - palm_len * 0.4 * forward[0] + palm_wid * 0.55 * right[0],
                      pos[1] - palm_len * 0.4 * forward[1] + palm_wid * 0.55 * right[1],
                      pos[2] - palm_len * 0.4 * forward[2] + palm_wid * 0.55 * right[2])
        thumb_tip = (thumb_root[0] - 0.006 * forward[0] + 0.038 * right[0],
                     thumb_root[1] - 0.006 * forward[1] + 0.038 * right[1],
                     thumb_root[2] - 0.006 * forward[2] + 0.038 * right[2])
        res = _tapered_capsule(thumb_root, thumb_tip, 0.012, 0.008, joint_idx, 6)
        if res:
            pd, nd, id_ = res
            bv = len(pos_out) // 3
            pos_out.extend(pd); nrm_out.extend(nd)
            idx_out.extend(i + bv for i in id_)
        return pos_out, nrm_out, idx_out

    def _foot_shape(pos, forward, up, right, joint_idx):
        parent_pos = rest_skeleton.get(parent_name) if parent_name else None
        foot_scale = 1.0
        if parent_pos:
            dx = pos[0] - parent_pos[0]; dy = pos[1] - parent_pos[1]; dz = pos[2] - parent_pos[2]
            bl = math.sqrt(dx*dx + dy*dy + dz*dz)
            foot_scale = max(bl / 0.35, 0.5)
        # The foot must lie flat on the ground and point forward (+Z in T-pose).
        # The raw bone direction points up/forward (ankle?foot), so we override
        # it with a world-aligned basis: forward = +Z, up = +Y, right = ±X.
        is_left = bone_name.startswith("Left")
        fwd = (0.0, 0.0, 1.0)
        upv = (0.0, 1.0, 0.0)
        rgt = (-1.0, 0.0, 0.0) if is_left else (1.0, 0.0, 0.0)
        flen = 0.075 * foot_scale
        fwid = 0.050 * foot_scale
        fht = 0.030 * foot_scale
        segs = 8
        pos_out = []; nrm_out = []; idx_out = []
        base = 0
        # Sole ring (heel to toe) — raised slightly at the mid-foot (arch).
        for i in range(segs):
            a1 = 2 * math.pi * i / segs
            a2 = 2 * math.pi * (i + 1) / segs
            c1, s1 = math.cos(a1), math.sin(a1)
            c2, s2 = math.cos(a2), math.sin(a2)
            r1x = c1 * rgt[0] + s1 * upv[0]
            r1y = c1 * rgt[1] + s1 * upv[1]
            r1z = c1 * rgt[2] + s1 * upv[2]
            r2x = c2 * rgt[0] + s2 * upv[0]
            r2y = c2 * rgt[1] + s2 * upv[1]
            r2z = c2 * rgt[2] + s2 * upv[2]
            fnx = r1x + r2x; fny = r1y + r2y; fnz = r1z + r2z
            fm = math.sqrt(fnx*fnx + fny*fny + fnz*fnz) or 1.0
            fnx, fny, fnz = fnx/fm, fny/fm, fnz/fm
            for r in ((c1, s1), (c2, s2)):
                cr, sr = r
                for t, rw, lift in (
                    (-flen, fwid * 0.5, 0.0),          # heel
                    (0.0, fwid * 0.55, fht * 0.6),     # arch (raised mid-foot)
                    (flen * 0.55, fwid * 0.42, 0.0),    # ball of foot
                ):
                    px = pos[0] + t * fwd[0] + cr * rw * rgt[0] + sr * (fht + lift) * upv[0]
                    py = pos[1] + t * fwd[1] + cr * rw * rgt[1] + sr * (fht + lift) * upv[1]
                    pz = pos[2] + t * fwd[2] + cr * rw * rgt[2] + sr * (fht + lift) * upv[2]
                    pos_out.extend([px, py, pz])
                    nrm_out.extend([fnx, fny, fnz])
            idx_out.extend([base, base + 1, base + 2, base, base + 2, base + 3,
                            base + 3, base + 2, base + 4, base + 3, base + 4, base + 5])
            base += 6
            for _ in range(6):
                all_joints.extend([joint_idx, 0, 0, 0])
                all_weights.extend([1.0, 0.0, 0.0, 0.0])
        # Five toe bumps across the front (+fwd) of the foot.
        for ti in range(5):
            toff = (ti - 2.0) / 2.2
            tp = (pos[0] + flen * 0.5 * fwd[0] + toff * fwid * 0.7 * rgt[0],
                  pos[1] + flen * 0.5 * fwd[1] + toff * fwid * 0.7 * rgt[1],
                  pos[2] + flen * 0.5 * fwd[2] + toff * fwid * 0.7 * rgt[2])
            res = _sphere(tp, fht * (0.5 - 0.05 * ti), joint_idx, 6, 3)
            if res:
                pd, nd, id_ = res
                bv = len(pos_out) // 3
                pos_out.extend(pd); nrm_out.extend(nd)
                idx_out.extend(i + bv for i in id_)
        return pos_out, nrm_out, idx_out

    def _segments_for(bone: str) -> int:
        if bone in ("Hips", "Spine", "Chest", "Neck"):
            return 8
        return 6

    def _radius_for(bone: str, child: str, base: float) -> float:
        """Uniform radius for a bone?child segment (used for joint caps)."""
        r0, r1 = _radii_for(bone, child, base)
        return max(r0, r1)

    def _radii_for(bone: str, child: str, base: float) -> tuple[float, float]:
        return radii_for(bone, base, girth=girth, body_shape=body_shape, belly=belly)

    def _terminal_dir(bone_name: str, parent_name: str | None) -> tuple[float, float, float]:
        if parent_name and parent_name in rest_skeleton:
            pp = rest_skeleton[parent_name]
            p = rest_skeleton[bone_name]
            dx = p[0] - pp[0]; dy = p[1] - pp[1]; dz = p[2] - pp[2]
            d = math.sqrt(dx * dx + dy * dy + dz * dz)
            if d > 1e-8:
                return (dx / d, dy / d, dz / d)
        return (0.0, -1.0, 0.0)

    # Pre-compute max radius at each joint for gap-free joints
    joint_max_radius: dict[str, float] = {}
    for bone_name, parent_name in bone_hierarchy:
        if bone_name not in rest_skeleton:
            continue
        child_list = children.get(bone_name, [])
        pos = rest_skeleton[bone_name]
        max_r = 0.0
        if parent_name and parent_name in rest_skeleton:
            pp = rest_skeleton[parent_name]
            dx = pos[0] - pp[0]; dy = pos[1] - pp[1]; dz = pos[2] - pp[2]
            bl = math.sqrt(dx*dx + dy*dy + dz*dz)
            max_r = max(max_r, _radius_for(parent_name, bone_name, bl * thickness_ratio * 0.5))
        for cn in child_list:
            if cn not in rest_skeleton:
                continue
            cp = rest_skeleton[cn]
            dx = cp[0] - pos[0]; dy = cp[1] - pos[1]; dz = cp[2] - pos[2]
            bl = math.sqrt(dx*dx + dy*dy + dz*dz)
            max_r = max(max_r, _radius_for(bone_name, cn, bl * thickness_ratio * 0.5))
        joint_max_radius[bone_name] = max_r

    for bone_name, parent_name in bone_hierarchy:
        if bone_name not in rest_skeleton:
            continue
        if bone_name not in node_indices:
            continue

        joint_idx = node_indices[bone_name]
        child_list = children.get(bone_name, [])
        pos = rest_skeleton[bone_name]

        # When a parts filter is active, only emit the terminals that match
        # (hands/feet). Skip everything else so the lofted body builder can
        # compose a fully custom torso/limbs around these polished extras.
        if parts is not None:
            is_hand = "Hand" in bone_name and _want(_PART_HAND)
            is_foot = "Foot" in bone_name and _want(_PART_FOOT)
            if not (is_hand or is_foot):
                continue
            # Still allow a small joint cap for the hand/foot base.
            if bone_name == "Hips" or (parent_name is not None and parent_name in rest_skeleton):
                jr_mult = 2.5 if bone_name == "Hips" else 1.6
                jr = max(joint_max_radius.get(bone_name, 0.012), 0.012) * jr_mult
                if jr > 0.01:
                    jr_result = _sphere(pos, jr, joint_idx, 8, 3)
                    if jr_result:
                        jp, jn, jidx = jr_result
                        jbv = len(all_positions) // 3
                        all_positions.extend(jp)
                        all_normals.extend(jn)
                        all_indices.extend(i + jbv for i in jidx)
            if "Hand" in bone_name:
                d = _terminal_dir(bone_name, parent_name)
                up = (0.0, 1.0, 0.0) if abs(d[1]) < 0.9 else (1.0, 0.0, 0.0)
                right = (d[1] * up[2] - d[2] * up[1], d[2] * up[0] - d[0] * up[2], d[0] * up[1] - d[1] * up[0])
                rm = math.sqrt(right[0]*right[0] + right[1]*right[1] + right[2]*right[2])
                if rm > 1e-10:
                    right = (right[0]/rm, right[1]/rm, right[2]/rm)
                else:
                    right = (1.0, 0.0, 0.0)
                result = _hand_shape(pos, d, up, right, joint_idx)
            elif "Foot" in bone_name:
                d = _terminal_dir(bone_name, parent_name)
                up = (0.0, 1.0, 0.0) if abs(d[1]) < 0.9 else (1.0, 0.0, 0.0)
                right = (d[1] * up[2] - d[2] * up[1], d[2] * up[0] - d[0] * up[2], d[0] * up[1] - d[1] * up[0])
                rm = math.sqrt(right[0]*right[0] + right[1]*right[1] + right[2]*right[2])
                if rm > 1e-10:
                    right = (right[0]/rm, right[1]/rm, right[2]/rm)
                else:
                    right = (1.0, 0.0, 0.0)
                result = _foot_shape(pos, d, up, right, joint_idx)
            else:
                result = None
            if result:
                p, n, idx = result
                base_vert = len(all_positions) // 3
                all_positions.extend(p)
                all_normals.extend(n)
                all_indices.extend(i + base_vert for i in idx)
            continue

        if not child_list:
            if bone_name == "Head":
                parent_pos = rest_skeleton.get(parent_name) if parent_name else None
                if parent_pos:
                    dx = pos[0] - parent_pos[0]; dy = pos[1] - parent_pos[1]; dz = pos[2] - parent_pos[2]
                    nd = math.sqrt(dx * dx + dy * dy + dz * dz)
                    r = head_radius(nd, thickness_ratio)
                else:
                    r = 0.09
                result = _sphere(pos, r, joint_idx, 14, 14)
            elif "Foot" in bone_name:
                d = _terminal_dir(bone_name, parent_name)
                up = (0.0, 1.0, 0.0) if abs(d[1]) < 0.9 else (1.0, 0.0, 0.0)
                right = (d[1] * up[2] - d[2] * up[1], d[2] * up[0] - d[0] * up[2], d[0] * up[1] - d[1] * up[0])
                rm = math.sqrt(right[0]*right[0] + right[1]*right[1] + right[2]*right[2])
                if rm > 1e-10:
                    right = (right[0]/rm, right[1]/rm, right[2]/rm)
                else:
                    right = (1.0, 0.0, 0.0)
                result = _foot_shape(pos, d, up, right, joint_idx)
            elif "Hand" in bone_name:
                d = _terminal_dir(bone_name, parent_name)
                up = (0.0, 1.0, 0.0) if abs(d[1]) < 0.9 else (1.0, 0.0, 0.0)
                right = (d[1] * up[2] - d[2] * up[1], d[2] * up[0] - d[0] * up[2], d[0] * up[1] - d[1] * up[0])
                rm = math.sqrt(right[0]*right[0] + right[1]*right[1] + right[2]*right[2])
                if rm > 1e-10:
                    right = (right[0]/rm, right[1]/rm, right[2]/rm)
                else:
                    right = (1.0, 0.0, 0.0)
                result = _hand_shape(pos, d, up, right, joint_idx)
            elif "Ear" in bone_name:
                d = _terminal_dir(bone_name, parent_name)
                up = (0.0, 1.0, 0.0) if abs(d[1]) < 0.9 else (1.0, 0.0, 0.0)
                right = (d[1] * up[2] - d[2] * up[1], d[2] * up[0] - d[0] * up[2], d[0] * up[1] - d[1] * up[0])
                rm = math.sqrt(right[0]*right[0] + right[1]*right[1] + right[2]*right[2])
                if rm > 1e-10:
                    right = (right[0]/rm, right[1]/rm, right[2]/rm)
                else:
                    right = (1.0, 0.0, 0.0)
                result = _ear_shape(pos, d, up, right, joint_idx)
            else:
                result = _sphere(pos, 0.02, joint_idx, 6, 2)

            if result:
                p, n, idx = result
                base_vert = len(all_positions) // 3
                all_positions.extend(p)
                all_normals.extend(n)
                all_indices.extend(i + base_vert for i in idx)
            continue

        if bone_name == "Hips" or (parent_name is not None and parent_name in rest_skeleton):
            jr_mult = 2.5 if bone_name == "Hips" else 1.6
            jr = max(joint_max_radius.get(bone_name, 0.012), 0.012) * jr_mult
            if jr > 0.01:
                jr_result = _sphere(pos, jr, joint_idx, 8, 3)
                if jr_result:
                    jp, jn, jidx = jr_result
                    jbv = len(all_positions) // 3
                    all_positions.extend(jp)
                    all_normals.extend(jn)
                    all_indices.extend(i + jbv for i in jidx)

        for child_name in child_list:
            if child_name not in rest_skeleton:
                continue
            c = rest_skeleton[child_name]

            dx = c[0] - pos[0]; dy = c[1] - pos[1]; dz = c[2] - pos[2]
            bone_len = math.sqrt(dx * dx + dy * dy + dz * dz)
            base_r = bone_len * thickness_ratio * 0.5
            r0, r1 = _radii_for(bone_name, child_name, base_r)

            segs = _segments_for(bone_name)
            # Tapered capsule: smooth limbs, no gaps at joints.
            result = _tapered_capsule(pos, c, r0, r1, joint_idx, segs)
            if result is None:
                continue
            pos_data, nrm_data, idx_data = result
            base_vert = len(all_positions) // 3
            all_positions.extend(pos_data)
            all_normals.extend(nrm_data)
            all_indices.extend(i + base_vert for i in idx_data)

        # Smooth ellipsoidal mass bulges give the torso a humanoid (not pill)
        # read: pectorals at the chest, glutes at the hips, deltoids at the
        # shoulders. All scaled by girth + body_shape so species/gender differ.
        g = max(0.5, girth)
        bs = body_shape or "androgynous"
        if bone_name == "Chest":
            chest_r = base_r * _radii_for("Chest", "Neck", 0.3)[0]
            bv = len(all_positions) // 3
            pec = _ellipsoid(pos, chest_r * 1.2 * g, base_r * 1.5 * g, chest_r * 1.0 * g, joint_idx, 12, 6)
            all_positions.extend(pec[0]); all_normals.extend(pec[1])
            all_indices.extend(i + bv for i in pec[2])
            # Feminine bust: two forward-projection lobes on the upper chest.
            # Built as separate geometry (own joints) so it reads as breast
            # mass, not just a fatter pec cylinder. Masculine/androgynous
            # skip it (the girth-scaled pec above is enough).
            if bs == "feminine":
                for side in (-1.0, 1.0):
                    lob_pos = (pos[0] + side * chest_r * 0.55,
                               pos[1] + base_r * 0.2,
                               pos[2] + chest_r * 0.85)
                    lbv = len(all_positions) // 3
                    lobe = _ellipsoid(lob_pos, chest_r * 0.5, base_r * 0.55, chest_r * 0.55, joint_idx, 10, 6)
                    all_positions.extend(lobe[0]); all_normals.extend(lobe[1])
                    all_indices.extend(i + lbv for i in lobe[2])
        if bone_name == "Hips":
            hip_r = base_r * _radii_for("Hips", "LeftUpperLeg", 0.3)[0]
            bv = len(all_positions) // 3
            glute = _ellipsoid(pos, hip_r * 1.3 * g, base_r * 1.2 * g, hip_r * 1.05 * g, joint_idx, 12, 6)
            all_positions.extend(glute[0]); all_normals.extend(glute[1])
            all_indices.extend(i + bv for i in glute[2])
            # Feminine gluteal projection: two backward lobes on the lower
            # hips so the silhouette has a distinct rear, not a flat pill.
            if bs == "feminine":
                for side in (-1.0, 1.0):
                    gl_pos = (pos[0] + side * hip_r * 0.5,
                               pos[1] - base_r * 0.35,
                               pos[2] - hip_r * 0.7)
                    gbv = len(all_positions) // 3
                    glob = _ellipsoid(gl_pos, hip_r * 0.55, base_r * 0.5, hip_r * 0.6, joint_idx, 10, 6)
                    all_positions.extend(glob[0]); all_normals.extend(glob[1])
                    all_indices.extend(i + gbv for i in glob[2])
        if bone_name in ("LeftShoulder", "RightShoulder"):
            sh_r = base_r * _radii_for("LeftShoulder", "LeftUpperArm", 0.3)[0]
            bv = len(all_positions) // 3
            delt = _ellipsoid(pos, sh_r * 1.3 * g, sh_r * 1.3 * g, sh_r * 1.3 * g, joint_idx, 10, 5)
            all_positions.extend(delt[0]); all_normals.extend(delt[1])
            all_indices.extend(i + bv for i in delt[2])

    # Smooth normals (weld + average) so the merged body reads as one surface.
    all_positions, all_normals = compute_smooth_normals(all_positions, all_indices)

    # Real geometry micro-relief (Layer 4): displace vertices along their
    # normals by an fbm height field so skin pores / muscle undulation show at
    # grazing angles, not just via the baked normal map. Scaled by `detail`
    # (0..1) and only applied to the organic body/face surface (not clothing,
    # which is built separately and stays smooth).
    if detail and detail > 0.0:
        all_positions = apply_surface_relief(all_positions, all_normals, all_indices, detail)
        all_positions, all_normals = compute_smooth_normals(all_positions, all_indices)

    return all_positions, all_normals, all_joints, all_weights, all_indices


def _relief_hash(x: int, y: int, z: int, seed: int = 7) -> float:
    """Cheap deterministic pseudo-random in [-1, 1] for integer lattice points."""
    h = (x * 374761393 + y * 668265263 + z * 2147483647 + seed * 1442695040) & 0x7FFFFFFF
    h = (h ^ (h >> 13)) * 1274126177 & 0x7FFFFFFF
    return (h / 0x7FFFFFFF) * 2.0 - 1.0


def _relief_noise(x: float, y: float, z: float, seed: int = 7) -> float:
    """Value noise in [-1, 1] via trilinear interpolation of lattice hashes."""
    xi, yi, zi = int(math.floor(x)), int(math.floor(y)), int(math.floor(z))
    xf, yf, zf = x - xi, y - yi, z - zi
    u = xf * xf * (3.0 - 2.0 * xf)
    v = yf * yf * (3.0 - 2.0 * yf)
    w = zf * zf * (3.0 - 2.0 * zf)

    def lerp(a, b, t):
        return a + (b - a) * t

    c000 = _relief_hash(xi, yi, zi, seed)
    c100 = _relief_hash(xi + 1, yi, zi, seed)
    c010 = _relief_hash(xi, yi + 1, zi, seed)
    c110 = _relief_hash(xi + 1, yi + 1, zi, seed)
    c001 = _relief_hash(xi, yi, zi + 1, seed)
    c101 = _relief_hash(xi + 1, yi, zi + 1, seed)
    c011 = _relief_hash(xi, yi + 1, zi + 1, seed)
    c111 = _relief_hash(xi + 1, yi + 1, zi + 1, seed)
    x00 = lerp(c000, c100, u)
    x10 = lerp(c010, c110, u)
    x01 = lerp(c001, c101, u)
    x11 = lerp(c011, c111, u)
    y0 = lerp(x00, x10, v)
    y1 = lerp(x01, x11, v)
    return lerp(y0, y1, w)


def _relief_fbm(x: float, y: float, z: float, octaves: int = 4, seed: int = 7) -> float:
    amp = 0.5
    freq = 1.0
    total = 0.0
    norm = 0.0
    for _ in range(octaves):
        total += amp * _relief_noise(x * freq, y * freq, z * freq, seed)
        norm += amp
        amp *= 0.5
        freq *= 2.0
    return total / norm if norm > 0 else 0.0


def apply_surface_relief(
    positions: list[float],
    normals: list[float],
    indices: list[int],
    strength: float = 0.5,
) -> list[float]:
    """Displace each vertex along its normal by a 2-scale fbm height field.

    Coarse muscle undulation (low freq) + fine pores (high freq). Amplitude is
    tuned so at strength=0.5 the relief is sub-millimetre relative to the
    ~1.7-unit body — visible at grazing angles, invisible to the silhouette.
    The face is given a slightly finer pore scale than the body for realism.
    """
    nv = len(positions) // 3
    if nv == 0 or not normals or len(normals) < nv * 3 or strength <= 0.0:
        return positions
    s = max(0.0, min(1.0, strength))
    amp = 0.012 * s  # peak displacement in world units
    out = list(positions)
    for i in range(nv):
        nx = normals[i * 3]; ny = normals[i * 3 + 1]; nz = normals[i * 3 + 2]
        # Skip near-flat/false normals defensively.
        nm = math.sqrt(nx * nx + ny * ny + nz * nz)
        if nm < 1e-6:
            continue
        nx, ny, nz = nx / nm, ny / nm, nz / nm
        x, y, z = positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]
        # Coarse muscle undulation (low frequency) + fine pores (high freq).
        coarse = _relief_fbm(x * 6.0, y * 6.0, z * 6.0, octaves=3, seed=11)
        fine = _relief_fbm(x * 38.0, y * 38.0, z * 38.0, octaves=4, seed=23)
        h = (coarse * 0.65 + fine * 0.35) * amp
        out[i * 3] = x + nx * h
        out[i * 3 + 1] = y + ny * h
        out[i * 3 + 2] = z + nz * h
    return out


def compute_smooth_normals(
    positions: list[float],
    indices: list[int],
) -> tuple[list[float], list[float]]:
    """Weld co-located vertices and average face normals ? smooth shading."""
    import numpy as np

    num_verts = len(positions) // 3
    if num_verts == 0:
        return positions, [0.0] * len(positions)

    pos = np.array(positions, dtype=np.float64).reshape(num_verts, 3)
    # Bucket vertices by rounded position to find co-located duplicates.
    buckets: dict[tuple, list[int]] = {}
    key_round = 5
    for vi in range(num_verts):
        key = (round(float(pos[vi, 0]), key_round),
               round(float(pos[vi, 1]), key_round),
               round(float(pos[vi, 2]), key_round))
        buckets.setdefault(key, []).append(vi)

    # Map each vertex to the representative index of its bucket.
    rep = list(range(num_verts))
    for group in buckets.values():
        if len(group) < 2:
            continue
        leader = group[0]
        for v in group[1:]:
            rep[v] = leader

    face_normals: list[np.ndarray] = []
    face_valid: list[bool] = []
    for t in range(0, len(indices), 3):
        i0, i1, i2 = indices[t], indices[t + 1], indices[t + 2]
        a, b, c = pos[i0], pos[i1], pos[i2]
        n = np.cross(b - a, c - a)
        ln = np.linalg.norm(n)
        if ln > 1e-12:
            n = n / ln
            face_normals.append(n)
            face_valid.append(True)
        else:
            # Degenerate (zero-area) face: contribute no normal rather than a bogus
            # [0,1,0] that would skew the smooth normal of its shared vertices.
            face_normals.append(np.array([0.0, 0.0, 0.0]))
            face_valid.append(False)

    smooth = np.zeros((num_verts, 3), dtype=np.float64)
    for t in range(0, len(indices), 3):
        if not face_valid[t // 3]:
            continue
        fn = face_normals[t // 3]
        for vi in (indices[t], indices[t + 1], indices[t + 2]):
            smooth[rep[vi]] += fn

    for vi in range(num_verts):
        ln = np.linalg.norm(smooth[vi])
        if ln > 1e-12:
            smooth[vi] = smooth[vi] / ln
        else:
            smooth[vi] = np.array([0.0, 1.0, 0.0])

    normals = [0.0] * len(positions)
    for vi in range(num_verts):
        normals[vi * 3] = float(smooth[vi, 0])
        normals[vi * 3 + 1] = float(smooth[vi, 1])
        normals[vi * 3 + 2] = float(smooth[vi, 2])
    return positions, normals


def subdivide_mesh(
    positions: list[float],
    normals: list[float],
    indices: list[int],
    joints: list[int] | None = None,
    weights: list[float] | None = None,
    levels: int = 1,
) -> tuple[list[float], list[float], list[int], list[int] | None, list[float] | None]:
    """Midpoint-subdivide a triangle mesh `levels` times.

    Each triangle is split into 4 by inserting midpoint vertices on its edges.
    Positions/normals are linearly interpolated; joints/weights are copied from
    the first edge endpoint (single-bone rigid segments, so this is exact)."""
    if levels < 1:
        return positions, normals, indices, joints, weights

    has_skin = joints is not None and weights is not None

    for _ in range(levels):
        new_pos = list(positions)
        new_nrm = list(normals)
        new_joints = list(joints) if has_skin else None
        new_weights = list(weights) if has_skin else None
        new_idx: list[int] = []
        midpoint_cache: dict[tuple[int, int], int] = {}

        def _midpoint(a: int, b: int) -> int:
            key = (a, b) if a < b else (b, a)
            cached = midpoint_cache.get(key)
            if cached is not None:
                return cached
            mi = len(new_pos) // 3
            for o in range(3):
                new_pos.append((positions[a*3+o] + positions[b*3+o]) * 0.5)
            nx = (normals[a*3] + normals[b*3])
            ny = (normals[a*3+1] + normals[b*3+1])
            nz = (normals[a*3+2] + normals[b*3+2])
            nl = math.sqrt(nx*nx + ny*ny + nz*nz)
            if nl > 1e-10:
                nx /= nl; ny /= nl; nz /= nl
            new_nrm.extend([nx, ny, nz])
            if has_skin:
                for o in range(4):
                    new_joints.append(joints[a*4+o])
                    new_weights.append(weights[a*4+o])
            midpoint_cache[key] = mi
            return mi

        for t in range(0, len(indices), 3):
            i0, i1, i2 = indices[t], indices[t+1], indices[t+2]
            m01 = _midpoint(i0, i1)
            m12 = _midpoint(i1, i2)
            m20 = _midpoint(i2, i0)
            new_idx.extend([
                i0, m01, m20,
                m01, i1, m12,
                m20, m12, i2,
                m01, m12, m20,
            ])

        positions, normals, indices = new_pos, new_nrm, new_idx
        joints, weights = new_joints, new_weights

    return positions, normals, indices, joints, weights


def compute_smooth_weights(
    positions: list[float],
    joints_raw: list[int],
    weights_raw: list[float],
    rest_skeleton: dict[str, tuple[float, float, float]],
    bone_hierarchy: list[tuple[str, str | None]],
    node_indices: dict[str, int],
) -> tuple[list[int], list[float]]:
    num_verts = len(positions) // 3
    if num_verts == 0:
        return joints_raw, weights_raw

    import numpy as np

    bone_points: dict[int, tuple[float, float, float]] = {}
    for bone_name, idx in node_indices.items():
        if bone_name in rest_skeleton:
            bone_points[idx] = rest_skeleton[bone_name]

    child_to_parent: dict[int, int] = {}
    parent_to_children: dict[int, list[int]] = {}
    for child, parent in bone_hierarchy:
        if child not in node_indices or parent not in node_indices:
            continue
        ci = node_indices[child]
        pi = node_indices[parent]
        child_to_parent[ci] = pi
        parent_to_children.setdefault(pi, []).append(ci)

    for vi in range(num_verts):
        base = vi * 4
        orig_bone = joints_raw[base]

        parent_bone = child_to_parent.get(orig_bone)
        children = parent_to_children.get(orig_bone, [])

        orip = np.array(bone_points.get(orig_bone, [0, 0, 0]))

        if parent_bone is None or parent_bone not in bone_points:
            continue

        pp = np.array(bone_points[parent_bone])
        seg = orip - pp
        seg_len = np.linalg.norm(seg)
        if seg_len < 1e-8:
            continue

        vp = np.array([positions[vi*3], positions[vi*3+1], positions[vi*3+2]])
        t = np.dot(vp - pp, seg) / (seg_len * seg_len)
        t = max(0.0, min(1.0, t))

        if t < 0.3:
            blend = 0.4 * (1.0 - t / 0.3)
            joints_raw[base] = orig_bone
            joints_raw[base + 1] = parent_bone
            joints_raw[base + 2] = 0
            joints_raw[base + 3] = 0
            weights_raw[base] = 1.0 - blend
            weights_raw[base + 1] = blend
            weights_raw[base + 2] = 0.0
            weights_raw[base + 3] = 0.0
        elif t <= 0.7:
            joints_raw[base] = orig_bone
            joints_raw[base + 1] = parent_bone
            joints_raw[base + 2] = 0
            joints_raw[base + 3] = 0
            weights_raw[base] = 0.9
            weights_raw[base + 1] = 0.1
            weights_raw[base + 2] = 0.0
            weights_raw[base + 3] = 0.0
        else:
            if children:
                c = children[0]
                if c in bone_points:
                    cp = np.array(bone_points[c])
                    child_seg = cp - orip
                    child_len = np.linalg.norm(child_seg)
                    if child_len > 1e-8:
                        ct = np.dot(vp - orip, child_seg) / (child_len * child_len)
                        ct = max(0.0, min(1.0, ct))
                        blend = 0.4 * ct
                        joints_raw[base] = orig_bone
                        joints_raw[base + 1] = c
                        joints_raw[base + 2] = 0
                        joints_raw[base + 3] = 0
                        weights_raw[base] = 1.0 - blend
                        weights_raw[base + 1] = blend
                        weights_raw[base + 2] = 0.0
                        weights_raw[base + 3] = 0.0
                        continue

            joints_raw[base] = orig_bone
            joints_raw[base + 1] = parent_bone
            joints_raw[base + 2] = 0
            joints_raw[base + 3] = 0
            weights_raw[base] = 0.9
            weights_raw[base + 1] = 0.1
            weights_raw[base + 2] = 0.0
            weights_raw[base + 3] = 0.0

    return joints_raw, weights_raw


def compute_inverse_bind_matrices(
    gltf_nodes: list[dict[str, Any]],
    bone_hierarchy: list[tuple[str, str | None]],
    node_indices: dict[str, int],
) -> list[float]:
    def _quat_to_mat(q):
        x, y, z, w = q
        xx, yy, zz = x * x, y * y, z * z
        xy, xz, yz, wx, wy, wz = x * y, x * z, y * z, w * x, w * y, w * z
        return [
            [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy), 0],
            [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx), 0],
            [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy), 0],
            [0, 0, 0, 1],
        ]

    def _trans_mat(t):
        return [
            [1, 0, 0, t[0]],
            [0, 1, 0, t[1]],
            [0, 0, 1, t[2]],
            [0, 0, 0, 1],
        ]

    def _mat_mul(a, b):
        return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]

    # Build actual node hierarchy (parent -> children)
    n = len(gltf_nodes)
    children = [[] for _ in range(n)]
    for i, node in enumerate(gltf_nodes):
        for c in node.get("children", []):
            children[i].append(c)

    # Find root nodes (not a child of any other node)
    is_child = [False] * n
    for i in range(n):
        for c in children[i]:
            is_child[c] = True
    roots = [i for i in range(n) if not is_child[i]]

    # Compute world matrices by DFS from roots (actual hierarchy)
    world = [None] * n
    def _dfs(i, parent_world):
        node = gltf_nodes[i]
        t = node.get("translation", [0, 0, 0])
        r = node.get("rotation", [0, 0, 0, 1])
        local = _mat_mul(_trans_mat(t), _quat_to_mat(r))
        if parent_world is None:
            w = local
        else:
            w = _mat_mul(parent_world, local)
        world[i] = w
        for c in children[i]:
            _dfs(c, w)

    for root in roots:
        _dfs(root, None)

    # Compute IBM for each bone in bone_hierarchy order
    ibm = []
    for bone_name, _ in bone_hierarchy:
        ni = node_indices.get(bone_name)
        if ni is not None and ni < len(world) and world[ni] is not None:
            m = np.linalg.inv(np.array(world[ni], dtype=np.float64))
            ibm.extend(m.flatten().tolist())
        else:
            ibm.extend([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])
    return ibm
