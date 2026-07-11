from __future__ import annotations
import math
from typing import Any
import numpy as np


def _build_bone_boxes(
    rest_skeleton: dict[str, tuple[float, float, float]],
    bone_hierarchy: list[tuple[str, str | None]],
    node_indices: dict[str, int],
    thickness_ratio: float = 0.08,
) -> tuple[list[float], list[float], list[int], list[int], list[int]]:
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

    def _hand_shape(pos, forward, up, right, joint_idx):
        segs = 6
        palm_len = 0.025
        palm_wid = 0.025
        palm_thick = 0.012
        pos_out = []; nrm_out = []; idx_out = []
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
            fm = math.sqrt(fnx*fnx + fny*fny + fnz*fnz)
            if fm > 1e-10:
                fnx /= fm; fny /= fm; fnz /= fm
            else:
                fnx, fny, fnz = r1x, r1y, r1z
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

        for fi in range(3):
            fwd = (fi - 1) / 3
            fp = (pos[0] + palm_len * 1.2 * forward[0] + fwd * palm_wid * right[0],
                  pos[1] + palm_len * 1.2 * forward[1] + fwd * palm_wid * right[1],
                  pos[2] + palm_len * 1.2 * forward[2] + fwd * palm_wid * right[2])
            tip = (fp[0] + 0.025 * forward[0], fp[1] + 0.025 * forward[1], fp[2] + 0.025 * forward[2])
            for i in range(4):
                a1 = 2 * math.pi * i / 4
                a2 = 2 * math.pi * (i + 1) / 4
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
                    rad = 0.006
                    for t in (fp, tip):
                        px = t[0] + cr * rad * right[0] + sr * rad * up[0]
                        py = t[1] + cr * rad * right[1] + sr * rad * up[1]
                        pz = t[2] + cr * rad * right[2] + sr * rad * up[2]
                        pos_out.extend([px, py, pz])
                        nrm_out.extend([fnx, fny, fnz])
                idx_out.extend([base, base + 1, base + 2, base, base + 2, base + 3])
                base += 4
                for _ in range(4):
                    all_joints.extend([joint_idx, 0, 0, 0])
                    all_weights.extend([1.0, 0.0, 0.0, 0.0])
        return pos_out, nrm_out, idx_out

    def _foot_shape(pos, forward, up, right, joint_idx):
        segs = 6
        flen = 0.035
        fwid = 0.025
        fht = 0.015
        pos_out = []; nrm_out = []; idx_out = []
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
            fm = math.sqrt(fnx*fnx + fny*fny + fnz*fnz)
            if fm > 1e-10:
                fnx /= fm; fny /= fm; fnz /= fm
            else:
                fnx, fny, fnz = r1x, r1y, r1z
            for r in ((c1, s1), (c2, s2)):
                cr, sr = r
                rw_b = fwid * 0.5
                rw_f = fwid * 0.4
                for t, rw in ((-flen, rw_b), (flen * 0.3, rw_f)):
                    px = pos[0] + t * forward[0] + cr * rw * right[0] + sr * fht * up[0]
                    py = pos[1] + t * forward[1] + cr * rw * right[1] + sr * fht * up[1]
                    pz = pos[2] + t * forward[2] + cr * rw * right[2] + sr * fht * up[2]
                    pos_out.extend([px, py, pz])
                    nrm_out.extend([fnx, fny, fnz])
            idx_out.extend([base, base + 1, base + 2, base, base + 2, base + 3])
            base += 4
            for _ in range(4):
                all_joints.extend([joint_idx, 0, 0, 0])
                all_weights.extend([1.0, 0.0, 0.0, 0.0])
        return pos_out, nrm_out, idx_out

    def _segments_for(bone: str) -> int:
        if bone in ("Hips", "Spine", "Chest"):
            return 8
        return 6

    def _radius_for(bone: str, child: str, base: float) -> float:
        if bone == "Hips":
            return base * 3.0
        if bone == "Spine":
            return base * 1.6
        if bone == "Chest":
            return base * 2.2
        if bone == "Neck":
            return base * 0.7
        if "Shoulder" in bone:
            return base * 0.9
        if "UpperArm" in bone:
            return base * 0.85
        if "LowerArm" in bone:
            return base * 0.75
        if "UpperLeg" in bone:
            return base * 0.9
        if "LowerLeg" in bone:
            return base * 0.8
        return base * 0.5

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

        if not child_list:
            if bone_name == "Head":
                parent_pos = rest_skeleton.get(parent_name) if parent_name else None
                if parent_pos:
                    dx = pos[0] - parent_pos[0]; dy = pos[1] - parent_pos[1]; dz = pos[2] - parent_pos[2]
                    r = max(math.sqrt(dx * dx + dy * dy + dz * dz) * 0.3, 0.04)
                else:
                    r = 0.05
                result = _sphere(pos, r * 1.1, joint_idx, 8, 4)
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
            else:
                result = _sphere(pos, 0.02, joint_idx, 6, 2)

            if result:
                p, n, idx = result
                base_vert = len(all_positions) // 3
                all_positions.extend(p)
                all_normals.extend(n)
                all_indices.extend(i + base_vert for i in idx)
            continue

        if parent_name is not None and parent_name in rest_skeleton:
            jr = max(joint_max_radius.get(bone_name, 0.012), 0.012)
            if jr > 0.01:
                jr_result = _sphere(pos, jr, joint_idx, 8, 2)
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
            radius = _radius_for(bone_name, child_name, base_r)

            segs = _segments_for(bone_name)
            result = _cylinder(pos, c, radius, joint_idx, segs)
            if result is None:
                continue
            pos_data, nrm_data, idx_data = result
            base_vert = len(all_positions) // 3
            all_positions.extend(pos_data)
            all_normals.extend(nrm_data)
            all_indices.extend(i + base_vert for i in idx_data)

    return all_positions, all_normals, all_joints, all_weights, all_indices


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
