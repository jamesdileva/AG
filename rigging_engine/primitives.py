from __future__ import annotations
import math
from typing import Any


def sphere(
    center: tuple[float, float, float],
    radius: float,
    joint_idx: int,
    segments: int = 8,
    rings: int = 4,
) -> tuple[list[float], list[float], list[int], list[int], list[float]]:
    """UV-sphere primitive that also emits per-vertex skinning (joint + unit
    weight) so the result deforms with the bound bone. Returns the 5-tuple
    ``(positions, normals, indices, joints, weights)`` used across the
    character-creator mesh builders."""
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


def ellipsoid(
    center: tuple[float, float, float],
    rx: float,
    ry: float,
    rz: float,
    joint_idx: int,
    segments: int = 8,
    rings: int = 4,
) -> tuple[list[float], list[float], list[int], list[int], list[float]]:
    """Ellipsoid primitive (sphere scaled per-axis) with per-vertex skinning.
    Returns ``(positions, normals, indices, joints, weights)``."""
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


def capsule(
    p: tuple[float, float, float],
    c: tuple[float, float, float],
    radius: float,
    joint_idx: int,
    segments: int = 8,
) -> tuple[list[float], list[float], list[int], list[int], list[float]]:
    """Capsule (cylinder + hemispherical caps) with per-vertex skinning.
    Returns ``(positions, normals, indices, joints, weights)``."""
    pos, nrm, idx = _cylinder(p, c, radius, joint_idx, segments)
    sp, sn, si, sj, sw = sphere(p, radius, joint_idx, segments, 2)
    pos.extend(sp); nrm.extend(sn); joints.extend(sj); weights.extend(sw)
    idx.extend(i + (len(pos) // 3 - len(sp) // 3) for i in si)
    sc, scn, sci, scj, scw = sphere(c, radius, joint_idx, segments, 2)
    pos.extend(sc); nrm.extend(scn); joints.extend(scj); weights.extend(scw)
    idx.extend(i + (len(pos) // 3 - len(sc) // 3) for i in sci)
    return pos, nrm, idx, joints, weights


def _cylinder(
    p: tuple[float, float, float],
    c: tuple[float, float, float],
    radius: float,
    joint_idx: int,
    segments: int = 8,
) -> tuple[list[float], list[float], list[int]]:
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
    idx_out: list[int] = []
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
    return pos_out, nrm_out, idx_out
