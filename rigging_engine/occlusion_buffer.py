from __future__ import annotations
import numpy as np


def compute_vertex_visibility(
    positions: list[float] | np.ndarray,
    indices: list[int] | np.ndarray,
    resolution: int = 256,
) -> np.ndarray:
    """
    Determine which vertices are visible from the front camera view using
    a software Z-buffer. The camera is assumed to be at +Z looking along -Z.

    Args:
        positions: flat list/array of vertex positions [x0,y0,z0, x1,y1,z1, ...]
        indices:   flat list/array of triangle indices [i0,i1,i2, i0,i1,i2, ...]
        resolution: render target size (resolution x resolution)

    Returns:
        boolean array of shape (N,) where True means the vertex is visible
    """
    verts = np.asarray(positions, dtype=np.float32).reshape(-1, 3)
    faces = np.asarray(indices, dtype=np.int32).reshape(-1, 3)
    n_verts = len(verts)

    if n_verts == 0 or len(faces) == 0:
        return np.ones(n_verts, dtype=bool)

    w = resolution
    h = resolution

    sx = np.clip(((verts[:, 0] / 2.0 + 0.5) * (w - 1)).astype(np.int32), 0, w - 1)
    sy = np.clip(((0.5 - verts[:, 1] / 2.0) * (h - 1)).astype(np.int32), 0, h - 1)
    depth = verts[:, 2]

    z_buffer = np.full((h, w), -1e10, dtype=np.float32)

    for tri_idx in range(len(faces)):
        i0, i1, i2 = faces[tri_idx]
        x0, y0, z0 = float(sx[i0]), float(sy[i0]), float(depth[i0])
        x1, y1, z1 = float(sx[i1]), float(sy[i1]), float(depth[i1])
        x2, y2, z2 = float(sx[i2]), float(sy[i2]), float(depth[i2])

        min_x = max(0, int(np.floor(min(x0, x1, x2))))
        max_x = min(w - 1, int(np.ceil(max(x0, x1, x2))))
        min_y = max(0, int(np.floor(min(y0, y1, y2))))
        max_y = min(h - 1, int(np.ceil(max(y0, y1, y2))))

        if min_x > max_x or min_y > max_y:
            continue

        e0x = x1 - x0
        e0y = y1 - y0
        e1x = x2 - x0
        e1y = y2 - y0
        area = e0x * e1y - e0y * e1x
        if abs(area) < 1e-10:
            continue
        inv_area = 1.0 / area

        for py in range(min_y, max_y + 1):
            dy0 = py - y0
            for px in range(min_x, max_x + 1):
                dx0 = px - x0
                w0 = (e1y * dx0 - e1x * dy0) * inv_area
                w1 = (e0x * dy0 - e0y * dx0) * inv_area
                w2 = 1.0 - w0 - w1

                if w0 >= -1e-6 and w1 >= -1e-6 and w2 >= -1e-6:
                    z_interp = w0 * z0 + w1 * z1 + w2 * z2
                    if z_interp > z_buffer[py, px]:
                        z_buffer[py, px] = z_interp

    visible = np.ones(n_verts, dtype=bool)
    for i in range(n_verts):
        px = sx[i]
        py = sy[i]
        zb = z_buffer[py, px]
        if zb > -1e9:
            if depth[i] < zb - 1e-4:
                visible[i] = False

    return visible
