from __future__ import annotations
import math
from typing import Any
from pathlib import Path

import numpy as np

CAMERA_DIRECTION = np.array([0.0, 0.0, -1.0])
BACK_NORMAL_THRESHOLD = -0.05


def compute_vertex_colors(
    positions: list[float],
    source_image_path: str | Path | None = None,
    default_color: tuple[float, float, float] = (0.7, 0.7, 0.7),
    normals: list[float] | None = None,
    character_dna: dict | None = None,
    indices: list[int] | None = None,
) -> list[float]:
    nv = len(positions) // 3
    if nv == 0:
        return []

    if source_image_path:
        img_data = _load_image(str(source_image_path))
    else:
        img_data = None

    if img_data:
        back_colors = _synthesize_back_palette(img_data, character_dna)
    else:
        back_colors = {"default": list(default_color)}

    normals_arr = (
        np.array(normals, dtype=float).reshape(-1, 3)
        if normals and len(normals) == nv * 3
        else None
    )

    pos_arr = np.array(positions, dtype=float).reshape(-1, 3)

    occluded_mask: np.ndarray | None = None
    if indices is not None and len(indices) >= 3 and img_data is not None:
        from .occlusion_buffer import compute_vertex_visibility
        vis = compute_vertex_visibility(positions, indices)
        occluded_mask = ~vis

    colors: list[float] = []
    for i in range(nv):
        is_occluded = occluded_mask is not None and occluded_mask[i]

        if normals_arr is not None and img_data is not None:
            n = normals_arr[i]
            facing = np.dot(n, CAMERA_DIRECTION)
            if facing < BACK_NORMAL_THRESHOLD or is_occluded:
                back_color = _pick_back_color(pos_arr[i], back_colors, character_dna)
                if facing > -0.5 and img_data is not None:
                    x, y, z = pos_arr[i]
                    u = x / 2.0 + 0.5
                    v = 0.5 - y / 2.0
                    u = max(0.0, min(1.0, u))
                    v = max(0.0, min(1.0, v))
                    w, h, pixels = img_data
                    px = int(u * (w - 1))
                    py = int(v * (h - 1))
                    idx = (py * w + px) * 3
                    blend = (-facing - 0.5) / 0.5
                    blend = max(0.0, min(1.0, blend))
                    fc = [pixels[idx] / 255.0, pixels[idx + 1] / 255.0, pixels[idx + 2] / 255.0]
                    back_color = [
                        fc[c] * (1.0 - blend) + back_color[c] * blend for c in range(3)
                    ]
                colors.extend(back_color)
                continue

        if img_data is not None:
            x, y, z = pos_arr[i]
            u = x / 2.0 + 0.5
            v = 0.5 - y / 2.0
            u = max(0.0, min(1.0, u))
            v = max(0.0, min(1.0, v))
            w, h, pixels = img_data
            px = int(u * (w - 1))
            py = int(v * (h - 1))
            idx = (py * w + px) * 3
            r = pixels[idx] / 255.0
            g = pixels[idx + 1] / 255.0
            b = pixels[idx + 2] / 255.0
            colors.extend([r, g, b])
        else:
            colors.extend(list(default_color))

    return colors


def _pick_back_color(
    position: np.ndarray,
    back_colors: dict[str, list[float]],
    character_dna: dict | None = None,
) -> list[float]:
    y = position[1]
    if y > 0.3 and "hair" in back_colors:
        return back_colors["hair"]
    if y > 0.0 and "shirt" in back_colors:
        return back_colors["shirt"]
    if y <= 0.0 and "pants" in back_colors:
        return back_colors["pants"]
    return back_colors.get("default", [0.5, 0.5, 0.5])


def _synthesize_back_palette(
    img_data: tuple[int, int, list[int]],
    character_dna: dict | None = None,
) -> dict[str, list[float]]:
    palette: dict[str, list[float]] = {
        "default": _average_image_color(img_data),
    }
    if not character_dna:
        return palette

    skin = character_dna.get("skin_color")
    if skin:
        palette["default"] = _hex_to_rgb(skin)

    clothing = character_dna.get("clothing", {})
    shirt = clothing.get("shirt_color") or clothing.get("primary_color")
    if shirt:
        palette["shirt"] = _hex_to_rgb(shirt)

    pants = clothing.get("pants_color")
    if pants:
        palette["pants"] = _hex_to_rgb(pants)

    hair = character_dna.get("hair", {})
    hair_color = hair.get("color")
    if hair_color:
        palette["hair"] = _hex_to_rgb(hair_color)
    elif "shirt" in palette:
        palette["hair"] = palette["shirt"]

    shoes = clothing.get("shoes_color")
    if shoes:
        palette["shoes"] = _hex_to_rgb(shoes)

    return palette


def _hex_to_rgb(hex_str: str) -> list[float]:
    h = hex_str.lstrip("#")
    if len(h) != 6:
        return [0.5, 0.5, 0.5]
    try:
        r = int(h[0:2], 16) / 255.0
        g = int(h[2:4], 16) / 255.0
        b = int(h[4:6], 16) / 255.0
        return [r, g, b]
    except ValueError:
        return [0.5, 0.5, 0.5]


def _average_image_color(img_data: tuple[int, int, list[int]]) -> list[float]:
    w, h, pixels = img_data
    total = len(pixels) // 3
    if total == 0:
        return [0.5, 0.5, 0.5]
    r_sum = sum(pixels[i * 3] for i in range(total))
    g_sum = sum(pixels[i * 3 + 1] for i in range(total))
    b_sum = sum(pixels[i * 3 + 2] for i in range(total))
    return [
        r_sum / total / 255.0,
        g_sum / total / 255.0,
        b_sum / total / 255.0,
    ]


def _load_image(path: str) -> tuple[int, int, list[int]]:
    try:
        from PIL import Image
    except ImportError:
        return _load_image_fallback(path)

    img = Image.open(path).convert("RGB")
    w, h = img.size
    pixels = list(img.tobytes())
    return w, h, pixels


def _load_image_fallback(path: str) -> tuple[int, int, list[int]]:
    w, h = 64, 64
    pixels = [200] * (w * h * 3)
    return w, h, pixels


def generate_uv_coordinates(
    positions: list[float],
    normals: list[float] | None = None,
    joints: list[int] | None = None,
    weights: list[float] | None = None,
) -> list[float]:
    from .uv_unwrapper import unwrap_mesh

    return unwrap_mesh(
        positions=positions,
        normals=normals,
        joints=joints,
        weights=weights,
    )


def generate_texture_map(
    positions: list[float],
    normals: list[float] | None = None,
    source_image_path: str | Path | None = None,
    uvs: list[float] | None = None,
    resolution: int = 2048,
    character_dna: dict | None = None,
) -> bytes | None:
    if not source_image_path:
        return None
    try:
        from PIL import Image
    except ImportError:
        return None

    nv = len(positions) // 3
    if nv == 0:
        return None

    if uvs is None or len(uvs) != nv * 2:
        uvs = generate_uv_coordinates(positions, normals)

    src = Image.open(str(source_image_path)).convert("RGB")
    src_w, src_h = src.size
    src_pixels = np.array(src, dtype=np.uint8)

    tex = Image.new("RGB", (resolution, resolution), (128, 128, 128))
    tex_pixels = np.array(tex, dtype=np.uint8)

    for i in range(nv):
        u = uvs[i * 2]
        v = uvs[i * 2 + 1]
        tx = int(u * (resolution - 1))
        ty = int((1.0 - v) * (resolution - 1))
        tx = max(0, min(resolution - 1, tx))
        ty = max(0, min(resolution - 1, ty))

        sx = int(u * (src_w - 1))
        sy = int(v * (src_h - 1))
        sx = max(0, min(src_w - 1, sx))
        sy = max(0, min(src_h - 1, sy))

        tex_pixels[ty, tx] = src_pixels[sy, sx]

    return Image.fromarray(tex_pixels).tobytes()


# ---------------------------------------------------------------------------
# Procedural texture bake (no source image required).
# Generates a base albedo + normal map from the merged mesh's vertex colors /
# normals so a procedural character ships a texturable OBJ+ZIP (for Unity /
# Mixamo) in addition to its per-vertex colors. The viewer keeps using the
# vertex colors; these textures are a bonus for external tools.
# ---------------------------------------------------------------------------

def spherical_uvs(vertices: list[float]) -> list[float]:
    """Cheap, dependency-free spherical UV unwrap around the mesh centroid."""
    nv = len(vertices) // 3
    if nv == 0:
        return []
    cx = sum(vertices[i * 3] for i in range(nv)) / nv
    cy = sum(vertices[i * 3 + 1] for i in range(nv)) / nv
    cz = sum(vertices[i * 3 + 2] for i in range(nv)) / nv
    uvs: list[float] = []
    for i in range(nv):
        x = vertices[i * 3] - cx
        y = vertices[i * 3 + 1] - cy
        z = vertices[i * 3 + 2] - cz
        r = math.sqrt(x * x + y * y + z * z)
        if r < 1e-8:
            uvs.extend([0.5, 0.5])
            continue
        u = 0.5 + (math.atan2(z, x) / (2 * math.pi))
        v = 0.5 + (math.asin(max(-1.0, min(1.0, y / r)) / math.pi))
        uvs.extend([u, v])
    return uvs


def _png_bytes(pixels: "np.ndarray") -> bytes:
    """Minimal dependency-light PNG encoder (RGB), fully vectorized."""
    pixels = np.asarray(pixels, dtype=np.float64)
    height, width = pixels.shape[0], pixels.shape[1]
    rgb = np.clip(pixels, 0, 255).astype(np.uint8)
    # Prepend a filter-type byte (0 = none) to each scanline, then flatten.
    raw = np.zeros((height, width * 3 + 1), dtype=np.uint8)
    raw[:, 1:] = rgb.reshape(height, width * 3)
    import zlib
    import struct

    def _chunk(tag: bytes, data: bytes) -> bytes:
        c = struct.pack(">I", len(data)) + tag + data
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return c + struct.pack(">I", crc)

    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw.tobytes()), 6)
    return sig + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _hash2(ix: int, iy: int, seed: int = 0) -> float:
    """Deterministic 2D value-noise hash → [0, 1)."""
    h = (ix * 374761393 + iy * 668265263 + seed * 2147483647) & 0x7FFFFFFF
    h = (h ^ (h >> 13)) * 1274126177
    h = (h ^ (h >> 16)) & 0x7FFFFFFF
    return h / 0x7FFFFFFF


def _hash2_arr(ix: np.ndarray, iy: np.ndarray, seed: int = 0) -> np.ndarray:
    """Vectorized :func:`_hash2` over integer arrays → float in [0, 1)."""
    h = (ix.astype(np.int64) * 374761393 + iy.astype(np.int64) * 668265263
         + np.int64(seed) * 2147483647) & 0x7FFFFFFF
    h = (h ^ (h >> 13)) * 1274126177
    h = (h ^ (h >> 16)) & 0x7FFFFFFF
    return (h / 0x7FFFFFFF).astype(np.float64)


def _value_noise(x: float, y: float, seed: int = 0) -> float:
    """Smooth bilinear-interpolated value noise in [0, 1]."""
    ix, iy = int(math.floor(x)), int(math.floor(y))
    fx, fy = x - ix, y - iy
    u = fx * fx * (3.0 - 2.0 * fx)
    v = fy * fy * (3.0 - 2.0 * fy)
    a = _hash2(ix, iy, seed)
    b = _hash2(ix + 1, iy, seed)
    c = _hash2(ix, iy + 1, seed)
    d = _hash2(ix + 1, iy + 1, seed)
    top = a + (b - a) * u
    bot = c + (d - c) * u
    return top + (bot - top) * v


def _value_noise_arr(x: np.ndarray, y: np.ndarray, seed: int = 0) -> np.ndarray:
    """Vectorized :func:`_value_noise` over float coordinate arrays."""
    ix = np.floor(x).astype(np.int64)
    iy = np.floor(y).astype(np.int64)
    fx = x - ix
    fy = y - iy
    u = fx * fx * (3.0 - 2.0 * fx)
    v = fy * fy * (3.0 - 2.0 * fy)
    a = _hash2_arr(ix, iy, seed)
    b = _hash2_arr(ix + 1, iy, seed)
    c = _hash2_arr(ix, iy + 1, seed)
    dz = _hash2_arr(ix + 1, iy + 1, seed)
    top = a + (b - a) * u
    bot = c + (dz - c) * u
    return top + (bot - top) * v


def _fbm(x: float, y: float, octaves: int = 4, seed: int = 0) -> float:
    """Fractal Brownian motion (sum of value-noise octaves) in [0, 1]."""
    amp = 0.5
    freq = 1.0
    total = 0.0
    norm = 0.0
    for o in range(octaves):
        total += amp * _value_noise(x * freq, y * freq, seed + o * 17)
        norm += amp
        amp *= 0.5
        freq *= 2.0
    return total / norm if norm > 0 else 0.0


def _fbm_arr(x: np.ndarray, y: np.ndarray, octaves: int = 4, seed: int = 0) -> np.ndarray:
    """Vectorized :func:`_fbm` over float coordinate arrays."""
    amp = 0.5
    freq = 1.0
    total = np.zeros_like(x, dtype=np.float64)
    norm = 0.0
    for o in range(octaves):
        total += amp * _value_noise_arr(x * freq, y * freq, seed + o * 17)
        norm += amp
        amp *= 0.5
        freq *= 2.0
    return total / norm if norm > 0 else total


def _dilate_atlas(buf: np.ndarray, written: np.ndarray, passes: int) -> tuple[np.ndarray, np.ndarray]:
    """Bleed written texel values into neighbouring empty texels so bilinear
    sampling across UV-island borders never picks up the (gray) background.

    *buf* is HxWx(C) (or HxW); *written* is a HxW bool mask of texels that
    actually received a value. Runs *passes* 4-neighbour dilations. Returns the
    dilated buffer + the grown mask. Vectorized (no per-texel Python loop)."""
    if passes <= 0 or written.all():
        return buf, written
    buf = buf.copy()
    mask = written.copy()
    single = buf.ndim == 2
    if single:
        buf = buf[..., None]
    for _ in range(passes):
        if mask.all():
            break
        empty = ~mask
        acc = np.zeros_like(buf)
        cnt = np.zeros(mask.shape, dtype=np.float64)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            shifted = np.roll(buf, (dy, dx), axis=(0, 1))
            smask = np.roll(mask, (dy, dx), axis=(0, 1))
            acc += shifted * smask[..., None]
            cnt += smask
        fill = empty & (cnt > 0)
        cnt_safe = np.where(cnt > 0, cnt, 1.0)
        buf[fill] = (acc / cnt_safe[..., None])[fill]
        mask = mask | fill
    if single:
        buf = buf[..., 0]
    return buf, mask


def bake_albedo(
    vertices: list[float],
    uvs: list[float],
    vertex_colors: list[float] | None = None,
    size: int = 1024,
    detail_strength: float = 0.5,
    fabric_roughness: float = 0.3,
    positions: list[float] | None = None,
) -> bytes:
    """Rasterize per-vertex colors into an albedo texture (RGB PNG bytes),
    with a warm/cool skin gradient, low-frequency blotch variation and sparse
    freckles for a skin-like rather than flat look. Vectorized."""
    nv = len(vertices) // 3
    if nv == 0 or len(uvs) < nv * 2:
        return b""
    default = np.array([0.7, 0.7, 0.7]) * 255.0
    buf = np.zeros((size, size, 3), dtype=np.float64)
    buf[:, :] = default
    base_buf = buf.copy()

    if vertex_colors and len(vertex_colors) >= nv * 3:
        vc = np.array(vertex_colors[:nv * 3], dtype=np.float64).reshape(-1, 3) * 255.0
    else:
        vc = np.tile(default, (nv, 1))

    uvs_arr = np.array(uvs[:nv * 2], dtype=np.float64).reshape(-1, 2)
    px = np.clip((uvs_arr[:, 0] * (size - 1)).round().astype(int), 0, size - 1)
    py = np.clip(((1.0 - uvs_arr[:, 1]) * (size - 1)).round().astype(int), 0, size - 1)

    # Splat each vertex color into a small neighborhood. Vectorized via a
    # scatter over an expanded index grid.
    splat = max(1, size // 256)
    offs = np.arange(-splat, splat + 1)
    xs = (px[:, None] + offs[None, :]).ravel()
    ys = (py[:, None] + offs[None, :]).ravel()
    xs = np.clip(xs, 0, size - 1)
    ys = np.clip(ys, 0, size - 1)
    rep_colors = np.repeat(vc, offs.size, axis=0)
    base_buf[ys, xs] = rep_colors
    # Track which texels actually received a splat so we can dilate the island
    # colours into the empty gutters between UV islands. Without this, bilinear
    # sampling across an island border bleeds in the (gray) background and
    # produces a visible seam line down the inner leg / around the foot.
    written = np.zeros((size, size), dtype=bool)
    written[ys, xs] = True

    # Skin-tone shading driven by vertical position: chest/torso a touch
    # lighter & warmer, limbs slightly cooler, plus a subtle warm/cool split.
    # (Positions are in mesh space; normalize by the body's vertical extent.)
    tint = np.ones((size, size, 3), dtype=np.float64)
    if positions and len(positions) >= nv * 3:
        pos = np.array(positions[:nv * 3], dtype=np.float64).reshape(-1, 3)
        ys_n = pos[:, 1]
        lo, hi = ys_n.min(), ys_n.max()
        span = max(1e-3, hi - lo)
        # Per-vertex warm/cool factor (-1 cool .. +1 warm), passed to texels.
        warm = ((ys_n - lo) / span - 0.45) * 2.0  # chest/torso > 0, feet < 0
        # Splat warm factor like color.
        warm_img = np.zeros((size, size), dtype=np.float64)
        warm_img[ys, xs] = np.repeat(warm, offs.size)
        # Dilate the warm factor across island gutters so the tint matches the
        # dilated colour rather than snapping to 0 (cool) at borders.
        warm_img, _ = _dilate_atlas(warm_img, written, passes=max(8, size // 64))
        # Warm = more red/green, less blue; cool = more blue. Game-stylized.
        tint[..., 0] = 1.0 + 0.06 * warm_img * detail_strength
        tint[..., 1] = 1.0 + 0.02 * warm_img * detail_strength
        tint[..., 2] = 1.0 - 0.05 * warm_img * detail_strength

    # Bleed the splatted vertex colours outward into the empty gutter texels.
    base_buf, _ = _dilate_atlas(base_buf, written, passes=max(8, size // 64))

    # Continuous variation over the whole texture (vectorized fbm).
    gx, gy = np.meshgrid(np.arange(size), np.arange(size), indexing="xy")
    u = gx / size
    v = gy / size
    freq = 8.0
    n = _fbm_arr(u * freq, v * freq, 4, 7)
    shade = 1.0 + (n - 0.5) * 0.18 * detail_strength
    # Sparse freckles — driven by 3D position (not UV) so they are continuous
    # across UV-island borders instead of restarting as "spots/lines" at every
    # seam. The per-texel UV is mapped back to a mesh position via the written
    # mask; where no vertex maps (gutter), freckles are zeroed by the dilation.
    freckle = np.zeros((size, size), dtype=np.float64)
    if positions and len(positions) >= nv * 3:
        pos = np.array(positions[:nv * 3], dtype=np.float64).reshape(-1, 3)
        # Map each written texel to a mesh position, then sample 3D noise there.
        sx, sy = np.where(written)
        if len(sx):
            # Recover the vertex whose splat set this texel (nearest by u,v).
            tx = sx / (size - 1.0)
            ty = 1.0 - sy / (size - 1.0)
            tuv = np.column_stack([tx, ty])
            vuv = uvs_arr
            nn = np.clip(((vuv[:, 0] * (size - 1)).round().astype(int)), 0, size - 1)
            mm = np.clip(((1.0 - vuv[:, 1]) * (size - 1)).round().astype(int), 0, size - 1)
            from scipy.spatial import cKDTree
            tree = cKDTree(np.column_stack([mm, nn]))
            d, ii = tree.query(np.column_stack([sy, sx]))
            pp = pos[ii]
            f3 = _fbm_arr(pp[:, 0] * 18.0 + 3.1, pp[:, 1] * 18.0 + 7.7, 2, 31) * 0.6 + \
                 _fbm_arr(pp[:, 2] * 18.0 + 11.3, pp[:, 0] * 18.0, 2, 53) * 0.4
            freckle[sx, sy] = np.clip((f3 - 0.82) / 0.18, 0.0, 1.0) * detail_strength
    buf[..., 0] = base_buf[..., 0] * shade * tint[..., 0] - 40.0 * freckle
    buf[..., 1] = base_buf[..., 1] * shade * tint[..., 1] - 25.0 * freckle
    buf[..., 2] = base_buf[..., 2] * shade * tint[..., 2] - 20.0 * freckle
    buf = np.clip(buf, 0, 255)
    return _png_bytes(buf)


def bake_normal_map(
    vertices: list[float],
    normals: list[float],
    uvs: list[float],
    size: int = 1024,
) -> bytes:
    """Encode object-space normals into an RGB normal map (PNG bytes).
    Vectorized (no per-texel Python loop)."""
    nv = len(vertices) // 3
    if nv == 0 or len(uvs) < nv * 2 or len(normals) < nv * 3:
        return b""
    buf = np.zeros((size, size, 3), dtype=np.float64)
    buf[:, :] = (128, 128, 255)
    nrm = np.array(normals[:nv * 3], dtype=np.float64).reshape(-1, 3)
    nm = np.linalg.norm(nrm, axis=1, keepdims=True)
    nm[nm < 1e-8] = 1.0
    nrm = nrm / nm
    enc = (nrm * 0.5 + 0.5) * 255.0

    uvs_arr = np.array(uvs[:nv * 2], dtype=np.float64).reshape(-1, 2)
    px = np.clip((uvs_arr[:, 0] * (size - 1)).round().astype(int), 0, size - 1)
    py = np.clip(((1.0 - uvs_arr[:, 1]) * (size - 1)).round().astype(int), 0, size - 1)

    splat = max(1, size // 256)
    offs = np.arange(-splat, splat + 1)
    xs = np.clip((px[:, None] + offs[None, :]).ravel(), 0, size - 1)
    ys = np.clip((py[:, None] + offs[None, :]).ravel(), 0, size - 1)
    rep = np.repeat(enc, offs.size, axis=0)
    buf[ys, xs] = rep
    # Dilate the encoded normals into the empty gutter texels so sampling across
    # UV-island borders does not blend in the flat default normal (which reads
    # as a lighting seam down the inner leg / around the foot).
    written = np.zeros((size, size), dtype=bool)
    written[ys, xs] = True
    buf, _ = _dilate_atlas(buf, written, passes=max(8, size // 64))
    return _png_bytes(buf)


def bake_detail_normal(
    vertices: list[float],
    normals: list[float],
    uvs: list[float],
    size: int = 1024,
    detail_strength: float = 0.5,
    fabric_roughness: float = 0.3,
) -> bytes:
    """Synthesize a tangent-space detail normal map (RGB PNG).

    Combines a low-frequency organic relief (skin pores / muscle undulation)
    derived from fbm gradients with a high-frequency weave component for
    fabric. Output is a standard tangent-space normal map (mostly
    (128, 128, 255) with perturbation). The strength of each component is
    controlled by ``detail_strength`` (organic) and ``fabric_roughness``
    (weave). Even at strength 0 this yields a neutral flat normal so the
    existing geometry normals are preserved by the material pipeline.
    """
    nv = len(vertices) // 3
    if nv == 0 or len(uvs) < nv * 2:
        return b""
    buf = np.zeros((size, size, 3), dtype=np.float64)
    buf[:, :] = (128, 128, 255)
    organic = max(0.0, min(1.0, detail_strength))
    weave = max(0.0, min(1.0, fabric_roughness))
    if organic <= 0.0 and weave <= 0.0:
        return _png_bytes(buf)
    # Normal map perturbation: sample a height field h(u,v) and take its
    # gradient as the tangent-space normal tilt (vectorized over the grid).
    gx, gy = np.meshgrid(np.arange(size), np.arange(size), indexing="xy")
    u = gx / size
    v = gy / size
    e = 1.0 / size
    h0 = _fbm_arr(u * 24.0, v * 24.0, 5, 13)
    hx = _fbm_arr((u + e) * 24.0, v * 24.0, 5, 13)
    hy = _fbm_arr(u * 24.0, (v + e) * 24.0, 5, 13)
    ddx = (hx - h0) * organic * 2.5
    ddy = (hy - h0) * organic * 2.5
    if weave > 0.0:
        wx = np.sin(u * size * 0.5) * np.sin(v * size * 0.13)
        wy = np.sin(v * size * 0.5) * np.sin(u * size * 0.13)
        ddx += wx * weave * 0.6
        ddy += wy * weave * 0.6
    nx = -ddx
    ny = -ddy
    nz = np.ones_like(nx)
    nm = np.sqrt(nx * nx + ny * ny + nz * nz)
    buf[..., 0] = (nx / nm * 0.5 + 0.5) * 255.0
    buf[..., 1] = (ny / nm * 0.5 + 0.5) * 255.0
    buf[..., 2] = (nz / nm * 0.5 + 0.5) * 255.0
    return _png_bytes(buf)


def bake_orm_map(
    vertices: list[float],
    uvs: list[float],
    size: int = 1024,
    metallic: float = 0.0,
    roughness: float = 0.6,
    occlusion: float = 1.0,
) -> bytes:
    """Generate an ORM (occlusion/roughness/metalness) packed texture as PNG.

    R=occlusion, G=roughness, B=metalness. Fully procedural — no per-vertex
    normals or material IDs needed since the same values apply per material
    slot.
    """
    nv = len(vertices) // 3
    if nv == 0 or len(uvs) < nv * 2:
        return b""
    buf = np.zeros((size, size, 3), dtype=np.float64)
    r_val = max(0, min(255, occlusion * 255))
    g_val = max(0, min(255, roughness * 255))
    b_val = max(0, min(255, metallic * 255))
    buf[:, :] = (r_val, g_val, b_val)
    # Add subtle per-texel noise so the ORM isn't flat (vectorized).
    gx, gy = np.meshgrid(np.arange(size), np.arange(size), indexing="xy")
    n = _fbm_arr(gx / size * 16.0, gy / size * 16.0, 3, 41)
    buf[..., 0] = np.clip(r_val + (n - 0.5) * 30, 0, 255)
    buf[..., 1] = np.clip(g_val + (n - 0.5) * 20, 0, 255)
    buf[..., 2] = np.clip(b_val + (n - 0.5) * 10, 0, 255)
    return _png_bytes(buf)


def generate_per_material_textures(
    parts: list[dict[str, Any]],
    size: int = 1024,
    detail_strength: float = 0.5,
    fabric_roughness: float = 0.3,
) -> dict[str, dict[str, Any]]:
    """Produce one texture set (albedo/normal/ORM) per distinct material slot.

    ``parts`` is a list of dicts each containing at minimum:
        material: str   — slot name ("skin", "cloth", "eye", "hair", ...)
        positions, normals, uvs, colors (per-vertex)
    Returns a mapping ``slot_name → {"albedo": PNG, "normal": PNG, "orm": PNG}``.
    """
    from .uv_unwrapper import unwrap_mesh

    # Group parts by material slot
    groups: dict[str, list[dict[str, Any]]] = {}
    for p in parts:
        slot = p.get("material") or p.get("name") or "Body"
        groups.setdefault(slot, []).append(p)

    result: dict[str, dict[str, Any]] = {}
    for slot, slot_parts in groups.items():
        # Merge geometry for this slot
        m_pos: list[float] = []
        m_nrm: list[float] = []
        m_col: list[float] = []
        m_uvs: list[float] | None = None
        for p in slot_parts:
            pos = p.get("positions", [])
            nrm = p.get("normals", [])
            col = p.get("colors") or p.get("color") or [0.7, 0.7, 0.7]
            nv = len(pos) // 3
            offset = len(m_pos) // 3
            m_pos.extend(pos)
            m_nrm.extend(nrm)
            m_col.extend(col * nv if isinstance(col, list) and len(col) == 3 else col)
            # UVs are either already in the part or we compute them
            part_uvs = p.get("uvs")
            if part_uvs and len(part_uvs) >= nv * 2:
                if m_uvs is None:
                    m_uvs = list(part_uvs)
                else:
                    m_uvs.extend(part_uvs)

        if not m_pos or len(m_pos) // 3 < 3:
            continue

        # Compute UVs if not provided
        if m_uvs is None or len(m_uvs) < (len(m_pos) // 3) * 2:
            m_uvs = unwrap_mesh(m_pos, normals=m_nrm, angle_seams=True)

        tex_set: dict[str, Any] = {}
        try:
            albedo = bake_albedo(m_pos, m_uvs, m_col, size,
                                 detail_strength=detail_strength,
                                 fabric_roughness=fabric_roughness)
            if albedo:
                tex_set["albedo"] = albedo
        except Exception:
            pass

        try:
            normal = bake_detail_normal(m_pos, m_nrm, m_uvs, size,
                                        detail_strength=detail_strength,
                                        fabric_roughness=fabric_roughness)
            if normal:
                tex_set["normal"] = normal
        except Exception:
            pass

        # ORM defaults vary by material slot
        mtl_roughness = fabric_roughness
        mtl_metallic = 0.0
        mtl_occlusion = 1.0
        if slot in ("skin", "eye"):
            mtl_roughness = 0.4
            mtl_metallic = 0.0
        elif slot in ("cloth", "hair"):
            mtl_roughness = 0.7
            mtl_metallic = 0.0
        elif slot == "accessory":
            mtl_roughness = 0.3
            mtl_metallic = 0.5

        try:
            orm = bake_orm_map(m_pos, m_uvs, size,
                               metallic=mtl_metallic,
                               roughness=mtl_roughness,
                               occlusion=mtl_occlusion)
            if orm:
                tex_set["orm"] = orm
        except Exception:
            pass

        result[slot] = tex_set

    return result


def generate_procedural_textures(
    vertices: list[float],
    normals: list[float],
    vertex_colors: list[float] | None = None,
    size: int = 1024,
    detail_strength: float = 0.5,
    fabric_roughness: float = 0.3,
    uvs: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Build albedo + normal textures for a procedural mesh.

    Returns a list compatible with ``obj_exporter.export_obj_zip``'s
    ``textures`` argument (``{"kind", "data", "mimeType"}`` dicts).

    Beyond a flat vertex-color bake, this synthesizes a *detail* normal map
    (high-frequency organic relief) and albedo variation (blotches / freckles)
    so the surface reads as skin/fabric rather than flat plastic. Intensity is
    controlled by ``detail_strength`` (relief amount) and ``fabric_roughness``
    (high-frequency weave component). Both default to mild values so a plain
    build still looks natural.

    If ``uvs`` are supplied (a proper per-bone unwrap) they are used directly;
    otherwise a spherical fallback is computed.
    """
    if uvs is None:
        uvs = spherical_uvs(vertices)
    if not uvs:
        return []
    textures: list[dict[str, Any]] = []
    try:
        albedo = bake_albedo(vertices, uvs, vertex_colors, size,
                              detail_strength=detail_strength,
                              fabric_roughness=fabric_roughness,
                              positions=vertices)
        if albedo:
            textures.append({"kind": "albedo", "data": albedo, "mimeType": "image/png"})
    except Exception:
        pass
    try:
        normal = bake_detail_normal(vertices, normals, uvs, size,
                                    detail_strength=detail_strength,
                                    fabric_roughness=fabric_roughness)
        if normal:
            textures.append({"kind": "normal", "data": normal, "mimeType": "image/png"})
    except Exception:
        pass
    return textures


def bake_material_textures(
    parts: list[dict[str, Any]],
    material_specs: list[dict[str, Any]],
    output_dir: str | None = None,
    size: int = 1024,
    detail_strength: float = 0.5,
    fabric_roughness: float = 0.3,
) -> list[dict[str, Any]]:
    """Bake per-material albedo/normal/ORM PNGs and attach paths to specs.

    Returns the augmented specs list. Texture PNGs are written to
    ``output_dir/<slot>_albedo.png`` (etc.). If ``output_dir`` is None,
    the path is a temp-file path (caller must keep the temp dir alive).
    """
    import os
    import tempfile

    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="proc_tex_")

    tex_data = generate_per_material_textures(
        parts, size=size,
        detail_strength=detail_strength,
        fabric_roughness=fabric_roughness,
    )

    for spec in material_specs:
        name = spec["name"]
        slot = name.replace("Mat", "")
        tex_info = tex_data.get(slot, {})
        if not tex_info:
            continue
        tex_map: dict[str, str] = {}
        for kind, data in tex_info.items():
            fn = os.path.join(output_dir, f"{slot}_{kind}.png")
            with open(fn, "wb") as f:
                f.write(data)
            tex_map[kind] = fn
        if tex_map:
            spec["textures"] = tex_map

    return material_specs
