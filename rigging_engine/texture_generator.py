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
