from __future__ import annotations
import io
from typing import Any
from pathlib import Path
import numpy as np
from scipy.ndimage import sobel


MATERIAL_PRESETS: dict[str, dict[str, Any]] = {
    "skin": {
        "baseColorFactor": [0.8, 0.7, 0.6, 1.0],
        "metallicFactor": 0.0,
        "roughnessFactor": 0.8,
    },
    "cloth": {
        "baseColorFactor": [0.5, 0.5, 0.5, 1.0],
        "metallicFactor": 0.0,
        "roughnessFactor": 0.9,
    },
    "hair": {
        "baseColorFactor": [0.1, 0.1, 0.1, 1.0],
        "metallicFactor": 0.0,
        "roughnessFactor": 0.9,
    },
    "leather": {
        "baseColorFactor": [0.3, 0.2, 0.15, 1.0],
        "metallicFactor": 0.0,
        "roughnessFactor": 0.7,
    },
    "metal": {
        "baseColorFactor": [0.7, 0.7, 0.8, 1.0],
        "metallicFactor": 0.9,
        "roughnessFactor": 0.2,
    },
    "accessory": {
        "baseColorFactor": [0.5, 0.5, 0.5, 1.0],
        "metallicFactor": 0.3,
        "roughnessFactor": 0.6,
    },
}


def generate_normal_map(
    source_image_path: str | Path,
    width: int = 512,
    height: int = 512,
    strength: float = 2.0,
) -> bytes:
    from PIL import Image
    img = Image.open(str(source_image_path)).convert("L").resize((width, height))
    arr = np.array(img, dtype=np.float32) / 255.0

    dx = sobel(arr, axis=1)
    dy = sobel(arr, axis=0)

    dx *= strength / 8.0
    dy *= strength / 8.0

    dz = np.sqrt(np.clip(1.0 - dx * dx - dy * dy, 0.0, 1.0))
    norm = np.sqrt(dx * dx + dy * dy + dz * dz)
    mask = norm > 1e-8
    dx[mask] /= norm[mask]
    dy[mask] /= norm[mask]
    dz[mask] /= norm[mask]

    r = (dx * 0.5 + 0.5) * 255
    g = (dy * 0.5 + 0.5) * 255
    b = dz * 255

    normal_img = np.stack([r, g, b], axis=-1).astype(np.uint8)
    result = Image.fromarray(normal_img, mode="RGB")
    buf = io.BytesIO()
    result.save(buf, format="PNG")
    return buf.getvalue()


def _estimate_metal_rough_from_dna(
    character_dna: dict,
) -> tuple[float, float]:
    metal_bias = 0.0
    rough_bias = 0.0
    acc = character_dna.get("accessories") or []
    clothing = character_dna.get("clothing") or {}
    body = character_dna.get("body") or {}

    for item in acc:
        typ = (item.get("type") or "").lower()
        if typ in ("glasses", "sunglasses", "goggles"):
            metal_bias = max(metal_bias, 0.3)
            rough_bias = min(rough_bias, -0.2)
        elif typ in ("belt", "buckle"):
            metal_bias = max(metal_bias, 0.5)
            rough_bias = min(rough_bias, -0.3)
        elif typ in ("boots", "shoes"):
            metal_bias = max(metal_bias, 0.2)
        elif typ in ("jewelry", "necklace", "ring", "bracelet", "watch"):
            metal_bias = max(metal_bias, 0.7)
            rough_bias = min(rough_bias, -0.4)
        elif typ in ("weapon", "sword", "shield"):
            metal_bias = max(metal_bias, 0.8)
            rough_bias = min(rough_bias, -0.5)
        elif typ in ("backpack", "bag"):
            rough_bias = max(rough_bias, 0.3)

    shirt = (clothing.get("shirt") or "").lower()
    if any(kw in shirt for kw in ("leather", "jacket", "vest")):
        rough_bias = max(rough_bias, 0.0)
    if any(kw in shirt for kw in ("armor", "plate", "chainmail", "scale")):
        metal_bias = max(metal_bias, 0.6)
        rough_bias = min(rough_bias, -0.2)

    build = (body.get("build") or "").lower()
    if build == "stocky":
        rough_bias = max(rough_bias, 0.1)

    style = (character_dna.get("style") or "").lower()
    if style in ("cartoon", "toon"):
        rough_bias = max(rough_bias, 0.2)
        metal_bias = max(metal_bias, 0.1)

    return metal_bias, rough_bias


def generate_metallic_roughness_map(
    source_image_path: str | Path,
    width: int = 512,
    height: int = 512,
    character_dna: dict | None = None,
    default_metalness: float = 0.0,
    default_roughness: float = 0.8,
) -> bytes:
    from PIL import Image
    img = Image.open(str(source_image_path)).convert("RGB").resize((width, height))
    arr = np.array(img, dtype=np.float32) / 255.0
    luminance = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    metal_bias = 0.0
    rough_bias = 0.0
    if character_dna:
        metal_bias, rough_bias = _estimate_metal_rough_from_dna(character_dna)

    mr = np.full((height, width, 3), 128, dtype=np.uint8)
    low_lum = luminance < 0.3
    mid_lum = (luminance >= 0.3) & (luminance < 0.6)
    high_lum = luminance >= 0.6

    mr[low_lum, 1] = np.clip(int(30 * (1.0 + metal_bias * 2)), 0, 255)
    mr[low_lum, 2] = np.clip(int(200 * (1.0 - rough_bias)), 0, 255)
    mr[mid_lum, 1] = np.clip(int(160 * (1.0 + metal_bias)), 0, 255)
    mr[mid_lum, 2] = np.clip(int(80 * (1.0 - rough_bias * 0.5)), 0, 255)
    mr[high_lum, 1] = np.clip(int(220 * (1.0 + metal_bias * 0.5)), 0, 255)
    mr[high_lum, 2] = np.clip(int(20 * (1.0 - rough_bias * 2)), 0, 255)

    result = Image.fromarray(mr, mode="RGB")
    buf = io.BytesIO()
    result.save(buf, format="PNG")
    return buf.getvalue()


def make_material(
    preset_name: str | None = None,
    base_color: list[float] | None = None,
    metallic: float = 0.0,
    roughness: float = 0.8,
    base_color_texture_idx: int | None = None,
    normal_texture_idx: int | None = None,
    metallic_roughness_texture_idx: int | None = None,
    emissive: float = 0.0,
    emissive_color: list[float] | None = None,
    emissive_texture_idx: int | None = None,
) -> dict[str, Any]:
    mat: dict[str, Any] = {
        "pbrMetallicRoughness": {
            "metallicFactor": metallic,
            "roughnessFactor": roughness,
        },
    }
    if preset_name and preset_name in MATERIAL_PRESETS:
        preset = MATERIAL_PRESETS[preset_name]
        mat["pbrMetallicRoughness"]["baseColorFactor"] = list(preset["baseColorFactor"])
        mat["pbrMetallicRoughness"]["metallicFactor"] = preset["metallicFactor"]
        mat["pbrMetallicRoughness"]["roughnessFactor"] = preset["roughnessFactor"]
    if base_color is not None:
        mat["pbrMetallicRoughness"]["baseColorFactor"] = list(base_color) + [1.0] if len(base_color) == 3 else list(base_color)
    if base_color_texture_idx is not None:
        mat["pbrMetallicRoughness"]["baseColorTexture"] = {"index": base_color_texture_idx, "texCoord": 0}
    if normal_texture_idx is not None:
        mat["normalTexture"] = {"index": normal_texture_idx, "texCoord": 0}
    if metallic_roughness_texture_idx is not None:
        mat["pbrMetallicRoughness"]["metallicRoughnessTexture"] = {"index": metallic_roughness_texture_idx, "texCoord": 0}
    if emissive and emissive > 0.0:
        col = emissive_color if emissive_color else [1.0, 1.0, 1.0]
        mat["emissiveFactor"] = [c * emissive for c in col]
        if emissive_texture_idx is not None:
            mat["emissiveTexture"] = {"index": emissive_texture_idx, "texCoord": 0}
    return mat


def embed_image_as_texture(
    image_data: bytes,
    mime_type: str,
    gltf: dict[str, Any],
    byte_buffer: bytearray,
    sampler_idx: int = 0,
) -> int:
    img_idx = len(gltf.get("images", []))
    bv_idx = len(gltf.get("bufferViews", []))
    byte_offset = len(byte_buffer)
    byte_buffer.extend(image_data)
    pad = (4 - len(image_data) % 4) % 4
    byte_buffer.extend(b"\x00" * pad)
    image_bv = {
        "buffer": 0,
        "byteOffset": byte_offset,
        "byteLength": len(image_data),
    }
    gltf.setdefault("bufferViews", []).append(image_bv)
    gltf.setdefault("images", []).append({"mimeType": mime_type, "bufferView": bv_idx})
    tex_idx = len(gltf.get("textures", []))
    gltf.setdefault("textures", []).append({"sampler": sampler_idx, "source": img_idx})
    gltf.setdefault("samplers", []).append({
        "magFilter": 9729,
        "minFilter": 9987,
        "wrapS": 10497,
        "wrapT": 10497,
    })
    return tex_idx


def render_diffuse_texture(
    source_image_path: str | Path,
    uv_coords: list[float],
    width: int = 256,
    height: int = 256,
) -> bytes:
    from PIL import Image
    src = Image.open(str(source_image_path)).convert("RGB")
    sw, sh = src.size
    dst = Image.new("RGB", (width, height), (128, 128, 128))
    spx = src.load()
    dpx = dst.load()
    n_uv = len(uv_coords) // 2
    for i in range(n_uv):
        u = uv_coords[i * 2]
        v = uv_coords[i * 2 + 1]
        px = int(u * (sw - 1))
        py = int((1.0 - v) * (sh - 1))
        px = max(0, min(sw - 1, px))
        py = max(0, min(sh - 1, py))
        dx = int(u * (width - 1))
        dy = int(v * (height - 1))
        dx = max(0, min(width - 1, dx))
        dy = max(0, min(height - 1, dy))
        dpx[dx, dy] = spx[px, py]
    buf = io.BytesIO()
    dst.save(buf, format="PNG")
    return buf.getvalue()
