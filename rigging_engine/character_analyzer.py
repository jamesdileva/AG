from __future__ import annotations
import copy
import json
import math
from typing import Any
from pathlib import Path


CHARACTER_DNA_DEFAULTS: dict[str, Any] = {
    "hair": {
        "style": "short",
        "length": "short",
        "color": None,
    },
    "clothing": {
        "shirt": None,
        "pants": None,
        "shoes": None,
        "hat": None,
        "accessories": [],
    },
    "body": {
        "build": "average",
        "height": None,
    },
    "style": "generic",
}


def _deep_merge(base: dict, override: dict) -> None:
    for key, value in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value


def analyze_character(
    image_path: str | Path | None = None,
    skeleton_3d: dict[str, tuple[float, float, float]] | None = None,
    overrides: dict[str, Any] | None = None,
    save_path: str | Path | None = None,
) -> dict[str, Any]:
    dna = copy.deepcopy(CHARACTER_DNA_DEFAULTS)

    if skeleton_3d:
        _analyze_body_from_skeleton(dna, skeleton_3d)

    if image_path:
        _analyze_image(dna, str(image_path))

    if overrides:
        _deep_merge(dna, overrides)

    if save_path:
        with open(save_path, "w") as f:
            json.dump(dna, f, indent=2)

    return dna


def _analyze_body_from_skeleton(
    dna: dict[str, Any],
    skeleton: dict[str, tuple[float, float, float]],
) -> None:
    if "Hips" in skeleton and "Head" in skeleton:
        hx, hy, hz = skeleton["Hips"]
        cx, cy, cz = skeleton["Head"]
        height = abs(cy - hy)
        dna["body"]["height"] = round(height, 3)

    if "LeftUpperArm" in skeleton and "LeftLowerArm" in skeleton:
        ux, uy, uz = skeleton["LeftUpperArm"]
        lx, ly, lz = skeleton["LeftLowerArm"]
        arm_len = ((lx - ux) ** 2 + (ly - uy) ** 2 + (lz - uz) ** 2) ** 0.5
        if "Hips" in skeleton and "Chest" in skeleton:
            hx2, hy2, hz2 = skeleton["Hips"]
            cx, cy, cz = skeleton["Chest"]
            torso_len = ((cx - hx2) ** 2 + (cy - hy2) ** 2 + (cz - hz2) ** 2) ** 0.5
            if torso_len > 0:
                ratio = arm_len / torso_len
                if ratio > 0.9:
                    dna["body"]["build"] = "lean"
                elif ratio < 0.6:
                    dna["body"]["build"] = "stocky"
                else:
                    dna["body"]["build"] = "average"


def _analyze_image(dna: dict[str, Any], image_path: str) -> None:
    from .image_processor import load_image
    from .keypoint_extractor import extract_mecanim_2d
    import numpy as np

    try:
        img = load_image(image_path)
    except Exception:
        return

    h, w = img.shape[:2]
    if h < 10 or w < 10:
        return

    landmarks = None
    try:
        result = extract_mecanim_2d(img, None)
        landmarks = result.get("front")
    except Exception:
        pass

    head_y = _lm_y(landmarks, "Head", 0.12, h)
    hip_y = _lm_y(landmarks, "Hips", 0.55, h)
    shoulder_y = _lm_y(landmarks, "LeftShoulder", 0.28, h)
    foot_y = _lm_y(landmarks, "LeftFoot", 0.92, h)

    hair_bottom = int((head_y + shoulder_y) * 0.5)
    if hair_bottom > 5:
        hair = img[2:hair_bottom, w // 4 : 3 * w // 4, :]
        if hair.size > 0:
            hcol = _dominant_color(hair)
            dna["hair"]["color"] = _rgb_to_hex(hcol)
            hair_frac = hair_bottom / h
            if hair_frac > 0.30:
                dna["hair"]["length"] = "long"
                dna["hair"]["style"] = "long"
            elif hair_frac > 0.18:
                dna["hair"]["length"] = "medium"
                dna["hair"]["style"] = "short"
            else:
                dna["hair"]["length"] = "short"
                dna["hair"]["style"] = "short"

    shirt_top = int(min(shoulder_y, head_y + (hip_y - head_y) * 0.15))
    shirt_bot = int(hip_y)
    if shirt_bot > shirt_top + 5:
        shirt = img[shirt_top:shirt_bot, w // 4 : 3 * w // 4, :]
        if shirt.size > 0:
            scol = _dominant_color(shirt, k=3)
            dna["clothing"]["shirt"] = _classify_garment(shirt, scol, "shirt")

    pants_top = int(hip_y)
    pants_bot = int(hip_y + (foot_y - hip_y) * 0.6)
    if pants_bot > pants_top + 5:
        pants = img[pants_top:pants_bot, w // 4 : 3 * w // 4, :]
        if pants.size > 0:
            pcol = _dominant_color(pants, k=3)
            dna["clothing"]["pants"] = _classify_garment(pants, pcol, "pants")

    dna["style"] = _detect_style(img)


def _lm_y(
    landmarks: dict[str, tuple[float, float]] | None,
    name: str,
    default_norm: float,
    img_h: int,
) -> int:
    if landmarks and name in landmarks:
        return int(landmarks[name][1] * img_h)
    return int(default_norm * img_h)


def _dominant_color(region: Any, k: int = 1) -> tuple[int, int, int]:
    import numpy as np
    pixels = region.reshape(-1, 3).astype(float)
    if len(pixels) > 5000:
        idx = np.random.RandomState(0).choice(len(pixels), 5000, replace=False)
        pixels = pixels[idx]
    if k <= 1:
        avg = pixels.mean(axis=0)
        return (int(round(avg[0])), int(round(avg[1])), int(round(avg[2])))
    best_sum = -1.0
    best_centroid = None
    for _attempt in range(5):
        perm = np.random.RandomState(_attempt).permutation(len(pixels))[:k]
        centroids = pixels[perm].copy()
        for _iter in range(10):
            dists = np.zeros((len(pixels), k))
            for j in range(k):
                diff = pixels - centroids[j]
                dists[:, j] = np.sum(diff ** 2, axis=1)
            labels = np.argmin(dists, axis=1)
            new_centroids = np.zeros_like(centroids)
            for j in range(k):
                mask = labels == j
                if mask.sum() > 0:
                    new_centroids[j] = pixels[mask].mean(axis=0)
            if np.allclose(centroids, new_centroids, atol=1.0):
                break
            centroids = new_centroids
        cluster_sizes = np.bincount(labels, minlength=k)
        cluster_sum = cluster_sizes[0]
        if cluster_sum > best_sum:
            best_sum = cluster_sum
            best_centroid = centroids[0]
    if best_centroid is not None:
        return (int(round(best_centroid[0])), int(round(best_centroid[1])), int(round(best_centroid[2])))
    avg = pixels.mean(axis=0)
    return (int(round(avg[0])), int(round(avg[1])), int(round(avg[2])))


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def _classify_garment(
    region: Any, dominant_rgb: tuple[int, int, int], region_name: str
) -> str:
    r, g, b = dominant_rgb
    max_c = max(r, g, b)
    min_c = min(r, g, b)
    avg = (r + g + b) / 3.0
    sat = (max_c - min_c) / (max_c + 1e-6)

    if avg > 200 and sat < 0.15:
        return "shirt" if region_name == "shirt" else "pants"
    if avg < 40 and sat < 0.15:
        return "shirt" if region_name == "shirt" else "pants"

    if max_c == r and r > g * 1.3 and r > b * 1.3:
        return "jacket" if region_name == "shirt" else "pants"
    if max_c == b and b > r * 1.2 and b > g * 1.2:
        return "jacket" if region_name == "shirt" else "jeans"
    if max_c == g and g > r * 1.1 and g > b * 1.1:
        return "jacket" if region_name == "shirt" else "pants"

    if region_name == "shirt":
        return "shirt"
    return "pants"


def _detect_style(img: Any) -> str:
    import numpy as np
    gray = np.mean(img, axis=2).astype(np.uint8)
    gy, gx = np.gradient(gray.astype(float))
    mag = np.sqrt(gx ** 2 + gy ** 2)
    edge_frac = float(np.mean(mag > 25))

    if edge_frac < 0.06:
        return "anime"
    if edge_frac < 0.14:
        return "cartoon"
    return "realistic"


def load_character_dna(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return json.load(f)


def character_dna_to_json(dna: dict[str, Any], indent: int = 2) -> str:
    return json.dumps(dna, indent=indent)
