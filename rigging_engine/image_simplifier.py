from __future__ import annotations

import os
import tempfile
from pathlib import Path

import cv2
import numpy as np


def simplify_image(
    image_path: str | Path,
    output_path: str | None = None,
    num_colors: int = 12,
    edge_strength: float = 1.0,
    blur_radius: int = 3,
    overlay_opacity: float = 0.5,
) -> str:
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]

    quantized = _quantize_colors(img_rgb, num_colors)

    gray = cv2.cvtColor(quantized, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (blur_radius, blur_radius), 0)

    low_thresh = max(30, int(np.percentile(blurred, 15) * edge_strength))
    high_thresh = max(100, int(np.percentile(blurred, 85) * edge_strength))
    edges = cv2.Canny(blurred, low_thresh, high_thresh)

    kernel = np.ones((2, 2), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)

    overlay = np.zeros_like(quantized)
    overlay[edges > 0] = [0, 0, 0]

    result = cv2.addWeighted(quantized, 1.0, overlay, overlay_opacity, 0)

    if output_path is None:
        output_path = os.path.join(
            tempfile.gettempdir(),
            f"simplified_{Path(image_path).stem}.png",
        )

    cv2.imwrite(output_path, cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
    return output_path


def _quantize_colors(img: np.ndarray, num_colors: int) -> np.ndarray:
    pixels = img.reshape(-1, 3).astype(np.float32)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(
        pixels, num_colors, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS
    )

    centers = np.uint8(centers)
    quantized = centers[labels.flatten()].reshape(img.shape)
    return quantized


def simplify_batch(
    image_paths: list[str | Path],
    num_colors: int = 12,
    edge_strength: float = 1.0,
) -> list[str]:
    outputs = []
    for p in image_paths:
        out = simplify_image(p, num_colors=num_colors, edge_strength=edge_strength)
        outputs.append(out)
    return outputs
