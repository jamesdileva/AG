import cv2
import numpy as np
from pathlib import Path


def load_image(image_path: str | Path) -> np.ndarray:
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Failed to load image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def split_combined_sheet(
    image: np.ndarray,
    split_ratio: float = 0.5,
    orientation: str = "horizontal",
) -> tuple[np.ndarray, np.ndarray]:
    h, w = image.shape[:2]
    if orientation == "horizontal":
        split = int(w * split_ratio)
        if split >= w:
            raise ValueError(f"Split ratio {split_ratio} results in zero-width sub-image")
        return image[:, :split], image[:, split:]
    elif orientation == "vertical":
        split = int(h * split_ratio)
        if split >= h:
            raise ValueError(f"Split ratio {split_ratio} results in zero-height sub-image")
        return image[:split, :], image[split:, :]
    else:
        raise ValueError(f"Unknown orientation: {orientation}")


def auto_detect_and_split(
    image: str | Path | np.ndarray,
    aspect_tolerance: float = 0.3,
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(image, (str, Path)):
        img = load_image(image)
    else:
        img = image
    h, w = img.shape[:2]
    aspect = w / h
    if abs(aspect - 2.0) < aspect_tolerance:
        return split_combined_sheet(img, orientation="horizontal")
    elif abs(aspect - 0.5) < aspect_tolerance:
        return split_combined_sheet(img, orientation="vertical")
    raise ValueError(
        f"Aspect ratio {aspect:.2f} does not suggest a combined sheet. "
        "Use load_image() + split_combined_sheet() manually, "
        "or provide discrete front/side images."
    )
