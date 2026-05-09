

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_image(path: str | Path) -> np.ndarray:
    """Load an image-like file into RGB uint8 shape (H, W, 3).

    Supported without extra dependencies: .npy arrays. With Pillow installed:
    common image formats such as .jpg and .png.
    """

    image_path = Path(path)
    if not image_path.exists():
        raise FileNotFoundError(str(image_path))
    if image_path.suffix.lower() == ".npy":
        arr = np.load(image_path)
        return _ensure_rgb(arr)
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "Install Pillow or use .npy fixtures for image loading."
        ) from exc
    with Image.open(image_path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _ensure_rgb(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected image shape (H, W, 3), got {arr.shape}.")
    return np.clip(arr, 0, 255).astype(np.uint8)

