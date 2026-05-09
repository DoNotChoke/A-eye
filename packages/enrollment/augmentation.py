from __future__ import annotations

import numpy as np

from packages.core.vision import ImageVariant, clamp_bbox, crop_image, expand_bbox


def generate_variants(
    image: np.ndarray,
    mask: np.ndarray,
    bbox: tuple[int, int, int, int],
    *,
    padding_ratio: float = 0.08,
) -> list[ImageVariant]:
    """Generate Milestone 2 object variants for robust embeddings."""

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected RGB image shape (H, W, 3), got {image.shape}.")
    if mask.shape != image.shape[:2]:
        raise ValueError(f"Mask shape {mask.shape} does not match image shape {image.shape[:2]}.")

    height, width = image.shape[:2]
    bbox = clamp_bbox(bbox, width, height)
    context_bbox = expand_bbox(bbox, width, height, padding_ratio)
    tight_bbox = _mask_bbox(mask) or bbox

    variants = [
        ImageVariant(
            image=crop_image(image, context_bbox),
            name="context_crop",
            bbox=context_bbox,
            metadata={"variant": "context_crop"},
        ),
        ImageVariant(
            image=crop_image(image, tight_bbox),
            name="tight_crop",
            bbox=tight_bbox,
            metadata={"variant": "tight_crop"},
        ),
    ]

    blur_composite = _composite_background(image, mask, mode="blur")
    variants.append(
        ImageVariant(
            image=crop_image(blur_composite, context_bbox),
            name="mask_blur_background",
            bbox=context_bbox,
            metadata={"variant": "mask_blur_background"},
        )
    )
    gray_composite = _composite_background(image, mask, mode="gray")
    variants.append(
        ImageVariant(
            image=crop_image(gray_composite, context_bbox),
            name="mask_gray_background",
            bbox=context_bbox,
            metadata={"variant": "mask_gray_background"},
        )
    )
    return variants


def _mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _composite_background(image: np.ndarray, mask: np.ndarray, *, mode: str) -> np.ndarray:
    mask3 = mask[:, :, None].astype(bool)
    if mode == "gray":
        background = np.full_like(image, 128, dtype=np.uint8)
    elif mode == "blur":
        background = _blur_image(image)
    else:
        raise ValueError(f"Unknown background composite mode: {mode}")
    return np.where(mask3, image, background).astype(np.uint8)


def _blur_image(image: np.ndarray) -> np.ndarray:
    try:
        import cv2
    except ImportError:
        # Keep the interface usable in minimal test environments.
        return image.copy()
    return cv2.GaussianBlur(image, (31, 31), 0)

