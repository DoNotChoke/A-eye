from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Detection:
    """One object candidate in xyxy pixel coordinates."""

    bbox: tuple[int, int, int, int]
    score: float
    label: str = ""

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.bbox
        return max(0, x2 - x1) * max(0, y2 - y1)


@dataclass(frozen=True)
class ImageVariant:
    """A derived image view used for robust object embeddings."""

    image: np.ndarray
    name: str
    bbox: tuple[int, int, int, int]
    metadata: dict


def clamp_bbox(
    bbox: tuple[int, int, int, int],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(width - 1, int(round(x1))))
    y1 = max(0, min(height - 1, int(round(y1))))
    x2 = max(x1 + 1, min(width, int(round(x2))))
    y2 = max(y1 + 1, min(height, int(round(y2))))
    return x1, y1, x2, y2


def expand_bbox(
    bbox: tuple[int, int, int, int],
    width: int,
    height: int,
    padding_ratio: float,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    bw = x2 - x1
    bh = y2 - y1
    pad_x = int(round(bw * padding_ratio))
    pad_y = int(round(bh * padding_ratio))
    return clamp_bbox((x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y), width, height)


def crop_image(image: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    height, width = image.shape[:2]
    x1, y1, x2, y2 = clamp_bbox(bbox, width, height)
    return image[y1:y2, x1:x2].copy()


def bbox_center_score(
    bbox: tuple[int, int, int, int],
    width: int,
    height: int,
) -> float:
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    dx = abs(cx - width / 2.0) / max(width / 2.0, 1.0)
    dy = abs(cy - height / 2.0) / max(height / 2.0, 1.0)
    return max(0.0, 1.0 - (dx + dy) / 2.0)

