from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from packages.core.vision import clamp_bbox


class Segmenter(ABC):
    @abstractmethod
    def segment(self, image: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
        """Return a boolean mask with shape (H, W)."""


class BoxSegmenter(Segmenter):
    """Fallback segmenter that treats the bbox as the mask."""

    def segment(self, image: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
        height, width = image.shape[:2]
        x1, y1, x2, y2 = clamp_bbox(bbox, width, height)
        mask = np.zeros((height, width), dtype=bool)
        mask[y1:y2, x1:x2] = True
        return mask


class SAMBoxSegmenter(Segmenter):
    """Segment Anything box-prompt segmenter.

    Expected dependencies:
      pip install segment-anything

    You must provide a local checkpoint, for example MobileSAM/SAM ViT-B.
    """

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        model_type: str = "vit_b",
        device: str = "cpu",
    ) -> None:
        checkpoint_path = Path(checkpoint)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"SAM checkpoint not found: {checkpoint_path}")
        try:
            from segment_anything import SamPredictor, sam_model_registry
        except ImportError as exc:
            raise RuntimeError(
                "SAM segmentation requires segment-anything. Install it with: "
                "python -m pip install segment-anything"
            ) from exc
        if model_type not in sam_model_registry:
            known = ", ".join(sorted(sam_model_registry.keys()))
            raise ValueError(f"Unknown SAM model_type={model_type!r}. Known: {known}")
        sam = sam_model_registry[model_type](checkpoint=str(checkpoint_path))
        sam.to(device=device)
        self.predictor = SamPredictor(sam)

    def segment(self, image: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
        height, width = image.shape[:2]
        x1, y1, x2, y2 = clamp_bbox(bbox, width, height)
        self.predictor.set_image(image)
        masks, scores, _ = self.predictor.predict(
            box=np.array([x1, y1, x2, y2], dtype=np.float32),
            multimask_output=True,
        )
        if len(masks) == 0:
            return BoxSegmenter().segment(image, bbox)
        best_index = int(np.argmax(scores))
        return masks[best_index].astype(bool)

