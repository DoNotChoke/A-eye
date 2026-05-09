from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np

from packages.core.vision import Detection, bbox_center_score, clamp_bbox


class ObjectDetector(ABC):
    @abstractmethod
    def detect(self, image: np.ndarray, prompts: Sequence[str]) -> list[Detection]:
        """Return object candidates for the given text prompts."""


class YOLOWorldDetector(ObjectDetector):
    """YOLO-World detector via Ultralytics.

    Expected dependencies:
      pip install ultralytics

    Typical model names:
      yolov8s-worldv2.pt
      yolov8m-worldv2.pt
    """

    def __init__(
        self,
        model_path: str = "yolov8s-worldv2.pt",
        *,
        conf: float = 0.05,
        iou: float = 0.5,
        imgsz: int = 640,
        device: str | None = None,
        max_candidates: int = 10,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "YOLO-World requires ultralytics. Install it with: "
                "python -m pip install ultralytics"
            ) from exc

        self.model = YOLO(model_path)
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device
        self.max_candidates = max_candidates

    def detect(self, image: np.ndarray, prompts: Sequence[str]) -> list[Detection]:
        if not prompts:
            raise ValueError("YOLOWorldDetector.detect requires at least one prompt.")
        prompts_list = [prompt.strip() for prompt in prompts if prompt.strip()]
        if not prompts_list:
            raise ValueError("No non-empty prompts provided.")

        if hasattr(self.model, "set_classes"):
            self.model.set_classes(prompts_list)

        result_list = self.model.predict(
            image,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        if not result_list:
            return []
        result = result_list[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []

        height, width = image.shape[:2]
        detections: list[Detection] = []
        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        class_ids = boxes.cls.detach().cpu().numpy().astype(int) if boxes.cls is not None else []
        names = getattr(result, "names", {}) or {}
        for index, raw_box in enumerate(xyxy):
            bbox = clamp_bbox(tuple(int(v) for v in raw_box), width, height)
            cls_id = int(class_ids[index]) if len(class_ids) > index else -1
            label = _class_name(names, cls_id, prompts_list[0])
            detections.append(Detection(bbox=bbox, score=float(confs[index]), label=label))
        return sorted(detections, key=lambda det: det.score, reverse=True)[: self.max_candidates]


def select_best_detection(
    detections: Sequence[Detection],
    image_shape: tuple[int, ...],
    *,
    ambiguity_margin: float = 0.03,
) -> tuple[Detection | None, bool]:
    """Choose the most enrollment-friendly bbox and flag close alternatives."""

    if not detections:
        return None, False
    if len(detections) == 1:
        return detections[0], False

    height, width = image_shape[:2]
    image_area = max(width * height, 1)

    def rank(det: Detection) -> float:
        area_score = min(det.area / image_area, 1.0)
        center_score = bbox_center_score(det.bbox, width, height)
        return 0.60 * det.score + 0.25 * area_score + 0.15 * center_score

    ranked = sorted(((rank(det), det) for det in detections), key=lambda item: item[0], reverse=True)
    is_ambiguous = len(ranked) > 1 and ranked[0][0] - ranked[1][0] < ambiguity_margin
    return ranked[0][1], is_ambiguous


def _class_name(names, cls_id: int, fallback: str) -> str:
    if isinstance(names, dict):
        return str(names.get(cls_id, fallback))
    if isinstance(names, (list, tuple)) and 0 <= cls_id < len(names):
        return str(names[cls_id])
    return str(fallback)
