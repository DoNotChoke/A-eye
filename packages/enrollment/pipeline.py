from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from packages.core.embeddings import EmbeddingEncoder
from packages.core.image_io import load_image
from packages.core.schemas import PersonalObject
from packages.core.vision import Detection
from packages.core.vector_db import PersonalObjectDB
from packages.enrollment.augmentation import generate_variants
from packages.enrollment.segmentation import Segmenter
from packages.inference.detector import ObjectDetector, select_best_detection


@dataclass(frozen=True)
class DetectionEmbeddingBatch:
    embeddings: list[np.ndarray]
    metadata: list[dict]
    selected_detection: Detection
    all_detections: list[Detection]
    ambiguous: bool


def enroll_object(
    image_paths: list[str | Path],
    label: str,
    db: PersonalObjectDB,
    encoder: EmbeddingEncoder,
    *,
    user_id: str = "default",
    aliases: list[str] | None = None,
    category: str = "",
    caption: str = "",
    typical_locations: list[str] | None = None,
) -> str:
    """Enroll one personal object from already-cropped/reference images.

    Milestone 1 intentionally skips detection and segmentation. Each input image
    is treated as a useful reference view for the object.
    """

    if not image_paths:
        raise ValueError("At least one reference image is required.")
    embeddings = []
    metadata = []
    normalized_paths = [str(Path(path)) for path in image_paths]
    for index, image_path in enumerate(normalized_paths):
        image = load_image(image_path)
        embeddings.append(encoder.encode_image(image))
        metadata.append({"view": f"reference_{index}", "source_path": image_path})
    obj = PersonalObject(
        user_id=user_id,
        label=label,
        aliases=aliases or [],
        caption=caption,
        category=category,
        typical_locations=typical_locations or [],
        reference_images=normalized_paths,
    )
    return db.add_object(obj, embeddings, metadata)


def enroll_object_with_detection(
    images: list[np.ndarray],
    label: str,
    category_prompts: list[str],
    db: PersonalObjectDB,
    encoder: EmbeddingEncoder,
    detector: ObjectDetector,
    segmenter: Segmenter,
    *,
    user_id: str = "default",
    aliases: list[str] | None = None,
    category: str = "",
    caption: str = "",
    typical_locations: list[str] | None = None,
    allow_ambiguous: bool = False,
) -> tuple[str, list[Detection]]:
    """Enroll object images by detecting candidates, segmenting, and encoding variants."""

    if not images:
        raise ValueError("At least one image/frame is required.")
    if not category_prompts:
        raise ValueError("At least one category prompt is required for detection.")

    embeddings = []
    metadata = []
    selected_detections: list[Detection] = []
    for image_index, image in enumerate(images):
        batch = build_detected_embedding_batch(
            image,
            image_index,
            category_prompts,
            encoder,
            detector,
            segmenter,
            allow_ambiguous=allow_ambiguous,
        )
        selected_detections.append(batch.selected_detection)
        embeddings.extend(batch.embeddings)
        metadata.extend(batch.metadata)

    obj = PersonalObject(
        user_id=user_id,
        label=label,
        aliases=aliases or [],
        caption=caption,
        category=category or ", ".join(category_prompts),
        typical_locations=typical_locations or [],
        reference_images=[],
    )
    object_id = db.add_object(obj, embeddings, metadata)
    return object_id, selected_detections


def build_detected_embedding_batch(
    image: np.ndarray,
    image_index: int,
    category_prompts: list[str],
    encoder: EmbeddingEncoder,
    detector: ObjectDetector,
    segmenter: Segmenter,
    *,
    allow_ambiguous: bool = False,
) -> DetectionEmbeddingBatch:
    """Detect one object in a frame and encode its generated variants."""

    detections = detector.detect(image, category_prompts)
    selected, ambiguous = select_best_detection(detections, image.shape)
    if selected is None:
        raise RuntimeError(
            f"No object detected for prompts {category_prompts!r} in image {image_index}."
        )
    if ambiguous and not allow_ambiguous:
        raise RuntimeError(
            f"Ambiguous enrollment image {image_index}: multiple {category_prompts!r} "
            "candidates are similarly plausible. Use a tighter view or enable ambiguous mode."
        )
    mask = segmenter.segment(image, selected.bbox)
    variants = generate_variants(image, mask, selected.bbox)
    embeddings = []
    metadata = []
    for variant in variants:
        embeddings.append(encoder.encode_image(variant.image))
        metadata.append(
            {
                "source_image_index": image_index,
                "detector_label": selected.label,
                "detector_score": selected.score,
                "bbox": list(selected.bbox),
                **variant.metadata,
            }
        )
    return DetectionEmbeddingBatch(
        embeddings=embeddings,
        metadata=metadata,
        selected_detection=selected,
        all_detections=detections,
        ambiguous=ambiguous,
    )
