from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from packages.core.embeddings import EmbeddingEncoder
from packages.core.schemas import MatchResult
from packages.core.vision import Detection
from packages.core.vector_db import PersonalObjectDB
from packages.enrollment.augmentation import generate_variants
from packages.enrollment.segmentation import Segmenter
from packages.inference.detector import ObjectDetector
from packages.inference.matcher import match_embedding


@dataclass(frozen=True)
class CandidateSearchResult:
    detection: Detection
    match: MatchResult
    variant_name: str


def search_detected_objects(
    image: np.ndarray,
    category_prompts: Sequence[str],
    db: PersonalObjectDB,
    encoder: EmbeddingEncoder,
    detector: ObjectDetector,
    segmenter: Segmenter,
    *,
    user_id: str = "default",
    k: int = 5,
    min_similarity: float = 0.85,
    min_valid_neighbors: int = 1,
    min_votes: int = 1,
    max_candidates: int = 5,
) -> list[CandidateSearchResult]:
    """Detect category candidates and run personal-object matching for each."""

    detections = detector.detect(image, category_prompts)[:max_candidates]
    candidate_results: list[CandidateSearchResult] = []
    for detection in detections:
        mask = segmenter.segment(image, detection.bbox)
        variants = generate_variants(image, mask, detection.bbox)
        best_match: MatchResult | None = None
        best_variant_name = ""
        for variant in variants:
            embedding = encoder.encode_image(variant.image)
            match = match_embedding(
                embedding,
                db,
                user_id=user_id,
                k=k,
                min_similarity=min_similarity,
                min_valid_neighbors=min_valid_neighbors,
                min_votes=min_votes,
            )
            if best_match is None or match.confidence > best_match.confidence:
                best_match = match
                best_variant_name = variant.name
        if best_match is not None:
            candidate_results.append(
                CandidateSearchResult(
                    detection=detection,
                    match=best_match,
                    variant_name=best_variant_name,
                )
            )
    return sorted(candidate_results, key=lambda result: result.match.confidence, reverse=True)


def best_found_candidate(
    results: Sequence[CandidateSearchResult],
    *,
    requested_label: str | None = None,
) -> CandidateSearchResult | None:
    """Pick the highest-confidence found candidate, optionally by label."""

    found = [result for result in results if result.match.found]
    if requested_label:
        requested = requested_label.strip().lower()
        found = [
            result
            for result in found
            if (result.match.label or "").strip().lower() == requested
        ]
    if not found:
        return None
    return max(found, key=lambda result: result.match.confidence)

