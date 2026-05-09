from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from packages.core.schemas import MatchResult, SearchResult
from packages.core.vector_db import PersonalObjectDB


def match_embedding(
    embedding: np.ndarray,
    db: PersonalObjectDB,
    *,
    user_id: str = "default",
    k: int = 5,
    min_similarity: float = 0.75,
    min_valid_neighbors: int = 3,
    min_votes: int = 3,
) -> MatchResult:
    """Match one candidate embedding against the personal object DB.

    The policy mirrors the architecture plan: retrieve top-k, filter by
    similarity, then require enough neighbors and enough votes for one object.
    """

    top_results = db.search(embedding, k=k, user_id=user_id)
    valid = [result for result in top_results if result.score >= min_similarity]
    if len(valid) < min_valid_neighbors:
        return MatchResult(
            found=False,
            confidence=valid[0].score if valid else 0.0,
            votes=0,
            total_neighbors=len(top_results),
            top_results=top_results,
            reason="not enough neighbors above similarity threshold",
        )

    counts = Counter(result.object_id for result in valid)
    object_id, votes = counts.most_common(1)[0]
    if votes < min_votes:
        return MatchResult(
            found=False,
            confidence=_mean_score(valid),
            votes=votes,
            total_neighbors=len(top_results),
            top_results=top_results,
            reason="no object has enough votes",
        )

    winning = [result for result in valid if result.object_id == object_id]
    label = winning[0].label
    return MatchResult(
        found=True,
        object_id=object_id,
        label=label,
        confidence=_mean_score(winning),
        votes=votes,
        total_neighbors=len(top_results),
        top_results=top_results,
        reason="matched by k-NN voting",
    )


def summarize_results(results: list[SearchResult]) -> list[tuple[str, int, float]]:
    grouped: dict[str, list[float]] = defaultdict(list)
    labels: dict[str, str] = {}
    for result in results:
        grouped[result.object_id].append(result.score)
        labels[result.object_id] = result.label
    summary = [
        (labels[object_id], len(scores), float(np.mean(scores)))
        for object_id, scores in grouped.items()
    ]
    return sorted(summary, key=lambda item: (-item[1], -item[2], item[0]))


def _mean_score(results: list[SearchResult]) -> float:
    if not results:
        return 0.0
    return float(np.mean([result.score for result in results]))

