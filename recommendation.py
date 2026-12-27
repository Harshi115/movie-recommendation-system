"""Ranking helpers for the movie recommender (no UI or API dependencies)."""

from collections.abc import Sequence


def rank_similar_indices(scores: Sequence[float], selected_index: int, count: int) -> list[int]:
    """Return up to count row indices, excluding the selected movie explicitly.

    Equal scores retain dataset order. The selected movie need not have the
    highest score (for example, when its tag vector is empty).
    """
    if count <= 0:
        return []
    ranked = sorted(
        ((index, score) for index, score in enumerate(scores) if index != selected_index),
        key=lambda item: item[1],
        reverse=True,
    )
    return [index for index, _ in ranked[:count]]
