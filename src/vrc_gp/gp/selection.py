"""Selection operators for VRC-GP."""

from __future__ import annotations

import numpy as np

from vrc_gp.expression.tree import ExpressionTree


def tournament_selection(
    population: list[ExpressionTree],
    fitness_scores: list[float] | np.ndarray,
    tournament_size: int = 3,
    rng: np.random.Generator | None = None,
) -> ExpressionTree:
    """Select an individual via tournament selection (minimization) and return a copy."""
    if len(population) == 0:
        raise ValueError("population must be non-empty")
    if tournament_size < 1:
        raise ValueError(f"tournament_size must be >= 1, got {tournament_size}")

    scores = np.asarray(fitness_scores, dtype=np.float64)
    if scores.ndim != 1 or scores.shape[0] != len(population):
        raise ValueError(
            f"fitness_scores length ({scores.shape}) must match population size ({len(population)})"
        )

    sanitized_scores = np.where(np.isfinite(scores), scores, np.inf)
    generator = rng if rng is not None else np.random.default_rng()

    k = min(tournament_size, len(population))
    competitor_indices = generator.choice(len(population), size=k, replace=False)
    competitor_scores = sanitized_scores[competitor_indices]
    winner_pos = int(np.argmin(competitor_scores))
    winner_idx = int(competitor_indices[winner_pos])
    return population[winner_idx].copy()
