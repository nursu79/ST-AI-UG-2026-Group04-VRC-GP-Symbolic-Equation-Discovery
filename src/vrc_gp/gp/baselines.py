"""Baseline symbolic regression search methods for comparison."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from vrc_gp.expression.tree import ExpressionTree
from vrc_gp.gp.fitness import INVALID_FITNESS, calculate_rmse, evaluate_fitness
from vrc_gp.gp.initialization import generate_random_tree


def random_search(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_evaluations: int,
    max_depth: int = 4,
    seed: int = 42,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    generations: int | None = None,
) -> dict[str, Any]:
    """Run uniform random tree search ranked by plain RMSE for ``n_evaluations`` samples."""
    if n_evaluations < 1:
        raise ValueError(f"n_evaluations must be >= 1, got {n_evaluations}")
    if max_depth < 0:
        raise ValueError(f"max_depth must be >= 0, got {max_depth}")
    if generations is not None and generations < 1:
        raise ValueError(f"generations must be >= 1 when provided, got {generations}")

    X_arr = np.asarray(X_train, dtype=np.float64)
    y_arr = np.asarray(y_train, dtype=np.float64).reshape(-1)
    if X_arr.ndim != 2 or X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
        raise ValueError(f"X_train must be a non-empty 2D array, got shape {X_arr.shape}")
    if y_arr.shape[0] != X_arr.shape[0]:
        raise ValueError(
            f"X_train rows ({X_arr.shape[0]}) and y_train length ({y_arr.shape[0]}) must match"
        )

    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    n_variables = X_arr.shape[1]
    y_std = float(np.std(y_arr))

    checkpoint_map: dict[int, list[int]] | None = None
    if generations is not None:
        checkpoint_map = {}
        for gen_idx in range(generations):
            target_step = min(
                n_evaluations - 1,
                max(0, ((gen_idx + 1) * n_evaluations) // generations - 1),
            )
            checkpoint_map.setdefault(target_step, []).append(gen_idx)

    best_tree: ExpressionTree | None = None
    best_fitness = INVALID_FITNESS
    best_train_rmse = INVALID_FITNESS
    history: list[dict[str, Any]] = []

    for step in range(n_evaluations):
        depth = int(rng.integers(1, max_depth + 1)) if max_depth >= 1 else 0
        method = "full" if rng.random() < 0.5 else "grow"
        candidate = generate_random_tree(
            n_variables=n_variables,
            max_depth=depth,
            method=method,
            rng=rng,
        )
        fit, rmse = evaluate_fitness(
            candidate,
            X_arr,
            y_arr,
            y_std=y_std,
            lam=0.0,
            use_complexity=False,
        )
        if best_tree is None or rmse < best_train_rmse:
            best_tree = candidate.copy()
            best_fitness = fit
            best_train_rmse = rmse

        if checkpoint_map is None:
            history.append(
                {
                    "generation": step,
                    "best_fitness": float(best_fitness),
                    "best_rmse": float(best_train_rmse),
                    "best_size": int(best_tree.size()),
                }
            )
        elif step in checkpoint_map:
            for gen_idx in checkpoint_map[step]:
                history.append(
                    {
                        "generation": gen_idx,
                        "best_fitness": float(best_fitness),
                        "best_rmse": float(best_train_rmse),
                        "best_size": int(best_tree.size()),
                    }
                )

    best_val_rmse: float | None = None
    if X_val is not None and y_val is not None and best_tree is not None:
        best_val_rmse = float(calculate_rmse(best_tree, X_val, y_val))

    runtime_sec = time.perf_counter() - t0
    return {
        "best_tree": best_tree,
        "best_fitness": float(best_fitness),
        "best_train_rmse": float(best_train_rmse),
        "best_val_rmse": best_val_rmse,
        "history": history,
        "n_evaluations": int(n_evaluations),
        "total_repairs": 0,
        "repair_breakdown": {
            "div_zero": 0,
            "domain_sqrt": 0,
            "domain_log": 0,
            "overflow": 0,
        },
        "runtime_sec": float(runtime_sec),
    }
