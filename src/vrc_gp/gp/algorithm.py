"""Core VRC-GP evolutionary search engine and ablation configurations."""

from __future__ import annotations

import time
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from vrc_gp.expression.tree import ExpressionTree
from vrc_gp.gp.constant_optimization import optimize_constants
from vrc_gp.gp.fitness import (
    INVALID_FITNESS,
    calculate_rmse,
    evaluate_fitness,
    score_predictions,
)
from vrc_gp.gp.initialization import initialize_population
from vrc_gp.gp.operators import (
    crossover,
    mutate_hoist,
    mutate_point,
    mutate_subtree,
)
from vrc_gp.gp.repair import repair_tree_with_values
from vrc_gp.gp.selection import tournament_selection

VALID_METHODS: tuple[str, ...] = (
    "vrc_gp",
    "plain_gp",
    "ablation_v1_no_complexity",
    "ablation_v2_no_repair",
    "ablation_v3_no_const_opt",
)


@dataclass
class VRCGPConfig:
    """Configuration parameters for VRC-GP and its ablation/baseline variants."""

    method: str = "vrc_gp"
    population_size: int = 100
    generations: int = 80
    max_depth: int = 4
    tournament_size: int = 3
    elitism_k: int = 2
    crossover_rate: float = 0.65
    subtree_mut_rate: float = 0.15
    point_mut_rate: float = 0.15
    hoist_mut_rate: float = 0.05
    complexity_lambda: float = 0.005
    use_complexity: bool = True
    use_repair: bool = True
    use_const_opt: bool = True
    const_opt_interval: int = 5
    const_opt_top_k: int = 5
    const_opt_batch_size: int = 500
    const_opt_max_iter: int = 40
    final_polish_max_iter: int = 300
    dedup_retries: int = 3
    seed: int = 42


def config_for_method(method: str, **overrides: Any) -> VRCGPConfig:
    """Build a ``VRCGPConfig`` preset for one of the 5 GP/ablation methods."""
    if method not in VALID_METHODS:
        raise ValueError(
            f"Unknown method {method!r}; expected one of {VALID_METHODS}"
        )

    valid_field_names = {f.name for f in fields(VRCGPConfig)}
    unknown = set(overrides) - valid_field_names
    if unknown:
        raise ValueError(f"Unknown VRCGPConfig override field(s): {sorted(unknown)}")

    base_kwargs: dict[str, Any] = {"method": method}
    if method == "plain_gp":
        base_kwargs.update(
            {
                "max_depth": 3,
                "use_complexity": False,
                "use_repair": False,
                "use_const_opt": False,
                "point_mut_rate": 0.0,
                "hoist_mut_rate": 0.0,
            }
        )
    elif method == "ablation_v1_no_complexity":
        base_kwargs["use_complexity"] = False
    elif method == "ablation_v2_no_repair":
        base_kwargs["use_repair"] = False
    elif method == "ablation_v3_no_const_opt":
        base_kwargs["use_const_opt"] = False

    base_kwargs.update(overrides)
    return VRCGPConfig(**base_kwargs)


def _merge_repair_breakdown(
    total_bd: dict[str, int],
    delta_bd: dict[str, int],
) -> None:
    for key in total_bd:
        total_bd[key] += int(delta_bd.get(key, 0))


def _sample_offspring_pair(
    population: list[ExpressionTree],
    fitness_scores: list[float],
    n_variables: int,
    config: VRCGPConfig,
    rng: np.random.Generator,
) -> list[ExpressionTree]:
    """Generate 1 or 2 candidate offspring via configured GP variation operators."""
    p_cross = max(0.0, float(config.crossover_rate))
    p_sub = max(0.0, float(config.subtree_mut_rate))
    p_pt = max(0.0, float(config.point_mut_rate))
    p_hoist = max(0.0, float(config.hoist_mut_rate))
    rate_sum = p_cross + p_sub + p_pt + p_hoist
    if rate_sum > 1.0:
        p_cross /= rate_sum
        p_sub /= rate_sum
        p_pt /= rate_sum
        p_hoist /= rate_sum

    r = float(rng.random())
    parent1 = tournament_selection(
        population, fitness_scores, tournament_size=config.tournament_size, rng=rng
    )
    if r < p_cross:
        parent2 = tournament_selection(
            population, fitness_scores, tournament_size=config.tournament_size, rng=rng
        )
        c1, c2 = crossover(parent1, parent2, max_depth=config.max_depth, rng=rng)
        return [c1, c2]
    if r < p_cross + p_sub:
        return [
            mutate_subtree(
                parent1, n_variables=n_variables, max_depth=config.max_depth, rng=rng
            )
        ]
    if r < p_cross + p_sub + p_pt:
        return [mutate_point(parent1, n_variables=n_variables, rng=rng)]
    if r < p_cross + p_sub + p_pt + p_hoist:
        return [mutate_hoist(parent1, rng=rng)]
    return [parent1]


def run_vrc_gp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    config: VRCGPConfig,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
) -> dict[str, Any]:
    """Execute VRC-GP (or configured ablation/baseline) on ``(X_train, y_train)``."""
    X_arr = np.asarray(X_train, dtype=np.float64)
    y_arr = np.asarray(y_train, dtype=np.float64).reshape(-1)
    if X_arr.ndim != 2 or X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
        raise ValueError(f"X_train must be a non-empty 2D array, got shape {X_arr.shape}")
    if y_arr.shape[0] != X_arr.shape[0]:
        raise ValueError(
            f"X_train rows ({X_arr.shape[0]}) and y_train length ({y_arr.shape[0]}) must match"
        )
    if config.population_size < 1:
        raise ValueError(f"population_size must be >= 1, got {config.population_size}")
    if config.generations < 0:
        raise ValueError(f"generations must be >= 0, got {config.generations}")
    if config.max_depth < 0:
        raise ValueError(f"max_depth must be >= 0, got {config.max_depth}")

    X_val_arr: np.ndarray | None = None
    y_val_arr: np.ndarray | None = None
    val_std: float | None = None
    if X_val is not None and y_val is not None:
        X_val_arr = np.asarray(X_val, dtype=np.float64)
        y_val_arr = np.asarray(y_val, dtype=np.float64).reshape(-1)
        if X_val_arr.ndim != 2 or X_val_arr.shape[0] != y_val_arr.shape[0]:
            raise ValueError("X_val and y_val shapes must align and X_val must be 2D")
        val_std = float(np.std(y_val_arr))

    t0 = time.perf_counter()
    rng = np.random.default_rng(config.seed)
    n_train, n_variables = X_arr.shape
    y_std = float(np.std(y_arr))

    n_evaluations = 0
    total_repairs = 0
    repair_breakdown: dict[str, int] = {
        "div_zero": 0,
        "domain_sqrt": 0,
        "domain_log": 0,
        "overflow": 0,
    }

    def _repair_and_eval(ind: ExpressionTree) -> tuple[ExpressionTree, float, float]:
        nonlocal n_evaluations, total_repairs
        if config.use_repair:
            work, n_rep, bd, y_pred = repair_tree_with_values(
                ind, X_arr, max_depth=config.max_depth
            )
            total_repairs += n_rep
            _merge_repair_breakdown(repair_breakdown, bd)
            fit, rmse = score_predictions(
                y_pred,
                y_arr,
                tree_size=work.size(),
                y_std=y_std,
                lam=config.complexity_lambda,
                use_complexity=config.use_complexity,
            )
        else:
            work = ind
            fit, rmse = evaluate_fitness(
                work,
                X_arr,
                y_arr,
                y_std=y_std,
                lam=config.complexity_lambda,
                use_complexity=config.use_complexity,
            )
        n_evaluations += 1
        return work, fit, rmse

    # Initial population
    raw_population = initialize_population(
        population_size=config.population_size,
        n_variables=n_variables,
        max_depth=config.max_depth,
        rng=rng,
    )
    population: list[ExpressionTree] = []
    fitness_scores: list[float] = []
    rmse_scores: list[float] = []
    for ind in raw_population:
        eval_ind, fit, rmse = _repair_and_eval(ind)
        population.append(eval_ind)
        fitness_scores.append(fit)
        rmse_scores.append(rmse)

    best_idx = int(np.argmin(fitness_scores))
    best_overall_tree = population[best_idx].copy()
    best_overall_fit = float(fitness_scores[best_idx])
    best_overall_rmse = float(rmse_scores[best_idx])

    history: list[dict[str, Any]] = []

    for gen in range(config.generations):
        next_population: list[ExpressionTree] = []
        next_fitness: list[float] = []
        next_rmse: list[float] = []
        seen_rendered: set[str] = set()

        # Elitism
        k_elites = max(0, min(config.elitism_k, config.population_size))
        if k_elites > 0:
            ranked_indices = np.argsort(np.asarray(fitness_scores, dtype=np.float64))
            for idx in ranked_indices[:k_elites]:
                elite = population[int(idx)].copy()
                next_population.append(elite)
                next_fitness.append(float(fitness_scores[int(idx)]))
                next_rmse.append(float(rmse_scores[int(idx)]))
                seen_rendered.add(elite.render())

        # Fill remaining population slots
        while len(next_population) < config.population_size:
            retries = max(0, int(config.dedup_retries))
            chosen_candidates: list[ExpressionTree] = []

            for attempt in range(retries + 1):
                candidates = _sample_offspring_pair(
                    population, fitness_scores, n_variables, config, rng
                )
                first_rendered = candidates[0].render()
                chosen_candidates = candidates
                if first_rendered not in seen_rendered or attempt == retries:
                    break

            for cand in chosen_candidates:
                if len(next_population) >= config.population_size:
                    break
                eval_cand, fit, rmse = _repair_and_eval(cand)
                next_population.append(eval_cand)
                next_fitness.append(fit)
                next_rmse.append(rmse)
                seen_rendered.add(eval_cand.render())

        population = next_population
        fitness_scores = next_fitness
        rmse_scores = next_rmse

        # Periodic P4 evolutionary mini-batch constant optimization (Nelder-Mead only)
        if (
            config.use_const_opt
            and config.const_opt_interval > 0
            and (gen + 1) % config.const_opt_interval == 0
        ):
            batch_size = min(config.const_opt_batch_size, n_train)
            if batch_size < n_train:
                batch_idx = rng.choice(n_train, size=batch_size, replace=False)
                X_batch = X_arr[batch_idx]
                y_batch = y_arr[batch_idx]
            else:
                X_batch = X_arr
                y_batch = y_arr

            ranked = np.argsort(np.asarray(fitness_scores, dtype=np.float64))
            seen_opt: set[str] = set()
            selected_indices: list[int] = []
            for idx in ranked:
                idx_int = int(idx)
                tree = population[idx_int]
                if len(tree.constant_nodes()) == 0:
                    continue
                rendered = tree.render()
                if rendered in seen_opt:
                    continue
                seen_opt.add(rendered)
                selected_indices.append(idx_int)
                if len(selected_indices) >= config.const_opt_top_k:
                    break

            for idx_int in selected_indices:
                opt_tree = optimize_constants(
                    population[idx_int],
                    X_batch,
                    y_batch,
                    max_iterations=config.const_opt_max_iter,
                    polish=False,
                )
                eval_opt, opt_fit, opt_rmse = _repair_and_eval(opt_tree)
                if opt_fit < fitness_scores[idx_int]:
                    population[idx_int] = eval_opt
                    fitness_scores[idx_int] = opt_fit
                    rmse_scores[idx_int] = opt_rmse

        gen_best_idx = int(np.argmin(fitness_scores))
        gen_best_tree = population[gen_best_idx]
        gen_best_fit = float(fitness_scores[gen_best_idx])
        gen_best_rmse = float(rmse_scores[gen_best_idx])

        if gen_best_fit < best_overall_fit:
            best_overall_tree = gen_best_tree.copy()
            best_overall_fit = gen_best_fit
            best_overall_rmse = gen_best_rmse

        history.append(
            {
                "generation": gen,
                "best_fitness": gen_best_fit,
                "best_rmse": gen_best_rmse,
                "best_size": int(gen_best_tree.size()),
            }
        )

    # Candidate pool for validation tie-breaking (top-5 unique by render)
    pool: list[tuple[ExpressionTree, float, float]] = [
        (t.copy(), float(f), float(r))
        for t, f, r in zip(population, fitness_scores, rmse_scores)
    ]
    pool.append((best_overall_tree.copy(), best_overall_fit, best_overall_rmse))
    pool.sort(key=lambda item: item[1])

    top_candidates: list[tuple[ExpressionTree, float, float]] = []
    seen_pool: set[str] = set()
    for cand_tree, cand_fit, cand_rmse in pool:
        key = cand_tree.render()
        if key in seen_pool:
            continue
        seen_pool.add(key)
        top_candidates.append((cand_tree, cand_fit, cand_rmse))
        if len(top_candidates) >= 5:
            break

    if X_val_arr is not None and y_val_arr is not None and val_std is not None:
        def _val_sort_key(item: tuple[ExpressionTree, float, float]) -> tuple[float, float]:
            cand_tree, cand_fit, _ = item
            v_rmse = calculate_rmse(cand_tree, X_val_arr, y_val_arr)
            if v_rmse >= INVALID_FITNESS:
                return (INVALID_FITNESS, cand_fit)
            v_nrmse = v_rmse / (val_std + 1e-12)
            v_pen = (
                config.complexity_lambda * float(cand_tree.size())
                if config.use_complexity
                else 0.0
            )
            return (v_nrmse + v_pen, cand_fit)

        top_candidates.sort(key=_val_sort_key)

    best_tree, best_fitness, best_train_rmse = top_candidates[0]
    best_val_rmse: float | None = (
        float(calculate_rmse(best_tree, X_val_arr, y_val_arr))
        if X_val_arr is not None and y_val_arr is not None
        else None
    )

    # Final P4 double polish (Powell + Nelder-Mead) strictly on the final winning tree
    if config.use_const_opt and len(best_tree.constant_nodes()) > 0:
        polished_raw = optimize_constants(
            best_tree,
            X_arr,
            y_arr,
            max_iterations=config.final_polish_max_iter,
            polish=True,
        )
        polished_tree, polished_fit, polished_train_rmse = _repair_and_eval(polished_raw)
        polished_val_rmse: float | None = (
            float(calculate_rmse(polished_tree, X_val_arr, y_val_arr))
            if X_val_arr is not None and y_val_arr is not None
            else None
        )
        train_ok = polished_train_rmse <= best_train_rmse and polished_fit <= best_fitness
        val_ok = (
            best_val_rmse is None
            or polished_val_rmse is None
            or polished_val_rmse <= best_val_rmse
        )
        if train_ok and val_ok:
            best_tree = polished_tree
            best_fitness = polished_fit
            best_train_rmse = polished_train_rmse
            best_val_rmse = polished_val_rmse

    runtime_sec = time.perf_counter() - t0
    return {
        "best_tree": best_tree,
        "best_fitness": float(best_fitness),
        "best_train_rmse": float(best_train_rmse),
        "best_val_rmse": best_val_rmse,
        "history": history,
        "n_evaluations": int(n_evaluations),
        "total_repairs": int(total_repairs),
        "repair_breakdown": repair_breakdown,
        "runtime_sec": float(runtime_sec),
    }
