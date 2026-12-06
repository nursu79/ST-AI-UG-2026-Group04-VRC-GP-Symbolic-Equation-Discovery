"""Stage 3 CLI experiment runner for VRC-GP, baselines, and ablations.

Enforces strict train/validation/test split hygiene, crash-proof atomic JSON
checkpointing with auto-resume, and guarded SymPy exact symbolic recovery.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import signal
import sys
import threading
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import sympy as sp

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for _path_str in (str(PROJECT_ROOT), str(SRC_ROOT)):
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

from vrc_gp.expression.evaluator import evaluate  # noqa: E402
from vrc_gp.expression.tree import ExpressionTree  # noqa: E402
from vrc_gp.gp.algorithm import config_for_method, run_vrc_gp  # noqa: E402
from vrc_gp.gp.baselines import random_search  # noqa: E402
from vrc_gp.gp.fitness import (  # noqa: E402
    INVALID_FITNESS,
    INVALID_R2,
    _rmse_from_predictions,
    calculate_r2,
)

DATASETS: tuple[str, ...] = (
    "I.12.1",
    "I.14.3",
    "I.14.4",
    "I.39.1",
    "II.3.24",
    "II.38.14",
)

METHODS: tuple[str, ...] = (
    "vrc_gp",
    "plain_gp",
    "random_search",
    "ablation_v1_no_complexity",
    "ablation_v2_no_repair",
    "ablation_v3_no_const_opt",
)

DEFAULT_MAX_DEPTH: dict[str, int] = {
    "vrc_gp": 4,
    "plain_gp": 3,
    "random_search": 4,
    "ablation_v1_no_complexity": 4,
    "ablation_v2_no_repair": 4,
    "ablation_v3_no_const_opt": 4,
}


class _SymPyTimeoutError(TimeoutError):
    """Raised when a SymPy symbolic check exceeds its time budget."""


@contextmanager
def _sympy_timeout(seconds: float = 5.0) -> Iterator[None]:
    """Guard SymPy simplification against hangs on the main Unix thread."""
    use_alarm = (
        seconds > 0.0
        and hasattr(signal, "SIGALRM")
        and hasattr(signal, "setitimer")
        and threading.current_thread() is threading.main_thread()
    )
    if not use_alarm:
        yield
        return

    def _handler(signum: int, frame: Any) -> None:
        raise _SymPyTimeoutError(f"SymPy simplification exceeded {seconds:.1f}s")

    old_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old_handler)


def parse_seeds(seeds_spec: str) -> list[int]:
    """Parse a seed specification like ``'0-29'``, ``'42'``, or ``'0,1,2'``."""
    spec = seeds_spec.strip()
    if not spec:
        raise ValueError("Seed specification cannot be empty")

    seeds: list[int] = []
    seen: set[int] = set()
    for part in spec.split(","):
        token = part.strip()
        if not token:
            raise ValueError(f"Empty token in seed specification: {seeds_spec!r}")
        if "-" in token:
            bounds = token.split("-", maxsplit=1)
            if len(bounds) != 2 or not bounds[0].strip() or not bounds[1].strip():
                raise ValueError(f"Invalid seed range {token!r} in {seeds_spec!r}")
            start = int(bounds[0].strip())
            end = int(bounds[1].strip())
            if end < start:
                raise ValueError(f"Descending seed range {token!r} in {seeds_spec!r}")
            for s in range(start, end + 1):
                if s < 0:
                    raise ValueError(f"Seed must be >= 0, got {s}")
                if s not in seen:
                    seen.add(s)
                    seeds.append(s)
        else:
            s = int(token)
            if s < 0:
                raise ValueError(f"Seed must be >= 0, got {s}")
            if s not in seen:
                seen.add(s)
                seeds.append(s)
    return seeds


def checkpoint_path_for(
    output_dir: Path,
    dataset: str,
    method: str,
    seed: int,
) -> Path:
    """Return canonical checkpoint filename for ``(dataset, method, seed)``."""
    seed_tag = f"{seed:02d}" if seed < 100 else f"{seed}"
    return output_dir / f"{dataset}__{method}__seed{seed_tag}.json"


def is_valid_checkpoint(path: Path) -> bool:
    """Return True iff ``path`` exists and parses as a JSON dict with ``status == 'ok'``."""
    if not path.is_file():
        return False
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return isinstance(data, dict) and data.get("status") == "ok"
    except (OSError, ValueError, TypeError):
        return False


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write ``payload`` to ``path`` atomically via a temporary file + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, allow_nan=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def sanitize_float(value: float, fallback: float = INVALID_FITNESS) -> float:
    """Clamp non-finite floats so output JSON never contains NaN or Inf."""
    fval = float(value)
    if not math.isfinite(fval):
        return float(fallback)
    return fval


def _snap_sympy_floats(expr: sp.Expr) -> sp.Expr:
    """Snap tiny floats (< 1e-8) to 0 and near-integers (< 1e-6) to exact integers."""
    def _replace_float(node: sp.Float) -> sp.Basic:
        val = float(node)
        if not math.isfinite(val):
            return node
        if abs(val) < 1e-8:
            return sp.Integer(0)
        rounded = int(round(val))
        if rounded != 0 and abs(val - rounded) < 1e-6:
            return sp.Integer(rounded)
        return node

    return expr.replace(lambda n: isinstance(n, sp.Float), _replace_float)


def _to_sympy_expr(expr_or_str: Any) -> sp.Expr:
    """Parse a SymPy expression or string (supporting ``square(...)``) into ``sp.Expr``."""
    if isinstance(expr_or_str, sp.Basic):
        return expr_or_str
    if isinstance(expr_or_str, str):
        return sp.sympify(expr_or_str, locals={"square": lambda x: x ** 2})
    raise TypeError(f"Expected SymPy expression or str, got {type(expr_or_str).__name__}")


def safe_sympy_simplify_str(expr: Any, fallback: str) -> str:
    """Return string of simplified SymPy expression with float snapping and timeout guard."""
    try:
        sym_expr = _to_sympy_expr(expr)
        with _sympy_timeout(3.0):
            cleaned = _snap_sympy_floats(sym_expr)
            simplified = sp.simplify(cleaned)
        return str(simplified)
    except Exception:
        return fallback


def check_exact_symbolic_recovery(
    discovered_sympy: Any,
    gt_sympy_str: str,
    tree_size: int,
    test_rmse: float,
    y_test_std: float,
    gt_token_count: int,
    timeout_sec: float = 5.0,
) -> bool:
    """Verify exact symbolic recovery using strict SymPy equivalence or compact pi-ratio checks.

    Condition A: ``sp.simplify(d_clean - gt_expr) == 0`` or ``sp.simplify(d_expr - gt_expr) == 0``.
    Condition B: ``relative_test_rmse < 1e-5`` AND ``tree_size <= max(15, 3 * gt_token_count)``
    AND (``simplify(d_clean / gt_expr)`` is a numeric constant within ``1e-4`` of ``1.0`` OR
    ``simplify(nsimplify(d_clean, [sp.pi], tolerance=1e-4) - gt_expr) == 0``).
    """
    try:
        d_expr = _to_sympy_expr(discovered_sympy)
        gt_expr = _to_sympy_expr(gt_sympy_str)
    except Exception:
        return False

    try:
        with _sympy_timeout(timeout_sec):
            d_clean = _snap_sympy_floats(d_expr)

            # Condition A: exact symbolic equivalence (snapped or raw)
            try:
                if sp.simplify(d_clean - gt_expr) == 0:
                    return True
            except Exception:
                pass
            try:
                if sp.simplify(d_expr - gt_expr) == 0:
                    return True
            except Exception:
                pass

            # Condition B: numerically exact + parsimonious + constant-ratio / pi equivalence
            rel_rmse = float(test_rmse) / (float(y_test_std) + 1e-12)
            size_cap = max(15, 3 * int(gt_token_count))
            if not (math.isfinite(rel_rmse) and rel_rmse < 1e-5 and int(tree_size) <= size_cap):
                return False

            try:
                if gt_expr != 0:
                    ratio = sp.simplify(d_clean / gt_expr)
                    if (
                        len(ratio.free_symbols) == 0
                        and not ratio.has(sp.zoo, sp.oo, -sp.oo, sp.nan)
                    ):
                        ratio_val = complex(ratio.evalf())
                        if (
                            abs(ratio_val.imag) < 1e-9
                            and math.isfinite(ratio_val.real)
                            and abs(ratio_val.real - 1.0) < 1e-4
                        ):
                            return True
            except Exception:
                pass

            try:
                nsimp = sp.nsimplify(d_clean, [sp.pi], tolerance=1e-4)
                if sp.simplify(nsimp - gt_expr) == 0:
                    return True
            except Exception:
                pass
    except _SymPyTimeoutError:
        return False
    except Exception:
        return False

    return False


def load_train_val_splits(
    dataset: str,
    data_root: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load only train and validation splits for ``dataset`` (strict split hygiene)."""
    root = data_root if data_root is not None else PROJECT_ROOT / "data"
    split_dir = root / "splits" / "feynman" / dataset
    with np.load(split_dir / "train.npz") as tr:
        X_train = np.asarray(tr["X"], dtype=np.float64)
        y_train = np.asarray(tr["y"], dtype=np.float64).reshape(-1)
    with np.load(split_dir / "validation.npz") as va:
        X_val = np.asarray(va["X"], dtype=np.float64)
        y_val = np.asarray(va["y"], dtype=np.float64).reshape(-1)
    return X_train, y_train, X_val, y_val


def load_test_and_ground_truth(
    dataset: str,
    data_root: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load test split and ground-truth entry for post-discovery evaluation only."""
    root = data_root if data_root is not None else PROJECT_ROOT / "data"
    split_dir = root / "splits" / "feynman" / dataset
    gt_path = root / "evaluation" / "feynman" / "ground_truth.json"

    with np.load(split_dir / "test.npz") as te:
        X_test = np.asarray(te["X"], dtype=np.float64)
        y_test = np.asarray(te["y"], dtype=np.float64).reshape(-1)
    with gt_path.open("r", encoding="utf-8") as fh:
        gt_registry = json.load(fh)
    return X_test, y_test, gt_registry[dataset]


def sanitize_history(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert raw search history entries into finite JSON-safe records."""
    clean: list[dict[str, Any]] = []
    for entry in history:
        clean.append(
            {
                "generation": int(entry["generation"]),
                "best_fitness": sanitize_float(entry["best_fitness"], INVALID_FITNESS),
                "best_rmse": sanitize_float(entry["best_rmse"], INVALID_FITNESS),
                "best_size": int(entry["best_size"]),
            }
        )
    return clean


def evaluate_tree_splits(
    tree: ExpressionTree,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, float]:
    """Compute finite RMSE and R^2 on train, validation, and test splits."""
    metrics: dict[str, float] = {}
    for split_name, X_split, y_split in (
        ("train", X_train, y_train),
        ("val", X_val, y_val),
        ("test", X_test, y_test),
    ):
        y_pred = evaluate(tree, X_split)
        metrics[f"{split_name}_rmse"] = sanitize_float(
            _rmse_from_predictions(y_pred, y_split), INVALID_FITNESS
        )
        metrics[f"{split_name}_r2"] = sanitize_float(
            calculate_r2(y_split, y_pred), INVALID_R2
        )
    return metrics


def run_single_experiment(
    dataset: str,
    method: str,
    seed: int,
    output_dir: Path,
    pop_size: int = 100,
    generations: int = 80,
    max_depth: int | None = None,
    force: bool = False,
    data_root: Path | None = None,
) -> tuple[Path, bool]:
    """Run one ``(dataset, method, seed)`` job with auto-resume and atomic save.

    Returns ``(output_path, skipped)``.
    """
    out_path = checkpoint_path_for(output_dir, dataset, method, seed)
    if not force and is_valid_checkpoint(out_path):
        return out_path, True

    # Strict Split Hygiene: only train & validation are loaded for search
    X_train, y_train, X_val, y_val = load_train_val_splits(dataset, data_root=data_root)

    effective_max_depth = (
        int(max_depth) if max_depth is not None else DEFAULT_MAX_DEPTH[method]
    )

    if method == "random_search":
        n_evals = int(pop_size) * int(generations)
        hyperparams: dict[str, Any] = {
            "method": method,
            "pop_size": int(pop_size),
            "generations": int(generations),
            "n_evaluations": n_evals,
            "max_depth": effective_max_depth,
            "seed": int(seed),
        }
        search_res = random_search(
            X_train=X_train,
            y_train=y_train,
            n_evaluations=n_evals,
            max_depth=effective_max_depth,
            seed=int(seed),
            X_val=X_val,
            y_val=y_val,
            generations=int(generations),
        )
    else:
        cfg_kwargs: dict[str, Any] = {
            "population_size": int(pop_size),
            "generations": int(generations),
            "seed": int(seed),
        }
        if max_depth is not None:
            cfg_kwargs["max_depth"] = effective_max_depth
        cfg = config_for_method(method, **cfg_kwargs)
        hyperparams = {
            "method": cfg.method,
            "population_size": int(cfg.population_size),
            "generations": int(cfg.generations),
            "max_depth": int(cfg.max_depth),
            "tournament_size": int(cfg.tournament_size),
            "elitism_k": int(cfg.elitism_k),
            "crossover_rate": float(cfg.crossover_rate),
            "subtree_mut_rate": float(cfg.subtree_mut_rate),
            "point_mut_rate": float(cfg.point_mut_rate),
            "hoist_mut_rate": float(cfg.hoist_mut_rate),
            "complexity_lambda": float(cfg.complexity_lambda),
            "use_complexity": bool(cfg.use_complexity),
            "use_repair": bool(cfg.use_repair),
            "use_const_opt": bool(cfg.use_const_opt),
            "seed": int(cfg.seed),
        }
        search_res = run_vrc_gp(
            X_train=X_train,
            y_train=y_train,
            config=cfg,
            X_val=X_val,
            y_val=y_val,
        )

    best_tree: ExpressionTree = search_res["best_tree"]

    # Post-discovery evaluation ONLY: now load test.npz and ground_truth.json
    X_test, y_test, gt_entry = load_test_and_ground_truth(dataset, data_root=data_root)
    split_metrics = evaluate_tree_splits(
        best_tree, X_train, y_train, X_val, y_val, X_test, y_test
    )

    rendered = best_tree.render()
    try:
        sympy_expr = best_tree.to_sympy()
    except Exception:
        sympy_expr = rendered

    sympy_simplified_str = safe_sympy_simplify_str(sympy_expr, fallback=rendered)
    tree_size = int(best_tree.size())
    tree_depth = int(best_tree.depth())
    y_test_std = float(np.std(y_test))
    exact_recovery = check_exact_symbolic_recovery(
        discovered_sympy=sympy_expr,
        gt_sympy_str=str(gt_entry["sympy_expression"]),
        tree_size=tree_size,
        test_rmse=split_metrics["test_rmse"],
        y_test_std=y_test_std,
        gt_token_count=len(gt_entry["ground_truth_tokens"]),
    )

    repair_bd = {
        str(k): int(v) for k, v in search_res["repair_breakdown"].items()
    }
    payload: dict[str, Any] = {
        "status": "ok",
        "dataset": dataset,
        "method": method,
        "seed": int(seed),
        "hyperparameters": hyperparams,
        "runtime_sec": sanitize_float(search_res["runtime_sec"], 0.0),
        "n_evaluations": int(search_res["n_evaluations"]),
        "total_repairs": int(search_res["total_repairs"]),
        "repair_breakdown": repair_bd,
        "train_rmse": split_metrics["train_rmse"],
        "val_rmse": split_metrics["val_rmse"],
        "test_rmse": split_metrics["test_rmse"],
        "train_r2": split_metrics["train_r2"],
        "val_r2": split_metrics["val_r2"],
        "test_r2": split_metrics["test_r2"],
        "tree_size": tree_size,
        "tree_depth": tree_depth,
        "discovered_equation": rendered,
        "sympy_simplified": sympy_simplified_str,
        "exact_symbolic_recovery": bool(exact_recovery),
        "convergence_history": sanitize_history(search_res["history"]),
    }

    atomic_write_json(out_path, payload)
    return out_path, False


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for ``run_experiment.py``."""
    parser = argparse.ArgumentParser(
        description="Run Stage 3 VRC-GP, baseline, and ablation experiments."
    )
    parser.add_argument(
        "--dataset",
        choices=[*DATASETS, "all"],
        default="all",
        help="Target Feynman dataset name or 'all'.",
    )
    parser.add_argument(
        "--method",
        choices=[*METHODS, "all"],
        default="all",
        help="Method to execute or 'all'.",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="0-29",
        help="Seed specification, e.g. '0-29', '42', or '0,1,2'.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/raw"),
        help="Directory for atomic per-run JSON checkpoints.",
    )
    parser.add_argument(
        "--pop-size",
        type=int,
        default=100,
        help="Population size (also scales random_search n_evaluations = pop_size * generations).",
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=80,
        help="Number of evolutionary generations.",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=None,
        help="Optional override for max tree depth (defaults: 3 for plain_gp, 4 otherwise).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Worker process count (0 = auto-detect all CPU cores, 1 = sequential).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run jobs even if a valid checkpoint JSON already exists.",
    )
    return parser


def resolve_workers(workers: int) -> int:
    """Resolve ``--workers`` count (``0`` auto-detects CPU count, ``>= 1`` is explicit)."""
    if workers < 0:
        raise ValueError(f"--workers must be >= 0, got {workers}")
    if workers == 0:
        return max(1, os.cpu_count() or 1)
    return int(workers)


def _run_job_tuple(
    job: tuple[str, str, int, Path, int, int, int | None, bool, Path | None],
) -> tuple[str, str, int, Path, bool]:
    """Picklable top-level worker entrypoint for ``ProcessPoolExecutor``."""
    dataset, method, seed, output_dir, pop_size, generations, max_depth, force, data_root = job
    out_path, skipped = run_single_experiment(
        dataset=dataset,
        method=method,
        seed=seed,
        output_dir=output_dir,
        pop_size=pop_size,
        generations=generations,
        max_depth=max_depth,
        force=force,
        data_root=data_root,
    )
    return dataset, method, seed, out_path, skipped


def run_batch_experiments(
    datasets: Sequence[str],
    methods: Sequence[str],
    seeds: Sequence[int],
    output_dir: Path,
    pop_size: int = 100,
    generations: int = 80,
    max_depth: int | None = None,
    force: bool = False,
    workers: int = 1,
    data_root: Path | None = None,
) -> list[tuple[Path, bool]]:
    """Run a batch of ``(dataset, method, seed)`` experiments sequentially or in parallel."""
    effective_workers = resolve_workers(workers)
    output_dir.mkdir(parents=True, exist_ok=True)

    total = len(datasets) * len(methods) * len(seeds)
    results: list[tuple[Path, bool]] = []
    completed = 0

    if effective_workers == 1:
        for dataset in datasets:
            for method in methods:
                for seed in seeds:
                    completed += 1
                    out_path, skipped = run_single_experiment(
                        dataset=dataset,
                        method=method,
                        seed=seed,
                        output_dir=output_dir,
                        pop_size=pop_size,
                        generations=generations,
                        max_depth=max_depth,
                        force=force,
                        data_root=data_root,
                    )
                    tag = "SKIP" if skipped else "DONE"
                    print(
                        f"[{completed}/{total}] {tag} {dataset} {method} seed={seed} -> {out_path}"
                    )
                    results.append((out_path, skipped))
        return results

    pending_jobs: list[tuple[str, str, int, Path, int, int, int | None, bool, Path | None]] = []
    for dataset in datasets:
        for method in methods:
            for seed in seeds:
                out_path = checkpoint_path_for(output_dir, dataset, method, seed)
                if not force and is_valid_checkpoint(out_path):
                    completed += 1
                    print(
                        f"[{completed}/{total}] SKIP {dataset} {method} seed={seed} -> {out_path}"
                    )
                    results.append((out_path, True))
                else:
                    pending_jobs.append(
                        (
                            dataset,
                            method,
                            seed,
                            output_dir,
                            pop_size,
                            generations,
                            max_depth,
                            force,
                            data_root,
                        )
                    )

    if pending_jobs:
        pool_size = min(effective_workers, len(pending_jobs))
        with concurrent.futures.ProcessPoolExecutor(max_workers=pool_size) as executor:
            futures = [executor.submit(_run_job_tuple, job) for job in pending_jobs]
            for fut in concurrent.futures.as_completed(futures):
                dataset, method, seed, out_path, skipped = fut.result()
                completed += 1
                tag = "SKIP" if skipped else "DONE"
                print(
                    f"[{completed}/{total}] {tag} {dataset} {method} seed={seed} -> {out_path}"
                )
                results.append((out_path, skipped))

    return results


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    datasets = list(DATASETS) if args.dataset == "all" else [args.dataset]
    methods = list(METHODS) if args.method == "all" else [args.method]
    seeds = parse_seeds(args.seeds)

    run_batch_experiments(
        datasets=datasets,
        methods=methods,
        seeds=seeds,
        output_dir=Path(args.output_dir),
        pop_size=args.pop_size,
        generations=args.generations,
        max_depth=args.max_depth,
        force=args.force,
        workers=args.workers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
