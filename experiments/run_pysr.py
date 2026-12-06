"""Stage 3 external PySR benchmark runner (isolated outside ``src/vrc_gp``).

Lazily imports ``pysr.PySRRegressor`` inside ``run_single_pysr`` so this module
can be imported, inspected, and syntax-checked locally without PySR/Julia.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import sympy as sp

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for _path_str in (str(PROJECT_ROOT), str(SRC_ROOT)):
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

from experiments.run_experiment import (  # noqa: E402
    DATASETS,
    atomic_write_json,
    check_exact_symbolic_recovery,
    checkpoint_path_for,
    is_valid_checkpoint,
    load_test_and_ground_truth,
    load_train_val_splits,
    parse_seeds,
    safe_sympy_simplify_str,
    sanitize_float,
)
from vrc_gp.gp.fitness import (  # noqa: E402
    INVALID_FITNESS,
    INVALID_R2,
    _rmse_from_predictions,
    calculate_r2,
)

PYSR_BINARY_OPERATORS: list[str] = ["+", "-", "*", "/"]
PYSR_UNARY_OPERATORS: list[str] = ["square", "sqrt", "log"]


def get_pysr_kwargs(
    seed: int,
    niterations: int = 80,
    populations: int = 15,
    population_size: int = 50,
    maxsize: int = 15,
) -> dict[str, Any]:
    """Build deterministic serial ``PySRRegressor`` configuration kwargs."""
    return {
        "niterations": int(niterations),
        "populations": int(populations),
        "population_size": int(population_size),
        "binary_operators": list(PYSR_BINARY_OPERATORS),
        "unary_operators": list(PYSR_UNARY_OPERATORS),
        "maxsize": int(maxsize),
        "deterministic": True,
        "parallelism": "serial",
        "random_state": int(seed),
        "procs": 0,
        "progress": False,
    }


def _normalize_pysr_symbols(expr: sp.Expr) -> sp.Expr:
    """Normalize default ``x0, x1, ...`` PySR symbols to ``X_0, X_1, ...``."""
    subs_map: dict[sp.Symbol, sp.Symbol] = {}
    for sym in expr.free_symbols:
        match = re.fullmatch(r"x(\d+)", sym.name)
        if match:
            subs_map[sym] = sp.Symbol(f"X_{match.group(1)}")
    return expr.subs(subs_map) if subs_map else expr


def _sympy_tree_stats(expr: sp.Expr) -> tuple[int, int]:
    """Compute ``(node_count, max_depth)`` of a SymPy expression AST."""
    if not isinstance(expr, sp.Basic) or not expr.args:
        return 1, 0
    child_stats = [_sympy_tree_stats(arg) for arg in expr.args]
    size = 1 + sum(s for s, _ in child_stats)
    depth = 1 + max(d for _, d in child_stats)
    return size, depth


def _safe_predict(model: Any, X: np.ndarray) -> np.ndarray:
    """Run ``model.predict(X)`` safely, returning finite-checked 1D float64 predictions."""
    try:
        with np.errstate(all="ignore"):
            preds = np.asarray(model.predict(X), dtype=np.float64).reshape(-1)
        return preds
    except Exception:
        return np.full(X.shape[0], np.nan, dtype=np.float64)


def run_single_pysr(
    dataset: str,
    seed: int,
    output_dir: Path,
    niterations: int = 80,
    populations: int = 15,
    population_size: int = 50,
    maxsize: int = 15,
    force: bool = False,
    data_root: Path | None = None,
) -> tuple[Path, bool]:
    """Run PySR on one ``(dataset, seed)`` with auto-resume and atomic JSON save."""
    out_path = checkpoint_path_for(output_dir, dataset, "pysr", seed)
    if not force and is_valid_checkpoint(out_path):
        return out_path, True

    # Lazy import so local test/CLI inspection does not require PySR/Julia
    from pysr import PySRRegressor

    # Strict Split Hygiene: load only train & validation before fit()
    X_train, y_train, X_val, y_val = load_train_val_splits(dataset, data_root=data_root)

    pysr_kwargs = get_pysr_kwargs(
        seed=seed,
        niterations=niterations,
        populations=populations,
        population_size=population_size,
        maxsize=maxsize,
    )
    try:
        model = PySRRegressor(**pysr_kwargs)
    except TypeError:
        # Fallback in case newer PySR drops deprecated 'procs' when parallelism='serial'
        fallback_kwargs = {k: v for k, v in pysr_kwargs.items() if k != "procs"}
        model = PySRRegressor(**fallback_kwargs)

    variable_names = [f"X_{i}" for i in range(X_train.shape[1])]
    t0 = time.perf_counter()
    try:
        model.fit(X_train, y_train, variable_names=variable_names)
    except TypeError:
        model.fit(X_train, y_train)
    runtime_sec = time.perf_counter() - t0

    raw_sympy = model.sympy()
    sympy_expr = _normalize_pysr_symbols(
        raw_sympy if isinstance(raw_sympy, sp.Basic) else sp.sympify(str(raw_sympy))
    )

    # Post-discovery evaluation ONLY: now load test.npz and ground_truth.json
    X_test, y_test, gt_entry = load_test_and_ground_truth(dataset, data_root=data_root)

    split_metrics: dict[str, float] = {}
    for split_name, X_split, y_split in (
        ("train", X_train, y_train),
        ("val", X_val, y_val),
        ("test", X_test, y_test),
    ):
        y_pred = _safe_predict(model, X_split)
        split_metrics[f"{split_name}_rmse"] = sanitize_float(
            _rmse_from_predictions(y_pred, y_split), INVALID_FITNESS
        )
        split_metrics[f"{split_name}_r2"] = sanitize_float(
            calculate_r2(y_split, y_pred), INVALID_R2
        )

    sym_size, tree_depth = _sympy_tree_stats(sympy_expr)
    tree_size = sym_size
    discovered_eq = str(sympy_expr)
    if hasattr(model, "get_best"):
        try:
            best_row = model.get_best()
            if isinstance(best_row, dict) or hasattr(best_row, "__getitem__"):
                if "complexity" in best_row:
                    tree_size = int(best_row["complexity"])
                if "equation" in best_row and best_row["equation"] is not None:
                    discovered_eq = str(best_row["equation"])
        except Exception:
            pass

    sympy_simplified_str = safe_sympy_simplify_str(sympy_expr, fallback=str(sympy_expr))
    y_test_std = float(np.std(y_test))
    exact_recovery = check_exact_symbolic_recovery(
        discovered_sympy=sympy_expr,
        gt_sympy_str=str(gt_entry["sympy_expression"]),
        tree_size=tree_size,
        test_rmse=split_metrics["test_rmse"],
        y_test_std=y_test_std,
        gt_token_count=len(gt_entry["ground_truth_tokens"]),
    )

    payload: dict[str, Any] = {
        "status": "ok",
        "dataset": dataset,
        "method": "pysr",
        "seed": int(seed),
        "hyperparameters": pysr_kwargs,
        "runtime_sec": sanitize_float(runtime_sec, 0.0),
        "n_evaluations": int(niterations) * int(populations) * int(population_size),
        "total_repairs": 0,
        "repair_breakdown": {
            "div_zero": 0,
            "domain_sqrt": 0,
            "domain_log": 0,
            "overflow": 0,
        },
        "train_rmse": split_metrics["train_rmse"],
        "val_rmse": split_metrics["val_rmse"],
        "test_rmse": split_metrics["test_rmse"],
        "train_r2": split_metrics["train_r2"],
        "val_r2": split_metrics["val_r2"],
        "test_r2": split_metrics["test_r2"],
        "tree_size": int(tree_size),
        "tree_depth": int(tree_depth),
        "discovered_equation": discovered_eq,
        "sympy_simplified": sympy_simplified_str,
        "exact_symbolic_recovery": bool(exact_recovery),
        "convergence_history": [],
    }

    atomic_write_json(out_path, payload)
    return out_path, False


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for ``run_pysr.py``."""
    parser = argparse.ArgumentParser(
        description="Run Stage 3 PySR baseline benchmark."
    )
    parser.add_argument(
        "--dataset",
        choices=[*DATASETS, "all"],
        default="all",
        help="Target Feynman dataset name or 'all'.",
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
        "--niterations",
        type=int,
        default=80,
        help="Number of PySR iterations.",
    )
    parser.add_argument(
        "--populations",
        type=int,
        default=15,
        help="Number of PySR populations.",
    )
    parser.add_argument(
        "--population-size",
        type=int,
        default=50,
        help="Individuals per PySR population.",
    )
    parser.add_argument(
        "--maxsize",
        type=int,
        default=15,
        help="Maximum PySR expression complexity.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run jobs even if a valid checkpoint JSON already exists.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    datasets = list(DATASETS) if args.dataset == "all" else [args.dataset]
    seeds = parse_seeds(args.seeds)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    total = len(datasets) * len(seeds)
    completed = 0
    for dataset in datasets:
        for seed in seeds:
            completed += 1
            out_path, skipped = run_single_pysr(
                dataset=dataset,
                seed=seed,
                output_dir=output_dir,
                niterations=args.niterations,
                populations=args.populations,
                population_size=args.population_size,
                maxsize=args.maxsize,
                force=args.force,
            )
            tag = "SKIP" if skipped else "DONE"
            print(f"[{completed}/{total}] {tag} {dataset} pysr seed={seed} -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
