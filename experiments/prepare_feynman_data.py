"""Deterministic Feynman benchmark dataset generator for Stage 1.

Generates the six Feynman symbolic regression datasets over [1.0, 5.0] with
10,000 samples each, partitioned deterministically (seed=42) into 70% train
(7,000), 15% validation (1,500), and 15% test (1,500) splits, and persists
ground-truth symbolic metadata to ``data/evaluation/feynman/ground_truth.json``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

RANDOM_SEED: int = 42
TOTAL_SAMPLES: int = 10_000
TRAIN_RATIO: float = 0.70
VALIDATION_RATIO: float = 0.15
TEST_RATIO: float = 0.15
FEATURE_RANGE: list[float] = [1.0, 5.0]


@dataclass(frozen=True)
class FeynmanSpec:
    """Specification for a single Feynman symbolic regression benchmark."""

    name: str
    original_equation: str
    sympy_expression: str
    ground_truth_tokens: list[str]
    number_of_variables: int
    evaluator: Callable[[np.ndarray], np.ndarray]


FEYNMAN_SPECS: tuple[FeynmanSpec, ...] = (
    FeynmanSpec(
        name="I.12.1",
        original_equation="F = mu * N_n",
        sympy_expression="X_0 * X_1",
        ground_truth_tokens=["*", "X_0", "X_1"],
        number_of_variables=2,
        evaluator=lambda X: X[:, 0] * X[:, 1],
    ),
    FeynmanSpec(
        name="I.14.3",
        original_equation="U = m * g * z",
        sympy_expression="X_0 * X_1 * X_2",
        ground_truth_tokens=["*", "X_0", "*", "X_1", "X_2"],
        number_of_variables=3,
        evaluator=lambda X: X[:, 0] * X[:, 1] * X[:, 2],
    ),
    FeynmanSpec(
        name="I.14.4",
        original_equation="U = 0.5 * k_spring * x^2",
        sympy_expression="0.5 * X_0 * (X_1 ** 2)",
        ground_truth_tokens=["*", "0.5", "*", "X_0", "**", "X_1", "2"],
        number_of_variables=2,
        evaluator=lambda X: 0.5 * X[:, 0] * (X[:, 1] ** 2),
    ),
    FeynmanSpec(
        name="I.39.1",
        original_equation="E = 1.5 * p * V",
        sympy_expression="1.5 * X_0 * X_1",
        ground_truth_tokens=["*", "1.5", "*", "X_0", "X_1"],
        number_of_variables=2,
        evaluator=lambda X: 1.5 * X[:, 0] * X[:, 1],
    ),
    FeynmanSpec(
        name="II.3.24",
        original_equation="F_E = P / (4 * pi * r^2)",
        sympy_expression="X_0 / (4 * pi * (X_1 ** 2))",
        ground_truth_tokens=["/", "X_0", "*", "4", "*", "pi", "**", "X_1", "2"],
        number_of_variables=2,
        evaluator=lambda X: X[:, 0] / (4.0 * np.pi * (X[:, 1] ** 2)),
    ),
    FeynmanSpec(
        name="II.38.14",
        original_equation="mu_S = Y / (2 * (1 + sigma))",
        sympy_expression="X_0 / (2.0 * (1.0 + X_1))",
        ground_truth_tokens=["/", "X_0", "*", "2.0", "+", "1.0", "X_1"],
        number_of_variables=2,
        evaluator=lambda X: X[:, 0] / (2.0 * (1.0 + X[:, 1])),
    ),
)


def generate_dataset_splits(
    spec: FeynmanSpec,
    splits_root: Path,
    seed: int = RANDOM_SEED,
) -> dict[str, object]:
    """Generate and persist deterministic train/validation/test splits for one dataset.

    Args:
        spec: Benchmark specification defining variables and target equation.
        splits_root: Base directory under which ``<spec.name>/`` is created.
        seed: Random seed controlling feature sampling and split permutation.

    Returns:
        Dictionary of split metadata written to ``split_metadata.json``.
    """
    rng = np.random.default_rng(seed)

    X = rng.uniform(
        low=FEATURE_RANGE[0],
        high=FEATURE_RANGE[1],
        size=(TOTAL_SAMPLES, spec.number_of_variables),
    ).astype(np.float64)
    y = np.asarray(spec.evaluator(X), dtype=np.float64)

    n_train = int(round(TOTAL_SAMPLES * TRAIN_RATIO))
    n_val = int(round(TOTAL_SAMPLES * VALIDATION_RATIO))
    n_test = TOTAL_SAMPLES - n_train - n_val

    perm = rng.permutation(TOTAL_SAMPLES)
    train_idx = perm[:n_train]
    val_idx = perm[n_train : n_train + n_val]
    test_idx = perm[n_train + n_val :]

    dataset_dir = splits_root / spec.name
    dataset_dir.mkdir(parents=True, exist_ok=True)

    np.savez(dataset_dir / "train.npz", X=X[train_idx], y=y[train_idx])
    np.savez(dataset_dir / "validation.npz", X=X[val_idx], y=y[val_idx])
    np.savez(dataset_dir / "test.npz", X=X[test_idx], y=y[test_idx])
    np.savez(
        dataset_dir / "split_indices.npz",
        train=train_idx,
        validation=val_idx,
        test=test_idx,
    )

    metadata: dict[str, object] = {
        "dataset_name": spec.name,
        "split_method": "random permutation",
        "random_seed": seed,
        "total_samples": TOTAL_SAMPLES,
        "training_samples": n_train,
        "validation_samples": n_val,
        "test_samples": n_test,
        "training_ratio": TRAIN_RATIO,
        "validation_ratio": VALIDATION_RATIO,
        "test_ratio": TEST_RATIO,
        "n_variables": spec.number_of_variables,
        "feature_range": list(FEATURE_RANGE),
    }

    with (dataset_dir / "split_metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)
        fh.write("\n")

    return metadata


def build_ground_truth_registry(specs: tuple[FeynmanSpec, ...]) -> dict[str, dict[str, object]]:
    """Construct ground-truth metadata dictionary keyed by dataset name."""
    return {
        spec.name: {
            "original_equation": spec.original_equation,
            "sympy_expression": spec.sympy_expression,
            "ground_truth_tokens": spec.ground_truth_tokens,
            "number_of_variables": spec.number_of_variables,
        }
        for spec in specs
    }


def prepare_all_feynman_data(project_root: Path | None = None) -> None:
    """Generate all Feynman dataset splits and persist ground-truth metadata."""
    root = project_root if project_root is not None else Path(__file__).resolve().parents[1]
    splits_root = root / "data" / "splits" / "feynman"
    eval_dir = root / "data" / "evaluation" / "feynman"
    eval_dir.mkdir(parents=True, exist_ok=True)

    for spec in FEYNMAN_SPECS:
        metadata = generate_dataset_splits(spec=spec, splits_root=splits_root, seed=RANDOM_SEED)
        print(
            f"Prepared {spec.name}: "
            f"train={metadata['training_samples']}, "
            f"val={metadata['validation_samples']}, "
            f"test={metadata['test_samples']}, "
            f"n_vars={metadata['n_variables']}"
        )

    ground_truth = build_ground_truth_registry(FEYNMAN_SPECS)
    gt_path = eval_dir / "ground_truth.json"
    with gt_path.open("w", encoding="utf-8") as fh:
        json.dump(ground_truth, fh, indent=2)
        fh.write("\n")
    print(f"Saved ground truth metadata to {gt_path}")


if __name__ == "__main__":
    prepare_all_feynman_data()
