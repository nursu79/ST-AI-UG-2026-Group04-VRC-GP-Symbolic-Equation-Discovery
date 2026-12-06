"""Stage 1 verification tests for deterministic Feynman datasets and ground truth."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import sympy as sp

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLITS_ROOT = PROJECT_ROOT / "data" / "splits" / "feynman"
GROUND_TRUTH_PATH = PROJECT_ROOT / "data" / "evaluation" / "feynman" / "ground_truth.json"

EXPECTED_DATASETS: dict[str, int] = {
    "I.12.1": 2,
    "I.14.3": 3,
    "I.14.4": 2,
    "I.39.1": 2,
    "II.3.24": 2,
    "II.38.14": 2,
}

EXPECTED_SPLIT_COUNTS: dict[str, int] = {
    "train": 7000,
    "validation": 1500,
    "test": 1500,
}

EXPECTED_FILES: tuple[str, ...] = (
    "train.npz",
    "validation.npz",
    "test.npz",
    "split_indices.npz",
    "split_metadata.json",
)


@pytest.mark.parametrize("dataset_name", sorted(EXPECTED_DATASETS))
def test_split_files_exist(dataset_name: str) -> None:
    """Verify all 5 expected files exist in each dataset split directory."""
    dataset_dir = SPLITS_ROOT / dataset_name
    assert dataset_dir.is_dir(), f"Missing dataset split directory: {dataset_dir}"
    for filename in EXPECTED_FILES:
        file_path = dataset_dir / filename
        assert file_path.is_file(), f"Missing expected file: {file_path}"


@pytest.mark.parametrize("dataset_name,n_vars", sorted(EXPECTED_DATASETS.items()))
def test_split_arrays_and_indices_integrity(dataset_name: str, n_vars: int) -> None:
    """Verify shapes, float64 dtypes, finiteness, range [1.0, 5.0], and disjoint indices."""
    dataset_dir = SPLITS_ROOT / dataset_name

    for split_name, expected_n in EXPECTED_SPLIT_COUNTS.items():
        with np.load(dataset_dir / f"{split_name}.npz") as data:
            assert "X" in data and "y" in data
            X, y = data["X"], data["y"]

            assert X.shape == (expected_n, n_vars)
            assert y.shape == (expected_n,)
            assert X.dtype == np.float64
            assert y.dtype == np.float64
            assert np.all(np.isfinite(X))
            assert np.all(np.isfinite(y))
            assert np.all((X >= 1.0) & (X <= 5.0))

    with np.load(dataset_dir / "split_indices.npz") as idx_data:
        train_idx = idx_data["train"]
        val_idx = idx_data["validation"]
        test_idx = idx_data["test"]

        assert len(train_idx) == 7000
        assert len(val_idx) == 1500
        assert len(test_idx) == 1500

        train_set = set(train_idx.tolist())
        val_set = set(val_idx.tolist())
        test_set = set(test_idx.tolist())

        assert train_set.isdisjoint(val_set)
        assert train_set.isdisjoint(test_set)
        assert val_set.isdisjoint(test_set)
        assert train_set | val_set | test_set == set(range(10_000))

    with (dataset_dir / "split_metadata.json").open("r", encoding="utf-8") as fh:
        meta = json.load(fh)
    assert meta["dataset_name"] == dataset_name
    assert meta["random_seed"] == 42
    assert meta["total_samples"] == 10_000
    assert meta["training_samples"] == 7000
    assert meta["validation_samples"] == 1500
    assert meta["test_samples"] == 1500
    assert meta["n_variables"] == n_vars
    assert meta["feature_range"] == [1.0, 5.0]


def test_ground_truth_registry_and_rmse() -> None:
    """Verify ground_truth.json loads cleanly and achieves < 1e-12 RMSE on all splits."""
    assert GROUND_TRUTH_PATH.is_file(), f"Missing ground truth file: {GROUND_TRUTH_PATH}"

    with GROUND_TRUTH_PATH.open("r", encoding="utf-8") as fh:
        ground_truth = json.load(fh)

    assert set(ground_truth.keys()) == set(EXPECTED_DATASETS.keys())

    for dataset_name, n_vars in EXPECTED_DATASETS.items():
        entry = ground_truth[dataset_name]
        for key in (
            "original_equation",
            "sympy_expression",
            "ground_truth_tokens",
            "number_of_variables",
        ):
            assert key in entry, f"Missing key '{key}' for {dataset_name}"

        assert entry["number_of_variables"] == n_vars
        assert isinstance(entry["ground_truth_tokens"], list)
        assert len(entry["ground_truth_tokens"]) > 0

        symbols = [sp.Symbol(f"X_{i}") for i in range(n_vars)]
        expr = sp.sympify(entry["sympy_expression"])
        fn = sp.lambdify(symbols, expr, modules="numpy")

        dataset_dir = SPLITS_ROOT / dataset_name
        for split_name in EXPECTED_SPLIT_COUNTS:
            with np.load(dataset_dir / f"{split_name}.npz") as data:
                X, y = data["X"], data["y"]
                cols = [X[:, i] for i in range(n_vars)]
                y_pred = np.asarray(fn(*cols), dtype=np.float64)
                rmse = float(np.sqrt(np.mean((y_pred - y) ** 2)))
                assert rmse < 1e-12, (
                    f"{dataset_name} ({split_name}) RMSE {rmse:.3e} >= 1e-12"
                )
