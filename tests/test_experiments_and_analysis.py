"""Tests for Stage 3 experiment runners, Stage 4 analysis, and Colab notebooks."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import sympy as sp

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for _path_str in (str(PROJECT_ROOT), str(SRC_ROOT)):
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

from experiments.analyze_results import (  # noqa: E402
    load_raw_results,
    run_analysis,
    safe_wilcoxon,
)
from experiments.run_experiment import (  # noqa: E402
    check_exact_symbolic_recovery,
    checkpoint_path_for,
    parse_seeds,
    resolve_workers,
    run_single_experiment,
)
from experiments.run_pysr import (  # noqa: E402
    get_pysr_kwargs,
    run_single_pysr,
)

REQUIRED_JSON_KEYS: set[str] = {
    "status",
    "dataset",
    "method",
    "seed",
    "hyperparameters",
    "runtime_sec",
    "n_evaluations",
    "total_repairs",
    "repair_breakdown",
    "train_rmse",
    "val_rmse",
    "test_rmse",
    "train_r2",
    "val_r2",
    "test_r2",
    "tree_size",
    "tree_depth",
    "discovered_equation",
    "sympy_simplified",
    "exact_symbolic_recovery",
    "convergence_history",
}


def test_check_exact_symbolic_recovery_cases() -> None:
    """Verify exact symbolic recovery rules across Feynman equations and negative cases."""
    gt_path = PROJECT_ROOT / "data" / "evaluation" / "feynman" / "ground_truth.json"
    with gt_path.open("r", encoding="utf-8") as fh:
        gt = json.load(fh)

    # 1. I.12.1: X_1 * X_0 -> True
    assert check_exact_symbolic_recovery(
        discovered_sympy="X_1 * X_0",
        gt_sympy_str=gt["I.12.1"]["sympy_expression"],
        tree_size=3,
        test_rmse=0.0,
        y_test_std=3.4,
        gt_token_count=len(gt["I.12.1"]["ground_truth_tokens"]),
    )

    # 2. I.14.4: ((1.22e-11 - X_0*X_1) / (square(1.414213562372) / (6.42e-12 - X_1))) -> True
    assert check_exact_symbolic_recovery(
        discovered_sympy="((1.22e-11 - X_0*X_1) / (square(1.414213562372) / (6.42e-12 - X_1)))",
        gt_sympy_str=gt["I.14.4"]["sympy_expression"],
        tree_size=11,
        test_rmse=1e-11,
        y_test_std=10.5,
        gt_token_count=len(gt["I.14.4"]["ground_truth_tokens"]),
    )

    # 3. II.3.24: 1/(4*pi) float approximation with test_rmse=6.87e-18 -> True
    assert check_exact_symbolic_recovery(
        discovered_sympy="((0.07957747154594767 / square(X_1)) * X_0)",
        gt_sympy_str=gt["II.3.24"]["sympy_expression"],
        tree_size=6,
        test_rmse=6.87e-18,
        y_test_std=0.08,
        gt_token_count=len(gt["II.3.24"]["ground_truth_tokens"]),
    )

    # 4. I.39.1 bad approximation -> False
    assert not check_exact_symbolic_recovery(
        discovered_sympy="log(0.2*X_0) + sqrt(X_0)*X_1 + X_0*X_1",
        gt_sympy_str=gt["I.39.1"]["sympy_expression"],
        tree_size=11,
        test_rmse=0.4848,
        y_test_std=5.1,
        gt_token_count=len(gt["I.39.1"]["ground_truth_tokens"]),
    )

    # 5. Bloated polynomial approximation (size=25 > max(15, 3*3)=15) even with low residual -> False
    assert not check_exact_symbolic_recovery(
        discovered_sympy="X_0 * X_1 + 1e-7 * (X_0**4 - X_1**3 + X_0**2)",
        gt_sympy_str=gt["I.12.1"]["sympy_expression"],
        tree_size=25,
        test_rmse=1e-9,
        y_test_std=3.4,
        gt_token_count=len(gt["I.12.1"]["ground_truth_tokens"]),
    )


def test_parse_seeds_and_checkpoint_naming(tmp_path: Path) -> None:
    """Verify seed range parsing and canonical checkpoint filename formatting."""
    assert parse_seeds("0-29") == list(range(30))
    assert parse_seeds("42") == [42]
    assert parse_seeds("0,1,2") == [0, 1, 2]
    assert parse_seeds("0-1,5,3-4") == [0, 1, 5, 3, 4]

    assert checkpoint_path_for(tmp_path, "I.12.1", "vrc_gp", 0).name == "I.12.1__vrc_gp__seed00.json"
    assert checkpoint_path_for(tmp_path, "I.12.1", "vrc_gp", 29).name == "I.12.1__vrc_gp__seed29.json"
    assert checkpoint_path_for(tmp_path, "I.12.1", "vrc_gp", 100).name == "I.12.1__vrc_gp__seed100.json"


def test_run_experiment_cli_e2e_and_auto_resume(tmp_path: Path) -> None:
    """Run CLI end-to-end on I.12.1, validate JSON schema, atomic save, and auto-resume."""
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "experiments" / "run_experiment.py"),
        "--dataset",
        "I.12.1",
        "--method",
        "vrc_gp",
        "--seeds",
        "0-1",
        "--pop-size",
        "20",
        "--generations",
        "10",
        "--output-dir",
        str(tmp_path),
    ]
    proc1 = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, check=False)
    assert proc1.returncode == 0, f"stderr:\n{proc1.stderr}\nstdout:\n{proc1.stdout}"

    # Verify outputs and absence of leftover .tmp files
    assert list(tmp_path.glob("*.tmp")) == []
    p0 = tmp_path / "I.12.1__vrc_gp__seed00.json"
    p1 = tmp_path / "I.12.1__vrc_gp__seed01.json"
    assert p0.is_file() and p1.is_file()

    for seed, path in ((0, p0), (1, p1)):
        data = json.loads(path.read_text(encoding="utf-8"))
        assert REQUIRED_JSON_KEYS.issubset(data.keys())
        assert data["status"] == "ok"
        assert data["dataset"] == "I.12.1"
        assert data["method"] == "vrc_gp"
        assert data["seed"] == seed
        assert data["hyperparameters"]["max_depth"] == 4
        assert len(data["convergence_history"]) == 10
        assert all(
            math.isfinite(float(data[k]))
            for k in (
                "runtime_sec",
                "train_rmse",
                "val_rmse",
                "test_rmse",
                "train_r2",
                "val_r2",
                "test_r2",
            )
        )

    # Re-run without --force: both checkpoints must be skipped (mtime unchanged)
    mtime0_before = p0.stat().st_mtime_ns
    mtime1_before = p1.stat().st_mtime_ns
    proc2 = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, check=False)
    assert proc2.returncode == 0
    assert "SKIP" in proc2.stdout
    assert p0.stat().st_mtime_ns == mtime0_before
    assert p1.stat().st_mtime_ns == mtime1_before

    # Corrupt seed01 and re-run without --force: seed00 skipped, seed01 re-executed
    p1.write_text("{corrupt json", encoding="utf-8")
    proc3 = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, check=False)
    assert proc3.returncode == 0
    assert p0.stat().st_mtime_ns == mtime0_before
    repaired = json.loads(p1.read_text(encoding="utf-8"))
    assert repaired["status"] == "ok"


def test_run_experiment_plain_gp_and_random_search_defaults(tmp_path: Path) -> None:
    """Verify method default depths (3 for plain_gp, 4 for random_search) and eval counts."""
    out_plain, skipped_plain = run_single_experiment(
        dataset="I.12.1",
        method="plain_gp",
        seed=0,
        output_dir=tmp_path,
        pop_size=12,
        generations=5,
    )
    assert not skipped_plain
    plain_data = json.loads(out_plain.read_text(encoding="utf-8"))
    assert plain_data["hyperparameters"]["max_depth"] == 3
    assert plain_data["tree_depth"] <= 3
    assert len(plain_data["convergence_history"]) == 5

    out_rs, skipped_rs = run_single_experiment(
        dataset="I.12.1",
        method="random_search",
        seed=0,
        output_dir=tmp_path,
        pop_size=12,
        generations=5,
    )
    assert not skipped_rs
    rs_data = json.loads(out_rs.read_text(encoding="utf-8"))
    assert rs_data["hyperparameters"]["max_depth"] == 4
    assert rs_data["n_evaluations"] == 60
    assert len(rs_data["convergence_history"]) == 5


def test_run_pysr_without_pysr_installed_and_mocked_runner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify run_pysr.py works without pysr locally and executes cleanly with a mock."""
    help_proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "experiments" / "run_pysr.py"), "--help"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "--niterations" in help_proc.stdout

    kwargs = get_pysr_kwargs(seed=7, niterations=80, populations=15, population_size=50)
    assert kwargs["deterministic"] is True
    assert kwargs["parallelism"] == "serial"
    assert kwargs["random_state"] == 7
    assert kwargs["binary_operators"] == ["+", "-", "*", "/"]
    assert kwargs["unary_operators"] == ["square", "sqrt", "log"]
    assert kwargs["maxsize"] == 15
    assert kwargs["procs"] == 0
    assert kwargs["progress"] is False

    captured_init_kwargs: dict[str, Any] = {}

    class _FakePySRRegressor:
        def __init__(self, **init_kwargs: Any) -> None:
            captured_init_kwargs.update(init_kwargs)

        def fit(
            self,
            X: np.ndarray,
            y: np.ndarray,
            variable_names: list[str] | None = None,
        ) -> _FakePySRRegressor:
            assert X.ndim == 2 and y.shape[0] == X.shape[0]
            assert variable_names == ["X_0", "X_1"]
            return self

        def predict(self, X: np.ndarray) -> np.ndarray:
            return X[:, 0] * X[:, 1]

        def sympy(self) -> sp.Expr:
            return sp.Symbol("X_0") * sp.Symbol("X_1")

        def get_best(self) -> dict[str, Any]:
            return {"complexity": 3, "equation": "X_0 * X_1"}

    fake_pysr_mod = types.ModuleType("pysr")
    fake_pysr_mod.PySRRegressor = _FakePySRRegressor  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "pysr", fake_pysr_mod)

    out_path, skipped = run_single_pysr(
        dataset="I.12.1",
        seed=0,
        output_dir=tmp_path,
        niterations=10,
        populations=4,
        population_size=20,
    )
    assert not skipped
    assert out_path.name == "I.12.1__pysr__seed00.json"
    assert captured_init_kwargs["deterministic"] is True
    assert captured_init_kwargs["parallelism"] == "serial"
    assert captured_init_kwargs["procs"] == 0

    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert REQUIRED_JSON_KEYS.issubset(data.keys())
    assert data["method"] == "pysr"
    assert data["convergence_history"] == []
    assert data["exact_symbolic_recovery"] is True
    assert data["test_rmse"] < 1e-12
    assert data["test_r2"] > 0.999999

    # Re-run skips via auto-resume
    _, skipped_again = run_single_pysr(dataset="I.12.1", seed=0, output_dir=tmp_path)
    assert skipped_again


def _make_synthetic_record(
    dataset: str,
    method: str,
    seed: int,
    test_rmse: float,
    test_r2: float,
    tree_size: int,
    exact_recovery: bool,
    total_repairs: int = 0,
    n_gens: int = 10,
) -> dict[str, Any]:
    history = (
        []
        if method == "pysr"
        else [
            {
                "generation": g,
                "best_fitness": float(test_rmse * (1.5 - 0.05 * g) + 0.005 * tree_size),
                "best_rmse": float(test_rmse * (1.5 - 0.05 * g) + 1e-6),
                "best_size": tree_size,
            }
            for g in range(n_gens)
        ]
    )
    return {
        "status": "ok",
        "dataset": dataset,
        "method": method,
        "seed": seed,
        "hyperparameters": {"method": method, "seed": seed},
        "runtime_sec": 0.25 + 0.01 * seed,
        "n_evaluations": 1000,
        "total_repairs": total_repairs,
        "repair_breakdown": {
            "div_zero": total_repairs,
            "domain_sqrt": 0,
            "domain_log": 0,
            "overflow": 0,
        },
        "train_rmse": test_rmse,
        "val_rmse": test_rmse,
        "test_rmse": test_rmse,
        "train_r2": test_r2,
        "val_r2": test_r2,
        "test_r2": test_r2,
        "tree_size": tree_size,
        "tree_depth": 2,
        "discovered_equation": "X_0 * X_1",
        "sympy_simplified": "X_0*X_1",
        "exact_symbolic_recovery": exact_recovery,
        "convergence_history": history,
    }


def test_analyze_results_wilcoxon_guard_tables_and_mirrors(tmp_path: Path) -> None:
    """Verify Wilcoxon guards, CSV/TeX tables, SVG+PDF plots, PySR line, and paper mirrors."""
    # Direct unit tests for Wilcoxon edge cases
    assert safe_wilcoxon([], []) == (0.0, 1.0)
    assert safe_wilcoxon([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == (0.0, 1.0)

    raw_dir = tmp_path / "raw"
    results_dir = tmp_path / "results"
    paper_dir = tmp_path / "paper"
    raw_dir.mkdir(parents=True)

    methods = (
        "random_search",
        "plain_gp",
        "pysr",
        "vrc_gp",
        "ablation_v1_no_complexity",
        "ablation_v2_no_repair",
        "ablation_v3_no_const_opt",
    )

    for ds in ("I.12.1", "II.3.24"):
        for seed in range(5):
            for m in methods:
                if m == "vrc_gp":
                    rmse, r2, size, rec, rep = 1e-7, 0.99999, 5, True, 3
                elif m == "pysr":
                    # On I.12.1 set identical RMSE to vrc_gp to exercise paired Wilcoxon guard p==1.0
                    rmse = 1e-7 if ds == "I.12.1" else 2e-4 + 1e-5 * seed
                    r2, size, rec, rep = 0.9999, 6, ds == "I.12.1", 0
                elif m == "plain_gp":
                    rmse, r2, size, rec, rep = 0.25 + 0.02 * seed, 0.85, 9, False, 0
                elif m == "random_search":
                    rmse, r2, size, rec, rep = 0.8 + 0.05 * seed, 0.45, 11, False, 0
                elif m == "ablation_v1_no_complexity":
                    rmse, r2, size, rec, rep = 0.01 + 0.001 * seed, 0.99, 14, False, 4
                elif m == "ablation_v2_no_repair":
                    rmse, r2, size, rec, rep = 0.05 + 0.002 * seed, 0.95, 8, False, 0
                else:  # ablation_v3_no_const_opt
                    rmse, r2, size, rec, rep = 0.02 + 0.001 * seed, 0.98, 7, False, 3

                rec_obj = _make_synthetic_record(
                    dataset=ds,
                    method=m,
                    seed=seed,
                    test_rmse=rmse,
                    test_r2=r2,
                    tree_size=size,
                    exact_recovery=rec,
                    total_repairs=rep,
                )
                out_file = checkpoint_path_for(raw_dir, ds, m, seed)
                out_file.write_text(json.dumps(rec_obj), encoding="utf-8")

    # Add a non-ok file to verify filtering
    (raw_dir / "ignored.json").write_text(json.dumps({"status": "failed"}), encoding="utf-8")
    loaded = load_raw_results(raw_dir)
    assert len(loaded) == 2 * 5 * len(methods)

    with pytest.warns(UserWarning):
        summary = run_analysis(
            input_dir=raw_dir,
            results_dir=results_dir,
            paper_dir=paper_dir,
            min_seeds=1,
        )

    assert summary["n_records"] == 70

    # Verify tables in results/tables/ and mirrors in paper/tables/
    csv_path = results_dir / "tables" / "summary_metrics.csv"
    bench_res = results_dir / "tables" / "benchmark_comparison.tex"
    abl_res = results_dir / "tables" / "ablation_study.tex"
    bench_paper = paper_dir / "tables" / "benchmark_comparison.tex"
    abl_paper = paper_dir / "tables" / "ablation_study.tex"

    for p in (csv_path, bench_res, abl_res, bench_paper, abl_paper):
        assert p.is_file() and p.stat().st_size > 0

    assert bench_res.read_text(encoding="utf-8") == bench_paper.read_text(encoding="utf-8")
    assert abl_res.read_text(encoding="utf-8") == abl_paper.read_text(encoding="utf-8")

    df = pd.read_csv(csv_path)
    pysr_i12 = df[(df["dataset"] == "I.12.1") & (df["method"] == "pysr")].iloc[0]
    assert pysr_i12["wilcoxon_p_vs_vrc_gp"] == 1.0

    # Verify figures in results/figures/ (.svg + .pdf) and mirrors in paper/figures/ (.pdf)
    for stem in ("convergence_I.12.1", "convergence_II.3.24", "boxplots_r2_size"):
        svg_file = results_dir / "figures" / f"{stem}.svg"
        pdf_file = results_dir / "figures" / f"{stem}.pdf"
        paper_pdf = paper_dir / "figures" / f"{stem}.pdf"
        assert svg_file.is_file() and svg_file.stat().st_size > 0
        assert pdf_file.is_file() and pdf_file.stat().st_size > 0
        assert paper_pdf.is_file() and paper_pdf.read_bytes() == pdf_file.read_bytes()

    # Verify PySR horizontal reference line label appears in convergence SVG
    svg_text = (results_dir / "figures" / "convergence_I.12.1.svg").read_text(encoding="utf-8")
    assert "PySR" in svg_text


def test_run_experiment_multiprocessing_workers(tmp_path: Path) -> None:
    """Verify --workers 2 matches --workers 1 bit-for-bit and validate --workers 0/-1."""
    assert resolve_workers(0) >= 1
    assert resolve_workers(2) == 2
    with pytest.raises(ValueError):
        resolve_workers(-1)

    seq_dir = tmp_path / "seq"
    par_dir = tmp_path / "par"
    auto_dir = tmp_path / "auto"

    base_cmd = [
        sys.executable,
        str(PROJECT_ROOT / "experiments" / "run_experiment.py"),
        "--dataset",
        "I.12.1",
        "--method",
        "vrc_gp",
        "--seeds",
        "0-1",
        "--pop-size",
        "15",
        "--generations",
        "5",
    ]

    p_seq = subprocess.run(
        [*base_cmd, "--workers", "1", "--output-dir", str(seq_dir)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_seq.returncode == 0, p_seq.stderr

    p_par = subprocess.run(
        [*base_cmd, "--workers", "2", "--output-dir", str(par_dir)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_par.returncode == 0, p_par.stderr

    for seed in (0, 1):
        seq_json = json.loads((seq_dir / f"I.12.1__vrc_gp__seed{seed:02d}.json").read_text(encoding="utf-8"))
        par_json = json.loads((par_dir / f"I.12.1__vrc_gp__seed{seed:02d}.json").read_text(encoding="utf-8"))
        assert par_json["discovered_equation"] == seq_json["discovered_equation"]
        assert par_json["test_rmse"] == seq_json["test_rmse"]
        assert par_json["convergence_history"] == seq_json["convergence_history"]

    # Re-running --workers 2 skips valid checkpoints via auto-resume
    p_skip = subprocess.run(
        [*base_cmd, "--workers", "2", "--output-dir", str(par_dir)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_skip.returncode == 0
    assert "SKIP" in p_skip.stdout

    # --workers 0 runs cleanly
    p_auto = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "experiments" / "run_experiment.py"),
            "--dataset",
            "I.12.1",
            "--method",
            "vrc_gp",
            "--seeds",
            "0",
            "--pop-size",
            "15",
            "--generations",
            "5",
            "--workers",
            "0",
            "--output-dir",
            str(auto_dir),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_auto.returncode == 0, p_auto.stderr
    assert (auto_dir / "I.12.1__vrc_gp__seed00.json").is_file()

    # --workers -1 fails cleanly
    p_bad = subprocess.run(
        [*base_cmd, "--workers", "-1", "--output-dir", str(tmp_path / "bad")],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_bad.returncode != 0


def test_colab_notebooks_valid_nbformat4() -> None:
    """Validate both Colab notebooks are valid nbformat-4 JSON with required thin cells."""
    expectations = {
        "colab_vrc_gp_runner.ipynb": "experiments/run_experiment.py",
        "colab_pysr_runner.ipynb": "experiments/run_pysr.py",
    }
    for filename, expected_runner in expectations.items():
        nb_path = PROJECT_ROOT / "notebooks" / filename
        assert nb_path.is_file(), f"Missing notebook {nb_path}"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 5
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        assert len(code_cells) >= 4
        for cell in code_cells:
            src = "".join(cell.get("source", []))
            assert src.strip() != ""
        joined_source = "\n".join("".join(c.get("source", [])) for c in code_cells)
        assert "drive.mount" in joined_source
        assert "REPO_URL" in joined_source
        assert "DRIVE_ZIP_PATH" in joined_source
        assert "SITE-CTBE-AAU/ST-AI-UG-2026-A1-NIH-in-Solving-NP-Hard" in joined_source
        assert "requirements.txt" in joined_source
        assert expected_runner in joined_source
        assert "analyze_results.py" in joined_source
        if filename == "colab_vrc_gp_runner.ipynb":
            assert '"--workers", "0"' in joined_source
