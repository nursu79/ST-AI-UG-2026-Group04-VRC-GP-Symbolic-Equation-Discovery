"""Stage 4 statistical analysis, LaTeX table generation, and plotting for VRC-GP.

Reads raw per-run JSON checkpoints from ``--input-dir``, computes benchmark and
ablation summaries plus guarded paired Wilcoxon signed-rank tests, and writes
tables and figures to ``--results-dir`` while mirroring ``.tex`` tables and
``.pdf`` figures into ``--paper-dir`` for self-contained Overleaf compilation.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import warnings
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
for _path_str in (str(PROJECT_ROOT), str(SRC_ROOT)):
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

from experiments.run_experiment import DATASETS  # noqa: E402

BENCHMARK_METHODS: tuple[str, ...] = (
    "random_search",
    "plain_gp",
    "pysr",
    "vrc_gp",
)

ABLATION_METHODS: tuple[str, ...] = (
    "vrc_gp",
    "ablation_v1_no_complexity",
    "ablation_v2_no_repair",
    "ablation_v3_no_const_opt",
)

METHOD_LABELS: dict[str, str] = {
    "random_search": "Random Search",
    "plain_gp": "Plain GP",
    "pysr": "PySR",
    "vrc_gp": "VRC-GP (Full)",
    "ablation_v1_no_complexity": "VRC-GP w/o Complexity (V1)",
    "ablation_v2_no_repair": "VRC-GP w/o Repair (V2)",
    "ablation_v3_no_const_opt": "VRC-GP w/o Const. Opt. (V3)",
}

METHOD_COLORS: dict[str, str] = {
    "random_search": "#7f7f7f",
    "plain_gp": "#d95f02",
    "pysr": "#7570b3",
    "vrc_gp": "#1b9e77",
    "ablation_v1_no_complexity": "#e7298a",
    "ablation_v2_no_repair": "#66a61e",
    "ablation_v3_no_const_opt": "#e6ab02",
}


def safe_wilcoxon(a: Sequence[float], b: Sequence[float]) -> tuple[float, float]:
    """Run paired Wilcoxon signed-rank test, returning ``(0.0, 1.0)`` for empty/equal inputs."""
    a_arr = np.asarray(a, dtype=np.float64).reshape(-1)
    b_arr = np.asarray(b, dtype=np.float64).reshape(-1)
    if a_arr.size == 0 or b_arr.size == 0 or a_arr.size != b_arr.size:
        return 0.0, 1.0

    valid_mask = np.isfinite(a_arr) & np.isfinite(b_arr)
    a_clean = a_arr[valid_mask]
    b_clean = b_arr[valid_mask]
    if a_clean.size < 1:
        return 0.0, 1.0

    if np.allclose(a_clean, b_clean, rtol=1e-12, atol=1e-15):
        return 0.0, 1.0

    try:
        res = stats.wilcoxon(a_clean, b_clean)
        stat = float(res.statistic)
        pval = float(res.pvalue)
        if not (math.isfinite(stat) and math.isfinite(pval)):
            return 0.0, 1.0
        return stat, pval
    except ValueError:
        return 0.0, 1.0


def load_raw_results(input_dir: Path) -> list[dict[str, Any]]:
    """Load all valid JSON experiment records (``status == 'ok'``) from ``input_dir``."""
    records: list[dict[str, Any]] = []
    if not input_dir.is_dir():
        return records

    for json_path in sorted(input_dir.glob("*.json")):
        try:
            with json_path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError, TypeError) as exc:
            warnings.warn(f"Skipping unreadable JSON {json_path}: {exc}", stacklevel=2)
            continue
        if isinstance(data, dict) and data.get("status") == "ok":
            records.append(data)
    return records


def resolve_y_test_stds(
    records: list[dict[str, Any]],
    data_root: Path | None = None,
) -> dict[str, float]:
    """Load test-split standard deviations per dataset for Normalized Optimality Gap %."""
    root = data_root if data_root is not None else PROJECT_ROOT / "data"
    stds: dict[str, float] = {}
    datasets_seen = {str(r["dataset"]) for r in records if "dataset" in r}

    for dataset in sorted(datasets_seen):
        test_npz = root / "splits" / "feynman" / dataset / "test.npz"
        if test_npz.is_file():
            with np.load(test_npz) as te:
                y_test = np.asarray(te["y"], dtype=np.float64).reshape(-1)
                stds[dataset] = float(np.std(y_test))
        else:
            fallback_vals = [
                float(r["y_test_std"])
                for r in records
                if r.get("dataset") == dataset and r.get("y_test_std") is not None
            ]
            stds[dataset] = float(np.mean(fallback_vals)) if fallback_vals else 1.0
    return stds


def _paired_wilcoxon_for_subset(
    df_sub: pd.DataFrame,
    baseline_method: str,
    target_method: str = "vrc_gp",
    per_dataset: bool = True,
) -> tuple[float, float]:
    """Compute paired Wilcoxon signed-rank test on ``test_rmse`` matched by seed."""
    if baseline_method == target_method:
        return 0.0, 1.0

    key_cols = ["seed"] if per_dataset else ["dataset", "seed"]
    base_df = df_sub[df_sub["method"] == baseline_method][[*key_cols, "test_rmse"]]
    targ_df = df_sub[df_sub["method"] == target_method][[*key_cols, "test_rmse"]]
    if base_df.empty or targ_df.empty:
        return 0.0, 1.0

    merged = pd.merge(
        base_df.drop_duplicates(subset=key_cols),
        targ_df.drop_duplicates(subset=key_cols),
        on=key_cols,
        suffixes=("_base", "_targ"),
    )
    if merged.empty:
        return 0.0, 1.0
    return safe_wilcoxon(merged["test_rmse_base"].to_numpy(), merged["test_rmse_targ"].to_numpy())


def build_summary_dataframe(
    records: list[dict[str, Any]],
    y_test_stds: dict[str, float],
    min_seeds: int = 1,
) -> pd.DataFrame:
    """Compute per-(dataset, method) summary statistics and paired Wilcoxon tests.

    Normalized Optimality Gap % is defined as:
        ``100.0 * test_rmse / (y_test_std + 1e-12)``
    because exact Feynman ground-truth equations have zero RMSE.
    """
    if min_seeds < 30:
        warnings.warn(
            f"--min-seeds={min_seeds} < 30; final paper statistics require 30 seeds per group.",
            stacklevel=2,
        )

    rows: list[dict[str, Any]] = []
    for rec in records:
        ds = str(rec["dataset"])
        y_std = y_test_stds.get(ds, 1.0)
        test_rmse = float(rec["test_rmse"])
        nrmse = test_rmse / (y_std + 1e-12)
        rows.append(
            {
                "dataset": ds,
                "method": str(rec["method"]),
                "seed": int(rec["seed"]),
                "train_rmse": float(rec.get("train_rmse", np.nan)),
                "val_rmse": float(rec.get("val_rmse", np.nan)),
                "test_rmse": test_rmse,
                "test_r2": float(rec["test_r2"]),
                "tree_size": float(rec["tree_size"]),
                "tree_depth": float(rec.get("tree_depth", np.nan)),
                "exact_symbolic_recovery": 1.0 if bool(rec["exact_symbolic_recovery"]) else 0.0,
                "total_repairs": float(rec.get("total_repairs", 0)),
                "runtime_sec": float(rec.get("runtime_sec", 0.0)),
                "nrmse": nrmse,
                "optimality_gap_pct": 100.0 * nrmse,
            }
        )

    raw_df = pd.DataFrame(rows)
    if raw_df.empty:
        return pd.DataFrame()

    dataset_order = [d for d in DATASETS if d in set(raw_df["dataset"])] + sorted(
        set(raw_df["dataset"]) - set(DATASETS)
    )
    method_order_all = list(BENCHMARK_METHODS) + [
        m for m in ABLATION_METHODS if m not in BENCHMARK_METHODS
    ]
    method_order = [m for m in method_order_all if m in set(raw_df["method"])] + sorted(
        set(raw_df["method"]) - set(method_order_all)
    )

    summary_rows: list[dict[str, Any]] = []
    for ds in dataset_order:
        ds_df = raw_df[raw_df["dataset"] == ds]
        for method in method_order:
            sub = ds_df[ds_df["method"] == method]
            if sub.empty:
                continue
            n_seeds = int(len(sub))
            if n_seeds < 30:
                warnings.warn(
                    f"Group ({ds}, {method}) has only {n_seeds} seed(s) (< 30).",
                    stacklevel=2,
                )
            if n_seeds < min_seeds:
                continue

            w_stat, w_p = _paired_wilcoxon_for_subset(ds_df, method, "vrc_gp", per_dataset=True)
            summary_rows.append(
                {
                    "dataset": ds,
                    "method": method,
                    "n_seeds": n_seeds,
                    "test_rmse_mean": float(sub["test_rmse"].mean()),
                    "test_rmse_std": float(sub["test_rmse"].std(ddof=1)) if n_seeds > 1 else 0.0,
                    "test_rmse_best": float(sub["test_rmse"].min()),
                    "test_r2_mean": float(sub["test_r2"].mean()),
                    "test_r2_std": float(sub["test_r2"].std(ddof=1)) if n_seeds > 1 else 0.0,
                    "tree_size_mean": float(sub["tree_size"].mean()),
                    "tree_size_std": float(sub["tree_size"].std(ddof=1)) if n_seeds > 1 else 0.0,
                    "exact_recovery_rate_pct": float(100.0 * sub["exact_symbolic_recovery"].mean()),
                    "nrmse_mean": float(sub["nrmse"].mean()),
                    "optimality_gap_pct_mean": float(sub["optimality_gap_pct"].mean()),
                    "total_repairs_mean": float(sub["total_repairs"].mean()),
                    "runtime_sec_mean": float(sub["runtime_sec"].mean()),
                    "wilcoxon_stat_vs_vrc_gp": w_stat,
                    "wilcoxon_p_vs_vrc_gp": w_p,
                }
            )

    return pd.DataFrame(summary_rows)


def _fmt_sci_pm(mean_val: float, std_val: float) -> str:
    """Format mean ± std cleanly in scientific or compact notation for LaTeX."""
    if not math.isfinite(mean_val):
        return "---"
    if abs(mean_val) < 1e-2 or abs(mean_val) >= 1e3:
        return f"${mean_val:.2e} \\pm {std_val:.2e}$"
    return f"${mean_val:.4f} \\pm {std_val:.4f}$"


def _fmt_p_value(p_val: float, is_reference: bool = False) -> str:
    """Format Wilcoxon p-value for LaTeX table display."""
    if is_reference:
        return "---"
    if not math.isfinite(p_val):
        return "---"
    sig = ""
    if p_val < 0.001:
        sig = "$^{***}$"
    elif p_val < 0.01:
        sig = "$^{**}$"
    elif p_val < 0.05:
        sig = "$^{*}$"
    if p_val < 1e-4:
        return f"$<10^{{-4}}${sig}"
    return f"{p_val:.4f}{sig}"


def render_benchmark_latex(summary_df: pd.DataFrame) -> str:
    """Render publication-ready LaTeX ``benchmark_comparison.tex`` table."""
    bench_df = summary_df[summary_df["method"].isin(BENCHMARK_METHODS)]
    lines = [
        "% Auto-generated by experiments/analyze_results.py",
        "% Optimality Gap % = 100 * mean(test_rmse / (y_test_std + 1e-12)) relative to exact Feynman GT (RMSE=0).",
        "\\begin{table*}[t]",
        "\\centering",
        "\\caption{Benchmark comparison on Feynman symbolic regression datasets (Test RMSE, $R^2$, Tree Size, Exact Symbolic Recovery Rate, Normalized Optimality Gap, and paired Wilcoxon $p$-value vs.\\ VRC-GP).}",
        "\\label{tab:benchmark_comparison}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llccccccc}",
        "\\toprule",
        "Dataset & Method & $n$ & Test RMSE ($\\mu \\pm \\sigma$) & Test $R^2$ & Size & Recovery (\\%) & Opt.\\ Gap (\\%) & $p$-val vs.\\ VRC-GP \\\\",
        "\\midrule",
    ]

    datasets = list(dict.fromkeys(bench_df["dataset"].tolist()))
    for d_idx, ds in enumerate(datasets):
        ds_sub = bench_df[bench_df["dataset"] == ds]
        for m_idx, method in enumerate(BENCHMARK_METHODS):
            row_df = ds_sub[ds_sub["method"] == method]
            if row_df.empty:
                continue
            row = row_df.iloc[0]
            ds_cell = ds if m_idx == 0 else ""
            label = METHOD_LABELS.get(method, method)
            rmse_str = _fmt_sci_pm(row["test_rmse_mean"], row["test_rmse_std"])
            r2_str = f"{row['test_r2_mean']:.4f}" if row["test_r2_mean"] > -100 else "$< -100$"
            size_str = f"{row['tree_size_mean']:.1f}"
            rec_str = f"{row['exact_recovery_rate_pct']:.1f}"
            gap_str = f"{row['optimality_gap_pct_mean']:.3f}"
            p_str = _fmt_p_value(row["wilcoxon_p_vs_vrc_gp"], is_reference=(method == "vrc_gp"))
            lines.append(
                f"{ds_cell} & {label} & {int(row['n_seeds'])} & {rmse_str} & {r2_str} & {size_str} & {rec_str} & {gap_str} & {p_str} \\\\"
            )
        if d_idx < len(datasets) - 1:
            lines.append("\\midrule")

    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\end{table*}",
            "",
        ]
    )
    return "\n".join(lines)


def render_ablation_latex(records: list[dict[str, Any]], y_test_stds: dict[str, float]) -> str:
    """Render publication-ready LaTeX ``ablation_study.tex`` table."""
    abl_records = [r for r in records if r.get("method") in ABLATION_METHODS]
    full_nrmses = [
        float(r["test_rmse"]) / (y_test_stds.get(str(r["dataset"]), 1.0) + 1e-12)
        for r in abl_records
        if r.get("method") == "vrc_gp"
    ]
    full_mean_nrmse = float(np.mean(full_nrmses)) if full_nrmses else np.nan

    lines = [
        "% Auto-generated by experiments/analyze_results.py",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Ablation study comparing Full VRC-GP against variants disabling complexity penalty (V1), validity repair (V2), and constant optimization (V3).}",
        "\\label{tab:ablation_study}",
        "\\resizebox{\\columnwidth}{!}{%",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Variant & Mean NRMSE & Mean RMSE & \\% Degradation & Mean Size & Recovery (\\%) & Mean Repairs \\\\",
        "\\midrule",
    ]

    for method in ABLATION_METHODS:
        m_recs = [r for r in abl_records if r.get("method") == method]
        label = METHOD_LABELS.get(method, method)
        if not m_recs:
            lines.append(f"{label} & --- & --- & --- & --- & --- & --- \\\\")
            continue

        nrmses = [
            float(r["test_rmse"]) / (y_test_stds.get(str(r["dataset"]), 1.0) + 1e-12)
            for r in m_recs
        ]
        rmses = [float(r["test_rmse"]) for r in m_recs]
        sizes = [float(r["tree_size"]) for r in m_recs]
        recs = [100.0 if bool(r["exact_symbolic_recovery"]) else 0.0 for r in m_recs]
        repairs = [float(r.get("total_repairs", 0)) for r in m_recs]

        mean_nrmse = float(np.mean(nrmses))
        mean_rmse = float(np.mean(rmses))
        mean_size = float(np.mean(sizes))
        mean_rec = float(np.mean(recs))
        mean_rep = float(np.mean(repairs))

        if method == "vrc_gp":
            deg_str = "0.0\\% (ref)"
        elif not math.isfinite(full_mean_nrmse):
            deg_str = "---"
        elif abs(mean_nrmse - full_mean_nrmse) < 1e-15:
            deg_str = "+0.0\\%"
        else:
            deg_pct = 100.0 * (mean_nrmse - full_mean_nrmse) / (full_mean_nrmse + 1e-12)
            deg_str = f"{deg_pct:+.1f}\\%"

        lines.append(
            f"{label} & {mean_nrmse:.4e} & {mean_rmse:.4e} & {deg_str} & {mean_size:.1f} & {mean_rec:.1f} & {mean_rep:.1f} \\\\"
        )

    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def _save_figure_with_mirror(
    fig: plt.Figure,
    results_fig_dir: Path,
    paper_fig_dir: Path,
    stem: str,
) -> None:
    """Save ``stem.svg`` and ``stem.pdf`` to results dir, and mirror ``stem.pdf`` to paper dir."""
    results_fig_dir.mkdir(parents=True, exist_ok=True)
    paper_fig_dir.mkdir(parents=True, exist_ok=True)

    svg_path = results_fig_dir / f"{stem}.svg"
    pdf_path = results_fig_dir / f"{stem}.pdf"
    paper_pdf_path = paper_fig_dir / f"{stem}.pdf"

    fig.savefig(svg_path, format="svg", bbox_inches="tight")
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    shutil.copy2(pdf_path, paper_pdf_path)


def plot_convergence_curves(
    records: list[dict[str, Any]],
    results_fig_dir: Path,
    paper_fig_dir: Path,
) -> list[str]:
    """Generate convergence plots (mean ± 1 std) per dataset plus PySR dashed reference line."""
    datasets = sorted({str(r["dataset"]) for r in records})
    generated_datasets: list[str] = []

    for ds in datasets:
        ds_recs = [r for r in records if r.get("dataset") == ds]
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        has_any_curve = False

        for method in ("random_search", "plain_gp", "vrc_gp"):
            m_recs = [
                r
                for r in ds_recs
                if r.get("method") == method and isinstance(r.get("convergence_history"), list) and len(r["convergence_history"]) > 0
            ]
            if not m_recs:
                continue

            min_len = min(len(r["convergence_history"]) for r in m_recs)
            if min_len == 0:
                continue

            gens = np.array(
                [int(entry["generation"]) for entry in m_recs[0]["convergence_history"][:min_len]],
                dtype=np.int64,
            )
            rmse_mat = np.array(
                [
                    [max(float(entry["best_rmse"]), 1e-12) for entry in r["convergence_history"][:min_len]]
                    for r in m_recs
                ],
                dtype=np.float64,
            )
            mean_rmse = np.mean(rmse_mat, axis=0)
            std_rmse = np.std(rmse_mat, axis=0)
            low_band = np.maximum(mean_rmse - std_rmse, 1e-12)
            high_band = np.maximum(mean_rmse + std_rmse, 1e-12)

            color = METHOD_COLORS.get(method, "#333333")
            label = METHOD_LABELS.get(method, method)
            ax.plot(gens, mean_rmse, label=label, color=color, linewidth=2.0)
            ax.fill_between(gens, low_band, high_band, color=color, alpha=0.18)
            has_any_curve = True

        # Plot PySR as a horizontal dashed reference line if PySR results exist for this dataset
        pysr_recs = [r for r in ds_recs if r.get("method") == "pysr"]
        if pysr_recs:
            pysr_mean_rmse = max(
                float(np.mean([float(r["test_rmse"]) for r in pysr_recs])),
                1e-12,
            )
            ax.axhline(
                pysr_mean_rmse,
                color=METHOD_COLORS["pysr"],
                linestyle="--",
                linewidth=2.0,
                label="PySR (Mean Test RMSE)",
            )
            has_any_curve = True

        if has_any_curve:
            ax.set_yscale("log")
        ax.set_title(f"Convergence on Feynman {ds}")
        ax.set_xlabel("Generation")
        ax.set_ylabel("Best RMSE (log scale)")
        ax.grid(True, which="both", linestyle=":", alpha=0.45)
        ax.legend(loc="best", frameon=True, fontsize=8.5)
        fig.tight_layout()

        _save_figure_with_mirror(fig, results_fig_dir, paper_fig_dir, f"convergence_{ds}")
        plt.close(fig)
        generated_datasets.append(ds)

    return generated_datasets


def plot_boxplots_r2_size(
    records: list[dict[str, Any]],
    results_fig_dir: Path,
    paper_fig_dir: Path,
) -> None:
    """Generate 30-run variance boxplots for Test R^2 and Tree Size across methods."""
    methods_present = [
        m for m in BENCHMARK_METHODS if any(r.get("method") == m for r in records)
    ]
    if not methods_present:
        methods_present = sorted({str(r["method"]) for r in records})

    r2_groups = [
        [float(r["test_r2"]) for r in records if r.get("method") == m]
        for m in methods_present
    ]
    size_groups = [
        [float(r["tree_size"]) for r in records if r.get("method") == m]
        for m in methods_present
    ]
    labels = [METHOD_LABELS.get(m, m) for m in methods_present]
    colors = [METHOD_COLORS.get(m, "#4c72b0") for m in methods_present]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

    bp1 = axes[0].boxplot(r2_groups, labels=labels, patch_artist=True, showfliers=True)
    for patch, color in zip(bp1["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    all_r2 = [val for grp in r2_groups for val in grp if math.isfinite(val)]
    if all_r2 and min(all_r2) < -2.0:
        axes[0].set_ylim(-1.0, 1.05)
    axes[0].set_title("Test $R^2$ Across Runs")
    axes[0].set_ylabel("Test $R^2$")
    axes[0].grid(True, axis="y", linestyle=":", alpha=0.45)
    axes[0].tick_params(axis="x", rotation=15)

    bp2 = axes[1].boxplot(size_groups, labels=labels, patch_artist=True, showfliers=True)
    for patch, color in zip(bp2["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    axes[1].set_title("Discovered Expression Size Across Runs")
    axes[1].set_ylabel("Tree Size (AST Nodes)")
    axes[1].grid(True, axis="y", linestyle=":", alpha=0.45)
    axes[1].tick_params(axis="x", rotation=15)

    fig.tight_layout()
    _save_figure_with_mirror(fig, results_fig_dir, paper_fig_dir, "boxplots_r2_size")
    plt.close(fig)


def run_analysis(
    input_dir: Path,
    results_dir: Path,
    paper_dir: Path,
    min_seeds: int = 1,
    data_root: Path | None = None,
) -> dict[str, Any]:
    """Execute full Stage 4 analysis and write all tables, figures, and paper mirrors."""
    records = load_raw_results(input_dir)
    if not records:
        raise RuntimeError(f"No valid status='ok' JSON result files found in {input_dir}")

    y_test_stds = resolve_y_test_stds(records, data_root=data_root)
    summary_df = build_summary_dataframe(records, y_test_stds, min_seeds=min_seeds)

    results_tables_dir = results_dir / "tables"
    results_fig_dir = results_dir / "figures"
    paper_tables_dir = paper_dir / "tables"
    paper_fig_dir = paper_dir / "figures"

    results_tables_dir.mkdir(parents=True, exist_ok=True)
    paper_tables_dir.mkdir(parents=True, exist_ok=True)

    summary_csv_path = results_tables_dir / "summary_metrics.csv"
    summary_df.to_csv(summary_csv_path, index=False)

    benchmark_tex = render_benchmark_latex(summary_df)
    benchmark_tex_path = results_tables_dir / "benchmark_comparison.tex"
    benchmark_tex_path.write_text(benchmark_tex, encoding="utf-8")
    shutil.copy2(benchmark_tex_path, paper_tables_dir / "benchmark_comparison.tex")

    ablation_tex = render_ablation_latex(records, y_test_stds)
    ablation_tex_path = results_tables_dir / "ablation_study.tex"
    ablation_tex_path.write_text(ablation_tex, encoding="utf-8")
    shutil.copy2(ablation_tex_path, paper_tables_dir / "ablation_study.tex")

    plotted_datasets = plot_convergence_curves(records, results_fig_dir, paper_fig_dir)
    plot_boxplots_r2_size(records, results_fig_dir, paper_fig_dir)

    return {
        "n_records": len(records),
        "summary_csv": summary_csv_path,
        "benchmark_tex": benchmark_tex_path,
        "ablation_tex": ablation_tex_path,
        "plotted_datasets": plotted_datasets,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for ``analyze_results.py``."""
    parser = argparse.ArgumentParser(
        description="Analyze Stage 3 experiment JSONs and generate tables/figures + paper mirrors."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("results/raw"),
        help="Directory containing raw per-run JSON checkpoints.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Output base directory for tables/ and figures/.",
    )
    parser.add_argument(
        "--paper-dir",
        type=Path,
        default=Path("paper"),
        help="Self-contained Overleaf directory receiving mirrored .tex tables and .pdf figures.",
    )
    parser.add_argument(
        "--min-seeds",
        type=int,
        default=1,
        help="Minimum seeds required per (dataset, method) group (warns if < 30).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    summary = run_analysis(
        input_dir=Path(args.input_dir),
        results_dir=Path(args.results_dir),
        paper_dir=Path(args.paper_dir),
        min_seeds=args.min_seeds,
    )
    print(
        f"Analyzed {summary['n_records']} run(s); "
        f"wrote {summary['summary_csv']}, {summary['benchmark_tex']}, {summary['ablation_tex']}, "
        f"and figures for {summary['plotted_datasets']}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
