"""Generate clean vector PDF placeholder figures pending Colab execution.

These placeholders ensure ``paper/`` compiles cleanly on Overleaf prior to
running ``experiments/analyze_results.py`` on full 30-seed Colab outputs.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FEYNMAN_DATASETS: tuple[str, ...] = (
    "I.12.1",
    "I.14.3",
    "I.14.4",
    "I.39.1",
    "II.3.24",
    "II.38.14",
)


def _write_stub_pdf(path: Path, title: str, subtitle: str) -> None:
    """Write a clean vector placeholder PDF without overwriting existing figures."""
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linestyle("--")
        spine.set_color("#8899aa")
    ax.text(0.5, 0.58, title, ha="center", va="center", fontsize=12, fontweight="bold", color="#223344")
    ax.text(0.5, 0.42, subtitle, ha="center", va="center", fontsize=9.5, color="#556677")
    fig.tight_layout()
    fig.savefig(path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    fig_dir = Path(__file__).resolve().parents[1] / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for ds in FEYNMAN_DATASETS:
        _write_stub_pdf(
            fig_dir / f"convergence_{ds}.pdf",
            f"Convergence on Feynman {ds}",
            "[Placeholder PDF — Pending 30-seed Colab execution via analyze_results.py]",
        )
    _write_stub_pdf(
        fig_dir / "boxplots_r2_size.pdf",
        "30-Run Variance Boxplots (Test R^2 & Tree Size)",
        "[Placeholder PDF — Pending 30-seed Colab execution via analyze_results.py]",
    )
    print(f"Generated 7 placeholder PDF figures in {fig_dir}")


if __name__ == "__main__":
    main()
