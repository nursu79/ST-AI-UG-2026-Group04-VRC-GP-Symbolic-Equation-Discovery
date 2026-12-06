"""Generate the vector VRC-GP system architecture diagram (PDF and SVG).

Outputs:
    paper/figures/vrc_gp_architecture.pdf
    paper/figures/vrc_gp_architecture.svg
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    facecolor: str,
    edgecolor: str,
    badge: str | None = None,
) -> None:
    """Draw a rounded architecture block with optional property badge."""
    box = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.025",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.6,
        zorder=2,
    )
    ax.add_patch(box)

    if badge:
        badge_w = 0.055
        badge_h = 0.036
        badge_box = mpatches.FancyBboxPatch(
            (x + w - badge_w - 0.008, y + h - badge_h - 0.008),
            badge_w,
            badge_h,
            boxstyle="round,pad=0.005,rounding_size=0.01",
            facecolor=edgecolor,
            edgecolor="none",
            zorder=3,
        )
        ax.add_patch(badge_box)
        ax.text(
            x + w - badge_w / 2 - 0.008,
            y + h - badge_h / 2 - 0.008,
            badge,
            ha="center",
            va="center",
            fontsize=7.5,
            fontweight="bold",
            color="white",
            zorder=4,
        )

    ax.text(
        x + w / 2,
        y + h * 0.64,
        title,
        ha="center",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color="#1a1a1a",
        zorder=3,
    )
    ax.text(
        x + w / 2,
        y + h * 0.30,
        subtitle,
        ha="center",
        va="center",
        fontsize=7.6,
        color="#333333",
        zorder=3,
    )


def _draw_arrow(
    ax: plt.Axes,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    label: str = "",
    rad: float = 0.0,
    color: str = "#333333",
    linestyle: str = "-",
) -> None:
    """Draw a connecting arrow between architecture blocks."""
    arrow = mpatches.FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        linewidth=1.4,
        linestyle=linestyle,
        color=color,
        zorder=1,
    )
    ax.add_patch(arrow)
    if label:
        mx = 0.5 * (x1 + x2)
        my = 0.5 * (y1 + y2) + (0.025 if rad == 0.0 else 0.03)
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=7.3,
            color=color,
            bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
            zorder=4,
        )


def build_architecture_diagram(output_dir: Path) -> None:
    """Render ``vrc_gp_architecture.pdf`` and ``vrc_gp_architecture.svg``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Outer P5 From-Scratch Engine container
    container = mpatches.FancyBboxPatch(
        (0.015, 0.04),
        0.97,
        0.88,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#f9fbfd",
        edgecolor="#5b7083",
        linewidth=1.4,
        linestyle="--",
        zorder=0,
    )
    ax.add_patch(container)
    ax.text(
        0.50,
        0.945,
        "VRC-GP Architecture (P5: From-Scratch Python/NumPy/SciPy Engine)",
        ha="center",
        va="center",
        fontsize=10.8,
        fontweight="bold",
        color="#1f3a52",
    )

    # Top Row: Evolution + Repair + Objective
    _draw_box(
        ax, 0.04, 0.64, 0.19, 0.21,
        "Ramped Half-and-Half\nInitialization",
        "Depth 1..D_max (D_max=4)\nAST Nodes & Constants",
        facecolor="#e8f1fa", edgecolor="#2b6cb0", badge="P1",
    )
    _draw_box(
        ax, 0.28, 0.64, 0.21, 0.21,
        "Derivative-Free GP\nVariation Operators",
        "Tournament (k=3), Elitism (2)\nCrossover, Subtree, Point, Hoist",
        facecolor="#e8f1fa", edgecolor="#2b6cb0", badge="P1",
    )
    _draw_box(
        ax, 0.54, 0.64, 0.21, 0.21,
        "Bottom-Up Global-Depth\nAST Validity Repair",
        "Div-0, Sqrt, Log & Overflow\n(d_cur+1)+D(T_sub)+delta <= D_max",
        facecolor="#e6f7ef", edgecolor="#1b8a5a", badge="P3",
    )
    _draw_box(
        ax, 0.79, 0.64, 0.17, 0.21,
        "Complexity-Aware\nObjective",
        "J(T) = NRMSE + lambda*|T|\n(lambda = 0.005)",
        facecolor="#fff5e6", edgecolor="#c05621", badge="P2",
    )

    # Bottom Row: Periodic P4, Validation Selection, Final Polish, Output
    _draw_box(
        ax, 0.54, 0.27, 0.21, 0.21,
        "Periodic Mini-Batch\nConstant Optimization",
        "Every 5 gens, Top-5 unique\nNelder-Mead (B=500, 40 iter)",
        facecolor="#f3ebff", edgecolor="#6b46c1", badge="P4",
    )
    _draw_box(
        ax, 0.28, 0.27, 0.21, 0.21,
        "Generation Loop &\nHall-of-Fame Tracking",
        "G = 80 generations, P = 100\nDedup retries (3), strict hygiene",
        facecolor="#edf2f7", edgecolor="#4a5568",
    )
    _draw_box(
        ax, 0.04, 0.10, 0.21, 0.19,
        "Validation Top-5\nCandidate Selection",
        "Re-rank top-5 unique trees\non held-out X_val, y_val",
        facecolor="#fff5e6", edgecolor="#c05621", badge="P2",
    )
    _draw_box(
        ax, 0.34, 0.10, 0.28, 0.19,
        "Final Validation-Guarded\nDouble Polish",
        "Powell + Nelder-Mead (300 iter)\non X_train; accept iff train & val ok",
        facecolor="#f3ebff", edgecolor="#6b46c1", badge="P4",
    )
    _draw_box(
        ax, 0.70, 0.10, 0.26, 0.19,
        "Best Interpretable\nSymbolic Equation",
        "Post-discovery Test RMSE, R^2,\nTree Size & SymPy Recovery",
        facecolor="#e6fffa", edgecolor="#234e52",
    )

    # Connecting arrows
    _draw_arrow(ax, 0.23, 0.745, 0.28, 0.745)
    _draw_arrow(ax, 0.49, 0.745, 0.54, 0.745)
    _draw_arrow(ax, 0.75, 0.745, 0.79, 0.745)

    # Fitness -> Periodic P4 & Loop
    _draw_arrow(ax, 0.875, 0.64, 0.75, 0.375, label="Every 5 gens", rad=-0.18, color="#6b46c1")
    _draw_arrow(ax, 0.54, 0.375, 0.49, 0.375, color="#6b46c1")
    _draw_arrow(ax, 0.875, 0.64, 0.49, 0.41, label="Fitness & RMSE", rad=-0.28, color="#c05621")
    _draw_arrow(ax, 0.385, 0.48, 0.385, 0.64, label="Next Gen", color="#2b6cb0")

    # End of evolution -> Validation -> Final Polish -> Output
    _draw_arrow(ax, 0.28, 0.34, 0.145, 0.29, label="Gen 80", rad=0.15, color="#4a5568")
    _draw_arrow(ax, 0.25, 0.195, 0.34, 0.195)
    _draw_arrow(ax, 0.62, 0.195, 0.70, 0.195, label="Repaired & Polished", color="#234e52")

    fig.tight_layout()
    fig.savefig(output_dir / "vrc_gp_architecture.pdf", format="pdf", bbox_inches="tight")
    fig.savefig(output_dir / "vrc_gp_architecture.svg", format="svg", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    paper_fig_dir = Path(__file__).resolve().parents[1] / "figures"
    build_architecture_diagram(paper_fig_dir)
    print(f"Generated architecture diagrams in {paper_fig_dir}")
