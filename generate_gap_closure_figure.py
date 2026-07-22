from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


PROJECT_ROOT = Path(__file__).resolve().parent
PACKAGE_ROOT = (
    PROJECT_ROOT
    / "blue_corrected_results_20260617"
    / "comment_replied_no_appendix_36p_final_20260618"
)
FIG_DIR = PACKAGE_ROOT / "figures_ipynb"
OUT_STEM = "method_gap_closure_gsl_dqn"


BLUE = "#0B5A78"
BLUE_2 = "#167CA5"
LIGHT_BLUE = "#E3F3FA"
ORANGE = "#C65A12"
LIGHT_ORANGE = "#FFF0E5"
RED = "#B31217"
LIGHT_RED = "#FFF1F1"
GREEN = "#1D7F54"
LIGHT_GREEN = "#E8F5EF"
DARK = "#182235"
GREY = "#657080"
LIGHT_GREY = "#F5F7FA"


def box(ax, x, y, w, h, text, *, fc="white", ec=DARK, lw=1.8, fs=12, weight="normal", color=DARK):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=lw,
        edgecolor=ec,
        facecolor=fc,
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight=weight,
        color=color,
        linespacing=1.15,
        zorder=3,
    )
    return patch


def arrow(ax, start, end, *, color=DARK, lw=2.2, style="-|>", rad=0.0, ms=16, z=4):
    arr = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=ms,
        linewidth=lw,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=4,
        shrinkB=4,
        zorder=z,
    )
    ax.add_patch(arr)
    return arr


def section_label(ax, x, y, text, *, color=DARK):
    ax.text(
        x,
        y,
        text,
        ha="left",
        va="center",
        fontsize=18,
        fontweight="bold",
        color=color,
        zorder=5,
    )


def draw_conventional(ax):
    section_label(ax, 0.04, 0.92, "Conventional maintenance RL", color=DARK)
    ax.text(
        0.04,
        0.885,
        "Optimizes a scalar return, but the health, feasibility,\nand business attribution chain is weak.",
        ha="left",
        va="top",
        fontsize=10.5,
        color=GREY,
        linespacing=1.12,
    )

    box(ax, 0.045, 0.72, 0.105, 0.07, "State\nvector", fs=12, fc="white")
    box(ax, 0.20, 0.72, 0.105, 0.07, "Black-box\npolicy", fs=12, fc="white")
    box(ax, 0.355, 0.72, 0.105, 0.07, "Action", fs=12, fc="white")
    box(ax, 0.20, 0.56, 0.105, 0.07, "Scalar\nreward", fs=12, fc="white")

    arrow(ax, (0.15, 0.755), (0.20, 0.755), lw=2.1)
    arrow(ax, (0.305, 0.755), (0.355, 0.755), lw=2.1)
    arrow(ax, (0.407, 0.72), (0.263, 0.63), lw=2.0, rad=-0.08)
    arrow(ax, (0.232, 0.56), (0.095, 0.72), lw=2.0, rad=-0.12)

    gaps = [
        ("G1", "HI/RUL is upstream or post-hoc,\nnot the governing state logic."),
        ("G2", "Action feasibility is soft,\nimplicit, or incompletely audited."),
        ("G3", "Single scalar reward entangles\nrisk, cost, downtime, and profit."),
        ("G4", "Managerial preferences are fixed\nor only wrapped by an LLM interface."),
        ("G5", "Physical degradation and economic\nresource coupling are optimized separately."),
    ]
    y0 = 0.485
    for i, (gid, txt) in enumerate(gaps):
        y = y0 - i * 0.050
        box(ax, 0.045, y, 0.415, 0.038, f"{gid}  {txt}", fs=8.6, fc=LIGHT_RED, ec="#E3A8A8", color=RED, lw=1.1)


def draw_proposed(ax):
    section_label(ax, 0.525, 0.92, "GSL-DQN governed shielded-ledger loop", color=DARK)
    ax.text(
        0.525,
        0.885,
        "Same core optimization idea as the previous figure, but now expressed as\na validated governance loop with explicit gap-closure evidence.",
        ha="left",
        va="top",
        fontsize=10.5,
        color=GREY,
        linespacing=1.12,
    )

    box(ax, 0.525, 0.76, 0.115, 0.065, "Sensor data\nand logs", fs=10.5, fc="white")
    box(ax, 0.525, 0.63, 0.115, 0.065, "External\nledger", fs=10.5, fc="white")
    box(ax, 0.675, 0.62, 0.045, 0.23, "Frozen HI\nbackbone", fs=10.2, weight="bold", fc=LIGHT_BLUE, ec=BLUE, color=DARK)

    box(ax, 0.765, 0.79, 0.185, 0.055, "Validated governance vector", fs=11, weight="bold", fc=LIGHT_ORANGE, ec=ORANGE)
    box(ax, 0.765, 0.71, 0.085, 0.055, "Local compact\nexecutors", fs=9.5, fc="white")
    box(ax, 0.865, 0.71, 0.085, 0.055, "Kimi coding\nplanner", fs=9.5, fc="white")
    box(ax, 0.765, 0.625, 0.185, 0.055, "DeepSeek-R1-8B local shield", fs=10.5, weight="bold", fc=LIGHT_GREEN, ec=GREEN)

    box(ax, 0.765, 0.52, 0.185, 0.055, "Governance-conditioned\nvalid action set", fs=10, weight="bold", fc=LIGHT_BLUE, ec=BLUE)
    box(ax, 0.765, 0.43, 0.085, 0.055, "Dueling\nQ heads", fs=10, fc="white")
    box(ax, 0.865, 0.43, 0.085, 0.055, "Action\nselector", fs=10, fc="white")
    box(ax, 0.765, 0.33, 0.185, 0.055, "Ledger rewards: profit, cost,\nrisk, logistics, HI penalty", fs=9.7, weight="bold", fc=LIGHT_BLUE, ec=BLUE)

    arrow(ax, (0.64, 0.792), (0.675, 0.785), color=BLUE_2)
    arrow(ax, (0.64, 0.662), (0.675, 0.69), color=BLUE_2)
    arrow(ax, (0.72, 0.765), (0.765, 0.817), color=BLUE_2)
    arrow(ax, (0.807, 0.71), (0.807, 0.68), color=ORANGE)
    arrow(ax, (0.907, 0.71), (0.907, 0.68), color=ORANGE)
    arrow(ax, (0.858, 0.625), (0.858, 0.575), color=GREEN)
    arrow(ax, (0.858, 0.52), (0.807, 0.485), color=BLUE_2)
    arrow(ax, (0.85, 0.458), (0.865, 0.458), color=DARK)
    arrow(ax, (0.905, 0.43), (0.858, 0.385), color=BLUE_2, rad=-0.08)
    arrow(ax, (0.765, 0.357), (0.718, 0.645), color=BLUE_2, rad=0.16, lw=2.0)

    box(ax, 0.525, 0.43, 0.17, 0.075, "What is different now?\nLLMs compile preferences;\nDeepSeek shields feasibility;\nRL chooses among valid actions.", fs=9.5, fc=LIGHT_GREY, ec="#C9D0D8")


def draw_gap_audit(ax):
    ax.add_patch(Rectangle((0.035, 0.028), 0.93, 0.19, facecolor="#FBFCFD", edgecolor="#D7DEE8", linewidth=1.5))
    ax.text(0.05, 0.198, "Gap-closure audit against the related-work review", fontsize=14.2, fontweight="bold", color=DARK, va="center")
    ax.text(0.64, 0.198, "Conservative status: solved in the reported sandbox, not claimed as universal deployment proof.", fontsize=8.8, color=GREY, va="center")

    rows = [
        ("G1 Health evidence gap", "Frozen HI is the state anchor for observation, transition update, masks, and reward terms.", "Closed in method"),
        ("G2 Feasibility gap", "Hard valid-action mask enforces HI windows, cooldown, capacity, and governance rules.", "Closed in execution"),
        ("G3 Reward attribution gap", "Ledger-valued rewards and value heads separate profit, PM cost, failure, logistics, and HI penalties.", "Closed in reporting"),
        ("G4 Governance gap", "LLM/Kimi preference proposals are compiled and validated; DeepSeek shield blocks unsafe regimes.", "Closed with guardrail"),
        ("G5 Coupled sandbox gap", "Case 1 and Case 2 replay health, resource, and economic effects in one stochastic-game sandbox.", "Partly closed"),
    ]
    col_x = [0.055, 0.285, 0.785]
    widths = [0.215, 0.485, 0.145]
    y = 0.163
    for i, (gap, solution, status) in enumerate(rows):
        yy = y - i * 0.029
        status_color = GREEN if status != "Partly closed" else ORANGE
        ax.text(col_x[0], yy, gap, fontsize=8.8, fontweight="bold", color=DARK, va="center")
        ax.text(col_x[1], yy, solution, fontsize=8.45, color=DARK, va="center")
        box(ax, col_x[2], yy - 0.0105, widths[2], 0.021, status, fs=7.8, weight="bold", fc=LIGHT_GREEN if status != "Partly closed" else LIGHT_ORANGE, ec=status_color, color=status_color, lw=1.05)

    for x in [0.27, 0.77]:
        ax.plot([x, x], [0.045, 0.180], color="#D7DEE8", lw=1)
    for i in range(6):
        yy = 0.178 - i * 0.029
        ax.plot([0.05, 0.95], [yy - 0.014, yy - 0.014], color="#E9EDF3", lw=0.8)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(17, 9.8))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.plot([0.50, 0.50], [0.285, 0.91], color="#CBD3DD", lw=2.0)
    draw_conventional(ax)
    draw_proposed(ax)
    draw_gap_audit(ax)

    ax.text(
        0.50,
        0.985,
        "From disconnected RL maintenance to governed gap-closure execution",
        ha="center",
        va="top",
        fontsize=20,
        fontweight="bold",
        color=DARK,
    )

    png_path = FIG_DIR / f"{OUT_STEM}.png"
    pdf_path = FIG_DIR / f"{OUT_STEM}.pdf"
    svg_path = FIG_DIR / f"{OUT_STEM}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(png_path)
    print(pdf_path)
    print(svg_path)


if __name__ == "__main__":
    main()
