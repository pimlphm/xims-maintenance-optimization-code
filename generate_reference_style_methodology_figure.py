from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle


PROJECT_ROOT = Path(__file__).resolve().parent
PACKAGE_ROOT = (
    PROJECT_ROOT
    / "blue_corrected_results_20260617"
    / "comment_replied_no_appendix_36p_final_20260618"
)
FIG_DIR = PACKAGE_ROOT / "figures_ipynb"
OUT_STEM = "reference_style_methodology_gap_flow"


DARK = "#141B2D"
GREY = "#667085"
LIGHT_GREY = "#F7F8FA"
LINE_GREY = "#B8C0CC"
RED = "#B31318"
BLUE = "#0B6894"
BLUE_LIGHT = "#E1F2FA"
BLUE_MID = "#A7D7EC"
ORANGE = "#B85C00"
ORANGE_LIGHT = "#FFF3E5"
GREEN = "#1D7F54"
GREEN_LIGHT = "#EAF6EF"


def box(ax, x, y, w, h, text, *, fc="white", ec=DARK, color=DARK, fs=12, weight="normal", lw=1.6):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.015",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=3,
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
        linespacing=1.12,
        zorder=4,
    )
    return patch


def arrow(ax, start, end, *, color=DARK, lw=2.0, ms=14, style="-|>", rad=0.0, ls="-", alpha=1.0, z=5):
    arr = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=ms,
        linewidth=lw,
        color=color,
        linestyle=ls,
        alpha=alpha,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=4,
        shrinkB=4,
        zorder=z,
    )
    ax.add_patch(arr)
    return arr


def warning(ax, cx, cy, size=0.045):
    pts = [(cx, cy + size), (cx - size * 0.9, cy - size * 0.65), (cx + size * 0.9, cy - size * 0.65)]
    tri = Polygon(pts, closed=True, facecolor="white", edgecolor=RED, linewidth=3.0, zorder=6)
    ax.add_patch(tri)
    ax.text(cx, cy - size * 0.12, "!", ha="center", va="center", fontsize=22, fontweight="bold", color=RED, zorder=7)


def draw_left(ax):
    ax.text(0.13, 0.925, "Conventional maintenance RL", fontsize=22, fontweight="bold", color=DARK, ha="center")

    box(ax, 0.035, 0.70, 0.115, 0.075, "State", fs=18)
    ax.text(0.092, 0.66, "unmodeled\nhealth state", ha="center", va="top", fontsize=11.5, color=DARK, linespacing=1.1)
    box(ax, 0.205, 0.70, 0.115, 0.075, "Policy", fs=18)
    ax.text(0.262, 0.66, "black-box\noptimizer", ha="center", va="top", fontsize=11.5, color=DARK, linespacing=1.1)
    box(ax, 0.375, 0.70, 0.115, 0.075, "Action", fs=18)
    ax.text(0.432, 0.66, "unfiltered\ndecision", ha="center", va="top", fontsize=11.5, color=DARK, linespacing=1.1)

    box(ax, 0.035, 0.47, 0.115, 0.075, "State", fs=18)
    ax.text(0.092, 0.43, "updated state,\nstill opaque", ha="center", va="top", fontsize=11.2, color=DARK, linespacing=1.1)
    box(ax, 0.375, 0.47, 0.115, 0.075, "Action", fs=18)
    ax.text(0.432, 0.43, "unfiltered\ndecision", ha="center", va="top", fontsize=11.2, color=DARK, linespacing=1.1)
    box(ax, 0.205, 0.19, 0.115, 0.075, "Reward", fs=16)

    arrow(ax, (0.15, 0.737), (0.205, 0.737), lw=2.2)
    arrow(ax, (0.32, 0.737), (0.375, 0.737), lw=2.2)
    arrow(ax, (0.432, 0.70), (0.432, 0.545), lw=1.8)
    arrow(ax, (0.375, 0.507), (0.15, 0.507), lw=1.8, ls=(0, (4, 4)))
    arrow(ax, (0.092, 0.47), (0.092, 0.70), lw=1.8, rad=-0.3)
    arrow(ax, (0.432, 0.47), (0.32, 0.228), lw=1.8, rad=0.0)
    arrow(ax, (0.205, 0.228), (0.092, 0.47), lw=1.8)

    # Dashed long feedback path, echoing the reference figure.
    ax.plot([0.015, 0.015, 0.50, 0.50, 0.432], [0.73, 0.53, 0.53, 0.735, 0.735], color=DARK, lw=1.6, linestyle=(0, (4, 4)))
    ax.plot([0.092, 0.092, 0.50], [0.775, 0.815, 0.815], color=DARK, lw=1.6, linestyle=(0, (4, 4)))
    arrow(ax, (0.092, 0.815), (0.092, 0.775), lw=1.6, ls=(0, (4, 4)))

    warning(ax, 0.17, 0.815, 0.032)
    ax.text(0.205, 0.817, "Disconnected health evidence", ha="left", va="center", fontsize=12.3, color=RED, fontweight="bold")

    warning(ax, 0.255, 0.505, 0.042)
    ax.text(0.255, 0.405, "No feasibility filtering", ha="center", va="center", fontsize=13, color=RED, fontweight="bold")
    ax.text(0.255, 0.373, "unsafe or unavailable actions can pass through", ha="center", va="center", fontsize=10.4, color=DARK)

    ax.add_patch(Rectangle((0.155, 0.12), 0.22, 0.18, fill=False, edgecolor=DARK, linewidth=1.5, linestyle=(0, (4, 4))))
    warning(ax, 0.255, 0.30, 0.025)
    ax.text(0.255, 0.135, "Opaque scalar reward", ha="center", va="bottom", fontsize=12.5, color=RED, fontweight="bold")
    ax.text(0.255, 0.105, "cost, risk, downtime, and production are mixed", ha="center", va="top", fontsize=9.8, color=DARK)


def draw_right(ax):
    ax.text(0.755, 0.925, "Our methodology perspective", fontsize=22, fontweight="bold", color=DARK, ha="center")
    ax.text(0.555, 0.82, "Structured flow\nand broader context", fontsize=13, fontweight="bold", color=DARK, ha="center", linespacing=1.1)

    box(ax, 0.535, 0.70, 0.105, 0.06, "Sensor and\noperation data", fs=10.4)
    box(ax, 0.535, 0.49, 0.105, 0.06, "Economic and\nresource ledger", fs=10.4)
    ax.text(0.555, 0.38, "health-state informed\nmasking\n\nbusiness-facing\nledger\n\nvalidity before\naction", ha="center", va="center", fontsize=11.1, fontweight="bold", color=DARK, linespacing=1.22)

    # Central health backbone.
    box(ax, 0.655, 0.20, 0.055, 0.60, "", fs=12.5, weight="bold", fc=BLUE_LIGHT, ec=BLUE)
    ax.text(0.682, 0.50, "Health evidence backbone", rotation=90, ha="center", va="center", fontsize=12.2, color=DARK, fontweight="bold")

    box(ax, 0.755, 0.815, 0.205, 0.045, "Governance and operating context", fs=11.7, weight="bold", fc=ORANGE_LIGHT, ec=ORANGE)
    box(ax, 0.755, 0.755, 0.095, 0.045, "Preference\nupdates", fs=10.0, fc="white")
    box(ax, 0.865, 0.755, 0.095, 0.045, "Domain and\nresource rules", fs=10.0, fc="white")
    box(ax, 0.77, 0.665, 0.18, 0.06, "Context-conditioned\nvalid action set", fs=11.0, weight="bold", fc=BLUE_LIGHT, ec=BLUE)
    box(ax, 0.79, 0.58, 0.14, 0.045, "Feasibility boundary", fs=10.6, weight="bold", fc=GREEN_LIGHT, ec=GREEN)
    box(ax, 0.75, 0.465, 0.09, 0.055, "Policy\nlogic", fs=10.3)
    box(ax, 0.86, 0.465, 0.09, 0.055, "Valid action\nselection", fs=10.3)
    box(ax, 0.80, 0.37, 0.12, 0.045, "Action quality\nestimates", fs=10.0)

    # Ledger stack.
    for dx, dy in [(0.0, 0.0), (-0.018, 0.018), (-0.036, 0.036), (-0.054, 0.054)]:
        box(ax, 0.74 + dx, 0.18 + dy, 0.15, 0.085, "Consequence ledger\n(decomposed outcomes)" if dx == 0 else "", fs=10.0, weight="bold", fc="white", ec=DARK, lw=1.2)
    ax.add_patch(FancyBboxPatch((0.65, 0.08), 0.29, 0.045, boxstyle="round,pad=0.012,rounding_size=0.015", facecolor=BLUE, edgecolor=BLUE, linewidth=1.2))
    ax.text(0.795, 0.102, "health-guided masking with auditable consequences", ha="center", va="center", fontsize=10.4, color="white", fontweight="bold")

    # Arrows.
    arrow(ax, (0.64, 0.73), (0.655, 0.70), color=BLUE)
    arrow(ax, (0.64, 0.52), (0.655, 0.50), color=BLUE)
    arrow(ax, (0.71, 0.70), (0.77, 0.695), color=BLUE)
    arrow(ax, (0.802, 0.755), (0.82, 0.725), color=ORANGE)
    arrow(ax, (0.912, 0.755), (0.91, 0.725), color=ORANGE)
    arrow(ax, (0.86, 0.665), (0.86, 0.625), color=GREEN)
    arrow(ax, (0.86, 0.58), (0.86, 0.52), color=GREEN)
    arrow(ax, (0.84, 0.492), (0.86, 0.492), color=DARK)
    arrow(ax, (0.86, 0.465), (0.86, 0.415), color=DARK)
    arrow(ax, (0.80, 0.465), (0.78, 0.305), color=BLUE, rad=0.10)
    arrow(ax, (0.86, 0.37), (0.82, 0.305), color=BLUE, rad=-0.10)
    arrow(ax, (0.71, 0.34), (0.74, 0.24), color=BLUE)
    arrow(ax, (0.89, 0.24), (0.975, 0.24), color=BLUE)
    arrow(ax, (0.89, 0.205), (0.975, 0.205), color=BLUE)
    arrow(ax, (0.89, 0.17), (0.975, 0.17), color=BLUE)
    ax.text(0.975, 0.255, "interpretable\noutcomes", fontsize=9.7, color=BLUE, ha="left", va="center", linespacing=1.05)
    ax.text(0.975, 0.205, "auditable\ncontext", fontsize=9.7, color=BLUE, ha="left", va="center", linespacing=1.05)
    ax.text(0.975, 0.155, "safe actions\nonly", fontsize=9.7, color=BLUE, ha="left", va="center", linespacing=1.05)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(18, 9.6))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.plot([0.515, 0.515], [0.08, 0.88], color=LINE_GREY, lw=1.4)

    draw_left(ax)
    draw_right(ax)

    png = FIG_DIR / f"{OUT_STEM}.png"
    pdf = FIG_DIR / f"{OUT_STEM}.pdf"
    svg = FIG_DIR / f"{OUT_STEM}.svg"
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(svg, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(png)
    print(pdf)
    print(svg)


if __name__ == "__main__":
    main()
