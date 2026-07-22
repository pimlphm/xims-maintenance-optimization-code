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
OUT_STEM = "methodology_perspective_gap_comparison"


DARK = "#182235"
MUTED = "#687486"
LINE = "#CBD3DD"
RED = "#B42318"
RED_BG = "#FFF1F0"
BLUE = "#0B5A78"
BLUE_BG = "#E5F3F8"
GREEN = "#1D7F54"
GREEN_BG = "#EAF6EF"
ORANGE = "#B85C00"
ORANGE_BG = "#FFF3E5"
PANEL = "#FBFCFD"


def add_box(
    ax,
    x,
    y,
    w,
    h,
    text,
    *,
    fc="white",
    ec=DARK,
    color=DARK,
    fs=12,
    weight="normal",
    lw=1.6,
    radius=0.018,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.012,rounding_size={radius}",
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
        linespacing=1.13,
        zorder=3,
    )
    return patch


def add_arrow(ax, start, end, *, color=DARK, lw=2.0, rad=0.0, ms=14, style="-|>", alpha=1.0, zorder=4):
    arr = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=ms,
        linewidth=lw,
        color=color,
        alpha=alpha,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=4,
        shrinkB=4,
        zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def draw_traditional(ax):
    ax.text(0.06, 0.90, "Traditional research view", fontsize=21, fontweight="bold", color=DARK)
    ax.text(
        0.06,
        0.855,
        "Maintenance is usually formulated as an optimization pipeline.",
        fontsize=12.5,
        color=MUTED,
    )

    add_box(ax, 0.055, 0.70, 0.115, 0.075, "State or\nhealth proxy", fs=12.2)
    add_box(ax, 0.225, 0.70, 0.115, 0.075, "Policy\noptimizer", fs=12.2)
    add_box(ax, 0.395, 0.70, 0.115, 0.075, "Maintenance\naction", fs=12.2)
    add_box(ax, 0.225, 0.55, 0.115, 0.075, "Scalar\nreturn", fs=12.2)
    for label, x, y in [("1", 0.062, 0.762), ("2", 0.232, 0.762), ("3", 0.402, 0.762), ("4", 0.232, 0.612)]:
        add_box(ax, x, y, 0.022, 0.022, label, fc=BLUE_BG, ec=BLUE, color=BLUE, fs=8.5, weight="bold", lw=1.0, radius=0.010)

    add_arrow(ax, (0.17, 0.737), (0.225, 0.737))
    add_arrow(ax, (0.34, 0.737), (0.395, 0.737))
    add_arrow(ax, (0.453, 0.70), (0.285, 0.625), rad=-0.05)
    add_arrow(ax, (0.235, 0.55), (0.105, 0.70), rad=-0.13)

    gap_text = (
        "Concrete gap manifestations\n"
        "health proxy does not govern validity\n"
        "infeasible actions are handled after selection\n"
        "cost, risk, downtime, and production are scalarized\n"
        "degradation and resource planning remain separated\n"
        "preference changes require manual retuning"
    )
    add_box(
        ax,
        0.065,
        0.315,
        0.435,
        0.155,
        gap_text,
        fc=RED_BG,
        ec="#E5AAA5",
        color=RED,
        fs=9.2,
        weight="normal",
        lw=1.15,
    )


def draw_reframe_arrow(ax):
    add_arrow(ax, (0.535, 0.70), (0.615, 0.70), color=ORANGE, lw=3.0, ms=20)
    ax.text(
        0.552,
        0.765,
        "reframing",
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color=ORANGE,
        linespacing=1.1,
    )


def draw_our_view(ax):
    ax.text(0.64, 0.90, "Our methodology perspective", fontsize=21, fontweight="bold", color=DARK)
    ax.text(
        0.64,
        0.855,
        "Maintenance is treated as a governed decision system, not only a reward maximizer.",
        fontsize=12.5,
        color=MUTED,
    )

    add_box(ax, 0.64, 0.73, 0.25, 0.06, "1  State becomes health evidence\nfor decision validity", fs=11.4, weight="bold", fc=BLUE_BG, ec=BLUE)
    add_box(ax, 0.64, 0.635, 0.25, 0.06, "2  Policy is constrained by a\nfeasible decision boundary", fs=11.1, weight="bold", fc=GREEN_BG, ec=GREEN)
    add_box(ax, 0.64, 0.54, 0.25, 0.06, "3  Action is selected only inside\nthe valid operating space", fs=11.0, weight="bold", fc="white", ec=DARK)
    add_box(ax, 0.64, 0.445, 0.25, 0.06, "4  Scalar reward is expanded into\na business consequence ledger", fs=10.9, weight="bold", fc=BLUE_BG, ec=BLUE)
    add_box(ax, 0.64, 0.35, 0.25, 0.06, "5  External context and preference\nupdates enter the same loop", fs=10.9, weight="bold", fc=ORANGE_BG, ec=ORANGE)

    add_arrow(ax, (0.765, 0.73), (0.765, 0.695), color=BLUE, lw=2.4)
    add_arrow(ax, (0.765, 0.635), (0.765, 0.60), color=GREEN, lw=2.4)
    add_arrow(ax, (0.765, 0.54), (0.765, 0.505), color=DARK, lw=2.4)
    add_arrow(ax, (0.765, 0.445), (0.765, 0.41), color=BLUE, lw=2.4)

    add_arrow(ax, (0.89, 0.38), (0.89, 0.76), color=ORANGE, lw=2.0, rad=-0.18)
    ax.text(
        0.925,
        0.57,
        "closed loo<LOCAL_PATH>",
        fontsize=10.4,
        color=ORANGE,
        ha="left",
        va="center",
        linespacing=1.1,
    )


def draw_bottom_comparison(ax):
    ax.add_patch(Rectangle((0.055, 0.055), 0.89, 0.205, facecolor=PANEL, edgecolor="#D8E0EA", linewidth=1.4))
    ax.text(0.07, 0.235, "What the gap looks like, and what changes in our view", fontsize=15.8, fontweight="bold", color=DARK)

    rows = [
        ("Health semantics", "input or explanation", "governing evidence"),
        ("Feasibility", "penalty or post-check", "pre-decision boundary"),
        ("Reward meaning", "single aggregate score", "auditable consequence ledger"),
        ("System coupling", "separate degradation/scheduling models", "one evaluation sandbox"),
        ("Preference change", "manual redesign or retuning", "context update under validation"),
    ]
    headers = ["Dimension", "Traditional manifestation", "Our methodological view"]
    xs = [0.075, 0.315, 0.645]
    ax.text(xs[0], 0.205, headers[0], fontsize=10.6, fontweight="bold", color=DARK)
    ax.text(xs[1], 0.205, headers[1], fontsize=10.6, fontweight="bold", color=RED)
    ax.text(xs[2], 0.205, headers[2], fontsize=10.6, fontweight="bold", color=BLUE)
    for i, (dim, trad, ours) in enumerate(rows):
        y = 0.177 - i * 0.028
        ax.text(xs[0], y, dim, fontsize=9.6, fontweight="bold", color=DARK, va="center")
        ax.text(xs[1], y, trad, fontsize=9.4, color=DARK, va="center")
        ax.text(xs[2], y, ours, fontsize=9.4, color=DARK, va="center")
        ax.plot([0.07, 0.93], [y - 0.014, y - 0.014], color="#E8EDF3", lw=0.8)
    for x in [0.29, 0.62]:
        ax.plot([x, x], [0.075, 0.215], color="#D8E0EA", lw=1.0)


def draw_cross_links(ax):
    links = [
        ((0.17, 0.752), (0.635, 0.760), BLUE),
        ((0.34, 0.752), (0.635, 0.665), GREEN),
        ((0.51, 0.737), (0.635, 0.570), DARK),
        ((0.34, 0.585), (0.635, 0.475), BLUE),
    ]
    for start, end, color in links:
        add_arrow(ax, start, end, color=color, lw=1.15, rad=0.0, ms=9, style="-|>", alpha=0.62, zorder=1.2)

    ax.add_patch(
        FancyBboxPatch(
            (0.60, 0.315),
            0.325,
            0.50,
            boxstyle="round,pad=0.012,rounding_size=0.025",
            linewidth=1.5,
            linestyle=(0, (4, 3)),
            edgecolor=ORANGE,
            facecolor="none",
            zorder=1,
        )
    )
    ax.text(
        0.918,
        0.805,
        "broader scop<LOCAL_PATH>",
        fontsize=9.1,
        color=ORANGE,
        ha="left",
        va="top",
        linespacing=1.05,
    )


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(16, 9.2))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.plot([0.565, 0.565], [0.30, 0.885], color=LINE, lw=1.8)
    draw_traditional(ax)
    draw_reframe_arrow(ax)
    draw_our_view(ax)
    draw_cross_links(ax)
    draw_bottom_comparison(ax)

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
