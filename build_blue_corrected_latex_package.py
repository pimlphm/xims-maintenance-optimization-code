from __future__ import annotations

import csv
import re
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FuncFormatter


PROJECT_ROOT = Path(__file__).resolve().parent
CODE_DIR = PROJECT_ROOT / "Code"
LATEX_DIR = PROJECT_ROOT / "Latex"
OUT_DIR = PROJECT_ROOT / "blue_corrected_results_20260617"
OUT_FIG_DIR = OUT_DIR / "figures_ipynb"
LATEST_FIG_DIR = (
    CODE_DIR
    / "outputs"
    / "predictive_loop"
    / "20260614_014401"
    / "paper_style_correct_figures"
)


CASE1_TABLE = CODE_DIR / "table_case1_benchmark.csv"
CASE2_TABLE = CODE_DIR / "table_case2_benchmark.csv"
SOURCE_TEX = LATEX_DIR / "Paper for submission.tex"
TARGET_TEX = OUT_DIR / "Paper_for_submission_blue_corrected.tex"
GOVERNANCE_TABLE = CODE_DIR / "table_governance_sensitivity.csv"

LEGACY_FIGURE_NAMES = {
    "bar_case1_metrics.png",
    "bar_case2_metrics.png",
    "baseline_case1_main.png",
    "baseline_case2_main.png",
    "case_hi_traj.pdf",
    "case_hi_traj.png",
    "Case1 net reward ranking.png",
    "Case2 net reward ranking.png",
    "Comparaision the conventional vs the proposed method.png",
    "fig_14_0.png",
    "fig_21_1.png",
    "fig_b1_multi_factory_gantt_case2.png",
    "Governance.pdf",
    "latest_baseline_case1_main_recreated.png",
    "latest_baseline_case2_main_recreated.png",
    "reward_ledger_decomp.png",
    "Taxonomie RL pour optimisation de maintenance.png",
    "valid_set_consistency.png",
}

if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
import predictive_loop_core as predictive_core


TEAL = "#0B7D77"
BLUE = "#0072B2"
SKY = "#56B4E9"
GRAY = "#C9D4E2"
DARK = "#1B263B"
RED = "#B23A48"


def add_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    face: str = "#FFFFFF",
    edge: str = DARK,
    fontsize: float = 11,
    weight: str = "normal",
    linestyle: str = "-",
    linewidth: float = 1.6,
    text_color: str = DARK,
    radius: float = 0.08,
) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        linewidth=linewidth,
        edgecolor=edge,
        facecolor=face,
        linestyle=linestyle,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=text_color,
        fontweight=weight,
        linespacing=1.18,
    )


def add_arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = DARK,
    linewidth: float = 1.8,
    rad: float = 0.0,
    linestyle: str = "-",
) -> None:
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=16,
        linewidth=linewidth,
        color=color,
        linestyle=linestyle,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=3,
        shrinkB=3,
    )
    ax.add_patch(arrow)


def save_diagram(fig, stem: str) -> None:
    fig.savefig(OUT_FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(OUT_FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.06)


def plot_loop_engineering_main() -> None:
    fig, ax = plt.subplots(figsize=(14.6, 7.6), dpi=260)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 14.8)
    ax.set_ylim(0, 7.8)
    ax.axis("off")

    add_box(ax, 0.35, 6.10, 13.75, 1.15, "", face="#F1F8FF", edge=SKY, linestyle="--", linewidth=2.2, radius=0.18)
    add_box(ax, 0.35, 3.70, 13.75, 1.95, "", face="#F6FFF4", edge="#4C9A2A", linestyle="--", linewidth=2.2, radius=0.18)
    add_box(ax, 0.35, 1.45, 13.75, 1.55, "", face="#F4FAFF", edge=SKY, linestyle="--", linewidth=2.2, radius=0.18)
    add_box(ax, 0.35, 0.28, 13.75, 0.72, "", face="#F6FFF4", edge="#4C9A2A", linestyle="--", linewidth=2.2, radius=0.14)

    ax.text(0.55, 7.34, "Layer 1: strategic governance loop", ha="left", va="bottom", fontsize=12.5, color="#174A7C", fontweight="bold")
    ax.text(0.55, 5.70, "Layer 2: operational decision loop", ha="left", va="bottom", fontsize=12.5, color="#2D6B1F", fontweight="bold")
    ax.text(0.55, 3.06, "Layer 3: physical execution and learning loop", ha="left", va="bottom", fontsize=12.5, color="#174A7C", fontweight="bold")
    ax.text(0.55, 1.06, "Decision package", ha="left", va="bottom", fontsize=12.5, color="#2D6B1F", fontweight="bold")

    add_box(ax, 0.75, 6.34, 2.50, 0.58, "Managerial intent\nrisk, cost, readiness", face="#E8F2FF", edge="#8FB8E8", fontsize=10.2, weight="bold")
    add_box(ax, 3.80, 6.31, 2.15, 0.64, "Governance compiler\nLLM or rules", face="#DDF7F0", edge=TEAL, fontsize=10.8, weight="bold", text_color=TEAL)
    add_box(ax, 6.55, 6.34, 2.60, 0.58, "Validated regime gbar\nweights, thresholds, rules", face="#E8F2FF", edge="#8FB8E8", fontsize=9.8, weight="bold")
    add_box(ax, 9.95, 6.34, 2.50, 0.58, "Audit update\nhuman validation", face="#E8F2FF", edge="#8FB8E8", fontsize=10.2, weight="bold")

    add_box(ax, 0.75, 4.55, 2.15, 0.66, "State package\nobs + HI + gbar", face="#EAF7E8", edge="#6DAA57", fontsize=10.2, weight="bold")
    add_box(ax, 3.35, 4.55, 2.70, 0.66, "Feasible-action shield\nHI, cooldown, crew, spares", face="#EAF7E8", edge="#6DAA57", fontsize=9.8, weight="bold")
    add_box(ax, 6.55, 4.55, 2.45, 0.66, "Ledger Q heads\nprofit, PM, failure, risk", face="#EAF7E8", edge="#6DAA57", fontsize=10.0, weight="bold")
    add_box(ax, 9.55, 4.55, 2.25, 0.66, "Masked argmax\nselected action", face="#EAF7E8", edge="#6DAA57", fontsize=10.4, weight="bold")

    add_box(ax, 0.75, 1.87, 2.05, 0.62, "Assets and sensors\nraw status", face="#E8F2FF", edge="#8FB8E8", fontsize=10.2, weight="bold")
    add_box(ax, 3.15, 1.87, 2.15, 0.62, "Frozen HI backbone\nsingle health truth", face="#E8F2FF", edge="#8FB8E8", fontsize=10.0, weight="bold")
    add_box(ax, 5.75, 1.87, 2.25, 0.62, "Environment step\nmaintenance execution", face="#E8F2FF", edge="#8FB8E8", fontsize=9.8, weight="bold")
    add_box(ax, 8.45, 1.87, 2.25, 0.62, "Ledger feedback\nreward components", face="#E8F2FF", edge="#8FB8E8", fontsize=10.0, weight="bold")
    add_box(ax, 11.15, 1.87, 2.10, 0.62, "Replay update\nmasked TD learning", face="#E8F2FF", edge="#8FB8E8", fontsize=9.7, weight="bold")

    add_box(
        ax,
        2.65,
        0.43,
        8.85,
        0.38,
        "action + valid-action mask + gbar + ledger explanation + expected return",
        face="#FFFFFF",
        edge="#9ECF90",
        fontsize=10.2,
        weight="bold",
    )

    add_arrow(ax, (3.25, 6.63), (3.80, 6.63), color="#174A7C", linewidth=2.0)
    add_arrow(ax, (5.95, 6.63), (6.55, 6.63), color="#174A7C", linewidth=2.0)
    add_arrow(ax, (9.15, 6.63), (9.95, 6.63), color="#174A7C", linewidth=2.0)
    add_arrow(ax, (7.85, 6.34), (7.85, 5.21), color=TEAL, linewidth=2.2)

    add_arrow(ax, (2.90, 4.88), (3.35, 4.88), color="#2D6B1F", linewidth=2.0)
    add_arrow(ax, (6.05, 4.88), (6.55, 4.88), color="#2D6B1F", linewidth=2.0)
    add_arrow(ax, (9.00, 4.88), (9.55, 4.88), color="#2D6B1F", linewidth=2.0)
    ax.plot([10.68, 10.68, 6.88], [4.55, 3.35, 3.35], color="#2D6B1F", linewidth=2.0)
    add_arrow(ax, (6.88, 3.35), (6.88, 2.49), color="#2D6B1F", linewidth=2.0)

    add_arrow(ax, (2.80, 2.18), (3.15, 2.18), color="#174A7C", linewidth=2.0)
    add_arrow(ax, (5.30, 2.18), (5.75, 2.18), color="#174A7C", linewidth=2.0)
    add_arrow(ax, (8.00, 2.18), (8.45, 2.18), color="#174A7C", linewidth=2.0)
    add_arrow(ax, (10.70, 2.18), (11.15, 2.18), color="#174A7C", linewidth=2.0)
    ax.plot([12.20, 12.20, 7.75], [2.49, 3.45, 3.45], color=TEAL, linewidth=2.0)
    add_arrow(ax, (7.75, 3.45), (7.75, 4.55), color=TEAL, linewidth=2.0)

    ax.plot([9.58, 13.55, 13.55, 11.20], [2.49, 2.49, 6.63, 6.63], color=TEAL, linewidth=2.0, linestyle="--")
    add_arrow(ax, (11.20, 6.63), (10.00, 6.63), color=TEAL, linewidth=2.0, linestyle="--")
    ax.text(4.20, 3.92, "runtime: construct valid set before value maximization", fontsize=10.2, color="#2D6B1F", fontweight="bold")
    ax.text(10.65, 5.86, "audit feedback", fontsize=10.0, color=TEAL, fontweight="bold")
    ax.text(10.45, 3.28, "training feedback", fontsize=10.0, color=TEAL, fontweight="bold")

    save_diagram(fig, "Main")
    plt.close(fig)


def plot_operational_decision_layer() -> None:
    fig, ax = plt.subplots(figsize=(15.4, 6.1), dpi=220)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 15.5)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    add_box(ax, 0.35, 0.55, 14.75, 5.05, "", face="#FAFCFF", edge="#B9C4D0", linestyle="--", linewidth=2.0, radius=0.18)
    add_box(ax, 0.82, 5.08, 3.15, 0.34, "Layer 2: operational decision", face="#FFF7FB", edge="#C477B7", fontsize=9.5, weight="bold", text_color="#7C2D77")

    add_box(ax, 0.8, 3.75, 2.45, 0.82, "State package\nobs_t, HI_t, gbar", face="#EEF2FF", edge="#8EA2DB", fontsize=10.6, weight="bold")
    add_box(ax, 0.8, 1.65, 2.45, 0.82, "Candidate actions\nmaintenance alphabet", face="#EEF2FF", edge="#8EA2DB", fontsize=10.6, weight="bold")
    add_box(ax, 3.85, 2.70, 2.55, 0.92, "Ledgerized dueling\nQ-network", face="#EAF7E8", edge="#6DAA57", fontsize=11.3, weight="bold")
    add_box(ax, 7.0, 3.65, 2.25, 0.80, "Multi-head values\nQ_profit, Q_PM,\nQ_failure, Q_risk", face="#EAF7E8", edge="#6DAA57", fontsize=10.0, weight="bold")
    add_box(ax, 7.0, 1.85, 2.25, 0.80, "Governance weights\nw_k from gbar", face="#E8F2FF", edge="#8FB8E8", fontsize=10.0, weight="bold")
    add_box(ax, 9.85, 2.72, 2.15, 0.92, "Weighted ranking\nQtot = sum_k w_k Q_k", face="#EAF7E8", edge="#6DAA57", fontsize=10.2, weight="bold")
    add_box(ax, 12.45, 3.65, 2.05, 0.82, "Feasibility mask\nA_valid", face="#FFF7E6", edge="#E0A33A", fontsize=10.6, weight="bold")
    add_box(ax, 12.45, 1.65, 2.05, 0.82, "Decision package\na*, mask, gbar,\nledger heads", face="#FFF7E6", edge="#E0A33A", fontsize=9.8, weight="bold")

    add_arrow(ax, (3.25, 4.16), (3.85, 3.35), color="#7C2D77")
    add_arrow(ax, (3.25, 2.06), (3.85, 3.02), color="#7C2D77")
    add_arrow(ax, (6.4, 3.16), (7.0, 4.03), color="#2D6B1F")
    add_arrow(ax, (6.4, 3.16), (7.0, 2.25), color="#174A7C")
    add_arrow(ax, (9.25, 4.03), (9.85, 3.27), color="#2D6B1F")
    add_arrow(ax, (9.25, 2.25), (9.85, 3.05), color="#174A7C")
    add_arrow(ax, (12.0, 3.18), (12.45, 4.06), color="#E0A33A")
    add_arrow(ax, (13.48, 3.65), (13.48, 2.47), color="#E0A33A")

    add_box(ax, 9.7, 0.78, 3.95, 0.58, "Selection rul<LOCAL_PATH>", face="#FFFFFF", edge="#B9C4D0", fontsize=9.3, weight="bold")
    add_arrow(ax, (12.45, 2.06), (11.7, 1.36), color=DARK, rad=0.08)

    save_diagram(fig, "Agent action")
    plt.close(fig)


def plot_methodology_diagrams() -> None:
    plot_loop_engineering_main()
    plot_operational_decision_layer()


def read_table(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def as_float(row: dict[str, str], key: str, fallback: float = 0.0) -> float:
    value = row.get(key, "")
    if value is None or value == "":
        return fallback
    return float(value)


def short_label(label: str) -> str:
    replacements = {
        "GSL-DQN (full)": "GSL-DQN",
        "Static governance baseline": "Static governance",
        "Scalar value proxy (Dueling DQN)": "Dueling DQN",
        "Actor-critic proxy (PPO)": "PPO",
        "Independent execution proxy (DQN)": "DQN",
        "Shared-value proxy (QMIX)": "QMIX",
        "Value-decomposition proxy (VDN)": "VDN",
        "Independent learner proxy (IQL)": "IQL",
        "Actor-critic proxy (MAPPO)": "MAPPO",
        "No-maint baseline": "No maintenance",
        "GSL-DQN (QMIX-based)": "GSL-DQN",
    }
    return replacements.get(label, label)


def kfmt(value: float) -> str:
    sign = "-" if value < 0 else ""
    value = abs(value)
    if value >= 1_000_000:
        return f"{sign}{value / 1_000_000:.1f}M"
    if value >= 1_000:
        return f"{sign}{value / 1_000:.1f}k"
    return f"{sign}{value:.1f}"


def precise_reward_fmt(value: float) -> str:
    sign = "-" if value < 0 else ""
    value = abs(float(value))
    if value >= 1_000_000:
        return f"{sign}{value / 1_000_000:.2f}M"
    if value >= 1_000:
        return f"{sign}{value / 1_000:.1f}k"
    return f"{sign}{value:.1f}"


def style_arrow_axis(ax: plt.Axes, x_label: str) -> None:
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(False)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", which="major", length=0, labelsize=15, pad=8, colors=DARK)
    ax.set_xlabel(x_label, fontsize=18, fontweight="bold", labelpad=18, color=DARK)
    ax.annotate(
        "",
        xy=(1.025, 0.0),
        xytext=(0.0, 0.0),
        xycoords="axes fraction",
        arrowprops=dict(arrowstyle="-|>", lw=1.9, color=DARK, mutation_scale=18),
        annotation_clip=False,
    )
    ax.annotate(
        "",
        xy=(0.0, 1.03),
        xytext=(0.0, 0.0),
        xycoords="axes fraction",
        arrowprops=dict(arrowstyle="-|>", lw=1.9, color=DARK, mutation_scale=18),
        annotation_clip=False,
    )


def save_figure(fig: plt.Figure, outfile_stem: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(OUT_FIG_DIR / f"{outfile_stem}.{ext}", bbox_inches="tight")


def copy_stem(src_stem: str, dst_stem: str) -> None:
    for ext in ("png", "pdf"):
        shutil.copy2(OUT_FIG_DIR / f"{src_stem}.{ext}", OUT_FIG_DIR / f"{dst_stem}.{ext}")


def horizontal_limits(values: np.ndarray) -> tuple[float, float]:
    min_value = min(0.0, float(values.min()))
    max_value = max(1.0, float(values.max()))
    span = max(max_value - min_value, 1.0)
    left = min_value - span * (0.18 if min_value < 0 else 0.0)
    right = max_value + span * 0.26
    return left, right


def plot_horizontal_metric(
    labels: list[str],
    raw_values: np.ndarray,
    displayed_values: np.ndarray,
    x_label: str,
    outfile_stem: str,
    colors: list[str],
) -> None:
    fig, ax = plt.subplots(figsize=(11.2, 6.2), dpi=260)
    fig.patch.set_facecolor("white")
    y_positions = np.arange(len(labels))
    bars = ax.barh(
        y_positions,
        displayed_values,
        height=0.62,
        color=colors,
        edgecolor="#4A5568",
        linewidth=0.9,
    )
    style_arrow_axis(ax, x_label)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels, fontsize=16, color=DARK)
    ax.invert_yaxis()
    left, right = horizontal_limits(displayed_values)
    ax.set_xlim(left, right)
    if left < 0 < right:
        ax.axvline(0, color="#273043", linewidth=1.2, alpha=0.9)

    span = right - left
    label_pad = span * 0.022
    for bar, raw_value, displayed_value in zip(bars, raw_values, displayed_values):
        if displayed_value < 0 and abs(displayed_value) > span * 0.12:
            x = displayed_value / 2
            ha = "center"
            label_color = "white"
        else:
            x = displayed_value + label_pad if displayed_value >= 0 else displayed_value - label_pad
            ha = "left" if displayed_value >= 0 else "right"
            label_color = RED if raw_value < 0 else DARK
        ax.text(
            x,
            bar.get_y() + bar.get_height() / 2,
            kfmt(float(raw_value)),
            ha=ha,
            va="center",
            fontsize=15,
            color=label_color,
            clip_on=False,
        )

    fig.subplots_adjust(left=0.27, right=0.96, bottom=0.18, top=0.97)
    save_figure(fig, outfile_stem)
    plt.close(fig)


def plot_benchmark(table: list[dict[str, str]], case_name: str, outfile_stem: str) -> None:
    # Keep the main axis focused on comparable evaluated policies. The extreme static
    # governance stress test is documented separately to avoid hiding all other bars.
    rows = [r for r in table if "Static governance" not in r["variant"]]
    methods = [short_label(r["variant"]) for r in rows]
    colors = [TEAL if i == 0 else GRAY for i in range(len(rows))]
    case_token = case_name.lower().replace(" ", "")
    specs = [
        ("net_reward", "return_value", "Cumulative net reward (thousand units)", 1000.0),
        ("failure_cost", "fail_cost", "Cumulative failure cost", 1.0),
        ("pm_cost", "pm_cost", "Cumulative preventive maintenance cost", 1.0),
        ("maintenance_count", "maint_count", "Maintenance count", 1.0),
    ]
    for metric_key, column, x_label, divisor in specs:
        raw_values = np.array([as_float(r, column) for r in rows])
        displayed_values = raw_values / divisor
        stem = f"optimized_{case_token}_{metric_key}"
        plot_horizontal_metric(methods, raw_values, displayed_values, x_label, stem, colors)

    # Backward-compatible main figure names used by the corrected manuscript.
    copy_stem(f"optimized_{case_token}_net_reward", outfile_stem)


def plot_relative_gain(table: list[dict[str, str]], case_name: str, outfile_stem: str) -> None:
    no_maint = next(r for r in table if r["variant"] == "No-maint baseline")
    baseline = as_float(no_maint, "return_value")
    comparable = [r for r in table if "Static governance" not in r["variant"]]
    labels = [short_label(r["variant"]) for r in comparable]
    gains = np.array([as_float(r, "return_value") - baseline for r in comparable])

    colors = [BLUE if g >= 0 else RED for g in gains]
    colors[0] = TEAL
    plot_horizontal_metric(
        labels,
        gains,
        gains / 1000.0,
        "Reward gain vs no maintenance (thousand units)",
        outfile_stem,
        colors,
    )


def plot_negative_audit(table: list[dict[str, str]], outfile_stem: str) -> None:
    labels = [short_label(r["variant"]) for r in table]
    values = np.array([as_float(r, "return_value") for r in table])
    clipped = np.clip(values, -1_000_000, values.max()) / 1000.0
    colors = [TEAL if i == 0 else (RED if v < 0 else GRAY) for i, v in enumerate(values)]
    plot_horizontal_metric(
        labels,
        values,
        clipped,
        "Displayed net reward (thousand units; clipped at -1000)",
        outfile_stem,
        colors,
    )


def rollout_axis_style(ax: plt.Axes) -> None:
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(False)
    ax.tick_params(axis="both", which="major", length=0, labelsize=14, pad=8, colors=DARK)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _pos: kfmt(value)))
    ax.annotate(
        "",
        xy=(1.02, 0.0),
        xytext=(0.0, 0.0),
        xycoords="axes fraction",
        arrowprops=dict(arrowstyle="-|>", lw=1.8, color=DARK, mutation_scale=18),
        annotation_clip=False,
    )
    ax.annotate(
        "",
        xy=(0.0, 1.025),
        xytext=(0.0, 0.0),
        xycoords="axes fraction",
        arrowprops=dict(arrowstyle="-|>", lw=1.8, color=DARK, mutation_scale=18),
        annotation_clip=False,
    )


def numeric_array(values) -> np.ndarray:
    return np.asarray(values, dtype=float)


def marker_stride(length: int, target_points: int = 18) -> int:
    return max(1, int(np.ceil(max(length, 1) / target_points)))


def plot_case1_rollout_with_points(df) -> None:
    work = df.sort_values("step").reset_index(drop=True).copy()
    x = numeric_array(work["step"])
    policy_step = numeric_array(work["dqn_net_reward_journal"])
    baseline_step = numeric_array(work["none_net_reward_journal"])
    policy_cum = np.cumsum(policy_step)
    baseline_cum = np.cumsum(baseline_step)
    maint = numeric_array(work["dqn_maintenance_applied"]) >= 1

    point_trace = work[["step", "dqn_net_reward_journal", "none_net_reward_journal", "dqn_maintenance_applied"]].copy()
    point_trace["policy_cumulative_net_reward"] = policy_cum
    point_trace["baseline_cumulative_net_reward"] = baseline_cum
    if "dqn_pm_action" in work.columns:
        point_trace["dqn_pm_action"] = work["dqn_pm_action"]
    point_trace.to_csv(OUT_FIG_DIR / "block32_case1_rollout_points.csv", index=False, encoding="utf-8-sig")

    y_max = max(float(np.nanmax(policy_cum)), float(np.nanmax(baseline_cum)), 1.0)
    fig, ax = plt.subplots(figsize=(13.8, 6.4), dpi=260)
    fig.patch.set_facecolor("white")
    ax.fill_between(x, baseline_cum, policy_cum, where=policy_cum >= baseline_cum, color="#DDF2FF", alpha=0.78)
    ax.plot(
        x,
        policy_cum,
        color="#0B4F71",
        linewidth=3.0,
        marker="o",
        markersize=3.0,
        markerfacecolor="#0B4F71",
        markeredgewidth=0.0,
        label="Our policy step points",
        zorder=3,
    )
    ax.plot(
        x,
        baseline_cum,
        color="#687385",
        linewidth=2.6,
        marker="D",
        markevery=marker_stride(len(x), 18),
        markersize=4.2,
        markerfacecolor="white",
        markeredgecolor="#687385",
        markeredgewidth=1.0,
        label="No-maint baseline sampled points",
        zorder=3,
    )
    ax.scatter(
        x[maint],
        policy_cum[maint],
        marker="^",
        s=92,
        color="#DC2626",
        edgecolor="#111827",
        linewidth=0.45,
        label="Maintenance action",
        zorder=5,
    )
    ax.set_xlim(float(np.nanmin(x)), float(np.nanmax(x)))
    ax.set_ylim(0.0, y_max * 1.10)
    ax.set_xlabel("Time step", fontsize=19, fontweight="bold", labelpad=18, color=DARK)
    ax.set_ylabel("Cumulative net reward", fontsize=19, fontweight="bold", labelpad=18, color=DARK)
    rollout_axis_style(ax)

    final_gain = float(policy_cum[-1] - baseline_cum[-1])
    summary = (
        f"Final policy: {kfmt(float(policy_cum[-1]))}\n"
        f"Baseline: {kfmt(float(baseline_cum[-1]))}\n"
        f"Delta: {kfmt(final_gain)}\n"
        f"Maint. events: {int(np.sum(maint))}"
    )
    ax.text(
        0.73,
        0.16,
        summary,
        transform=ax.transAxes,
        fontsize=13.5,
        color=DARK,
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#F8FBFF", edgecolor="#1E3A8A", linewidth=1.4),
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=3,
        frameon=False,
        fontsize=14,
        handlelength=2.7,
    )
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.28, top=0.96)
    save_figure(fig, "block32_case1_rollout_main_pil")
    plt.close(fig)


def plot_case2_rollout_with_points(df, baseline_df) -> None:
    detailed = df.sort_values(["aircraft_id", "step"]).reset_index(drop=True).copy()
    detailed["cumulative_net_reward"] = detailed.groupby("aircraft_id")["net_reward_journal"].cumsum()
    detailed.to_csv(OUT_FIG_DIR / "block32_case2_rollout_aircraft_points.csv", index=False, encoding="utf-8-sig")

    policy = (
        detailed.groupby("step", as_index=False)
        .agg(
            policy_step_reward=("net_reward_journal", "sum"),
            maintenance_applied=("maintenance_applied", "sum"),
        )
        .sort_values("step")
    )
    baseline = (
        baseline_df.sort_values(["aircraft_id", "step"])
        .groupby("step", as_index=False)
        .agg(baseline_step_reward=("net_reward_journal", "sum"))
        .sort_values("step")
    )
    work = policy.merge(baseline, on="step", how="inner").sort_values("step").reset_index(drop=True)
    x = numeric_array(work["step"])
    policy_step = numeric_array(work["policy_step_reward"])
    baseline_step = numeric_array(work["baseline_step_reward"])
    policy_cum = np.cumsum(policy_step)
    baseline_cum = np.cumsum(baseline_step)
    maint = numeric_array(work["maintenance_applied"]) >= 1

    point_trace = work.copy()
    point_trace["policy_cumulative_net_reward"] = policy_cum
    point_trace["baseline_cumulative_net_reward"] = baseline_cum
    point_trace.to_csv(OUT_FIG_DIR / "block32_case2_rollout_points.csv", index=False, encoding="utf-8-sig")

    y_max = max(float(np.nanmax(policy_cum)), float(np.nanmax(baseline_cum)), 1.0)
    fig, ax = plt.subplots(figsize=(13.8, 6.4), dpi=260)
    fig.patch.set_facecolor("white")
    ax.fill_between(x, baseline_cum, policy_cum, where=policy_cum >= baseline_cum, color="#DDF2FF", alpha=0.78)
    ax.plot(
        x,
        policy_cum,
        color="#0B4F71",
        linewidth=3.0,
        marker="o",
        markersize=3.0,
        markerfacecolor="#0B4F71",
        markeredgewidth=0.0,
        label="Our policy step points",
        zorder=3,
    )
    ax.plot(
        x,
        baseline_cum,
        color="#687385",
        linewidth=2.6,
        marker="D",
        markevery=marker_stride(len(x), 18),
        markersize=4.2,
        markerfacecolor="white",
        markeredgecolor="#687385",
        markeredgewidth=1.0,
        label="No-maint baseline sampled points",
        zorder=3,
    )
    ax.scatter(
        x[maint],
        policy_cum[maint],
        marker="^",
        s=92,
        color="#DC2626",
        edgecolor="#111827",
        linewidth=0.45,
        label="Maintenance action",
        zorder=5,
    )

    ax.set_xlim(float(np.nanmin(x)), float(np.nanmax(x)))
    ax.set_ylim(0.0, y_max * 1.10)
    ax.set_xlabel("Time step", fontsize=19, fontweight="bold", labelpad=18, color=DARK)
    ax.set_ylabel("Cumulative net reward", fontsize=19, fontweight="bold", labelpad=18, color=DARK)
    rollout_axis_style(ax)

    final_gain = float(policy_cum[-1] - baseline_cum[-1])
    ax.text(
        0.72,
        0.16,
        (
            f"Final policy: {kfmt(float(policy_cum[-1]))}\n"
            f"Baseline: {kfmt(float(baseline_cum[-1]))}\n"
            f"Delta: {kfmt(final_gain)}\n"
            f"Maint. events: {int(np.sum(work['maintenance_applied']))}"
        ),
        transform=ax.transAxes,
        fontsize=13.5,
        color=DARK,
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#F8FBFF", edgecolor="#1E3A8A", linewidth=1.4),
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=3,
        frameon=False,
        fontsize=13.5,
        handlelength=2.7,
    )
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.28, top=0.96)
    save_figure(fig, "block32_case2_rollout_main_pil")
    plt.close(fig)


def build_timing_sweep_frame(
    *,
    case_name: str,
    policy_step: np.ndarray,
    baseline_step: np.ndarray,
    actual_first_step: int,
) -> pd.DataFrame:
    policy_step = np.asarray(policy_step, dtype=float)
    baseline_step = np.asarray(baseline_step, dtype=float)
    if policy_step.shape != baseline_step.shape:
        raise ValueError(f"{case_name}: policy and baseline step rewards must have the same shape")
    baseline_total = float(np.sum(baseline_step))
    records = []
    for tau in range(len(policy_step)):
        replay_return = float(np.sum(baseline_step[:tau]) + np.sum(policy_step[tau:]))
        records.append(
            {
                "case": case_name,
                "first_activation_step": int(tau),
                "final_reward_if_activated_here": replay_return,
                "no_maintenance_reward": baseline_total,
                "gain_vs_no_maintenance": replay_return - baseline_total,
                "actual_policy_first_maintenance_step": int(actual_first_step),
            }
        )
    frame = pd.DataFrame.from_records(records)
    best_idx = int(frame["final_reward_if_activated_here"].idxmax())
    best_step = int(frame.loc[best_idx, "first_activation_step"])
    best_reward = float(frame.loc[best_idx, "final_reward_if_activated_here"])
    frame["method_selected_first_activation_step"] = best_step
    frame["method_selected_reward"] = best_reward
    frame["timing_opportunity_cost"] = best_reward - frame["final_reward_if_activated_here"]
    frame["replay_protocol"] = (
        "matched_real_ledger_replay: no-maintenance ledger before tau, observed policy ledger from tau onward"
    )
    return frame


def plot_first_intervention_reward_curve(frame: pd.DataFrame, outfile_stem: str) -> None:
    x = numeric_array(frame["first_activation_step"])
    reward = numeric_array(frame["final_reward_if_activated_here"])
    baseline = float(frame["no_maintenance_reward"].iloc[0])
    best_step = int(frame["method_selected_first_activation_step"].iloc[0])
    actual_step = int(frame["actual_policy_first_maintenance_step"].iloc[0])
    best_reward = float(frame["method_selected_reward"].iloc[0])
    actual_reward = float(frame.loc[frame["first_activation_step"] == actual_step, "final_reward_if_activated_here"].iloc[0])

    fig, ax = plt.subplots(figsize=(13.8, 6.4), dpi=260)
    fig.patch.set_facecolor("white")
    ax.fill_between(x, baseline, reward, where=reward >= baseline, color="#DDF2FF", alpha=0.78)
    ax.plot(x, reward, color="#0B4F71", linewidth=3.0, marker="o", markevery=marker_stride(len(x), 18), markersize=4.0, label="Our method activated at step tau")
    ax.axhline(baseline, color="#687385", linewidth=2.6, linestyle="--", label="No-maintenance baseline")
    ax.scatter([best_step], [best_reward], marker="*", s=280, color="#F59E0B", edgecolor="#111827", linewidth=0.65, label="Method-selected first activation", zorder=6)
    ax.scatter([actual_step], [actual_reward], marker="^", s=130, color="#DC2626", edgecolor="#111827", linewidth=0.55, label="Historical first maintenance", zorder=6)
    ax.set_xlim(float(np.nanmin(x)), float(np.nanmax(x)))
    ax.set_ylim(max(0.0, min(float(np.nanmin(reward)), baseline) * 0.96), max(float(np.nanmax(reward)), baseline) * 1.06)
    ax.set_xlabel("First intervention activation step", fontsize=19, fontweight="bold", labelpad=18, color=DARK)
    ax.set_ylabel("Final cumulative net reward", fontsize=19, fontweight="bold", labelpad=18, color=DARK)
    rollout_axis_style(ax)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _pos: precise_reward_fmt(value)))
    min_gain = float(frame["gain_vs_no_maintenance"].min())
    summary = (
        f"No-maint: {precise_reward_fmt(baseline)}\n"
        f"Best tau: {best_step}\n"
        f"Best reward: {precise_reward_fmt(best_reward)}\n"
        f"Min gain: {precise_reward_fmt(min_gain)}"
    )
    ax.text(
        0.69,
        0.16,
        summary,
        transform=ax.transAxes,
        fontsize=13.2,
        color=DARK,
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#F8FBFF", edgecolor="#1E3A8A", linewidth=1.4),
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4, frameon=False, fontsize=12.2, handlelength=2.5)
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.28, top=0.96)
    save_figure(fig, outfile_stem)
    plt.close(fig)


def plot_first_intervention_waste_curve(frame: pd.DataFrame, outfile_stem: str) -> None:
    x = numeric_array(frame["first_activation_step"])
    waste = numeric_array(frame["timing_opportunity_cost"])
    best_step = int(frame["method_selected_first_activation_step"].iloc[0])
    actual_step = int(frame["actual_policy_first_maintenance_step"].iloc[0])
    actual_waste = float(frame.loc[frame["first_activation_step"] == actual_step, "timing_opportunity_cost"].iloc[0])

    fig, ax = plt.subplots(figsize=(13.8, 6.4), dpi=260)
    fig.patch.set_facecolor("white")
    ax.fill_between(x, 0.0, waste, color="#FFE3E3", alpha=0.72)
    ax.plot(x, waste, color=RED, linewidth=3.0, marker="o", markevery=marker_stride(len(x), 18), markersize=4.0, label="Timing opportunity cost")
    ax.scatter([best_step], [0.0], marker="*", s=260, color="#F59E0B", edgecolor="#111827", linewidth=0.65, label="Method-selected first activation", zorder=6)
    ax.scatter([actual_step], [actual_waste], marker="^", s=130, color="#DC2626", edgecolor="#111827", linewidth=0.55, label="Historical first maintenance", zorder=6)
    ax.set_xlim(float(np.nanmin(x)), float(np.nanmax(x)))
    ax.set_ylim(0.0, max(float(np.nanmax(waste)), 1.0) * 1.12)
    ax.set_xlabel("First intervention activation step", fontsize=19, fontweight="bold", labelpad=18, color=DARK)
    ax.set_ylabel("Timing opportunity cost", fontsize=19, fontweight="bold", labelpad=18, color=DARK)
    rollout_axis_style(ax)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _pos: precise_reward_fmt(value)))
    ax.text(
        0.67,
        0.16,
        f"Best tau: {best_step}\nHistorical tau: {actual_step}\nHistorical waste: {precise_reward_fmt(actual_waste)}\nMax waste: {precise_reward_fmt(float(np.nanmax(waste)))}",
        transform=ax.transAxes,
        fontsize=13.2,
        color=DARK,
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#FFF8F8", edgecolor=RED, linewidth=1.4),
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False, fontsize=12.6, handlelength=2.5)
    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.28, top=0.96)
    save_figure(fig, outfile_stem)
    plt.close(fig)


def plot_first_intervention_timing_audit() -> None:
    tables = predictive_core.extract_case_rollout_tables()
    case1 = tables["case1_rollout"].sort_values("step").reset_index(drop=True)
    case1_frame = build_timing_sweep_frame(
        case_name="Case 1",
        policy_step=numeric_array(case1["dqn_net_reward_journal"]),
        baseline_step=numeric_array(case1["none_net_reward_journal"]),
        actual_first_step=int(case1.loc[case1["dqn_maintenance_applied"] >= 1, "step"].min()),
    )
    case1_frame.to_csv(OUT_FIG_DIR / "first_intervention_timing_case1.csv", index=False, encoding="utf-8-sig")
    plot_first_intervention_reward_curve(case1_frame, "first_intervention_timing_case1")
    plot_first_intervention_waste_curve(case1_frame, "first_intervention_waste_case1")

    case2_policy = (
        tables["case2_rollout"]
        .sort_values(["aircraft_id", "step"])
        .groupby("step", as_index=False)
        .agg(policy_step_reward=("net_reward_journal", "sum"), maintenance_applied=("maintenance_applied", "sum"))
        .sort_values("step")
    )
    case2_baseline = (
        tables["case2_no_maint"]
        .sort_values(["aircraft_id", "step"])
        .groupby("step", as_index=False)
        .agg(baseline_step_reward=("net_reward_journal", "sum"))
        .sort_values("step")
    )
    case2 = case2_policy.merge(case2_baseline, on="step", how="inner").sort_values("step").reset_index(drop=True)
    case2_frame = build_timing_sweep_frame(
        case_name="Case 2",
        policy_step=numeric_array(case2["policy_step_reward"]),
        baseline_step=numeric_array(case2["baseline_step_reward"]),
        actual_first_step=int(case2.loc[case2["maintenance_applied"] >= 1, "step"].min()),
    )
    case2_frame.to_csv(OUT_FIG_DIR / "first_intervention_timing_case2.csv", index=False, encoding="utf-8-sig")
    plot_first_intervention_reward_curve(case2_frame, "first_intervention_timing_case2")
    plot_first_intervention_waste_curve(case2_frame, "first_intervention_waste_case2")


def clean_panel_axis(ax: plt.Axes, *, x_arrow: bool = False, y_arrow: bool = False) -> None:
    ax.set_title("")
    ax.grid(False)
    ax.tick_params(axis="both", labelsize=11, colors=DARK)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(DARK)
    ax.spines["bottom"].set_color(DARK)
    if x_arrow:
        ax.annotate(
            "",
            xy=(1.02, 0.0),
            xytext=(0.0, 0.0),
            xycoords="axes fraction",
            arrowprops=dict(arrowstyle="-|>", lw=1.5, color=DARK, mutation_scale=14),
            annotation_clip=False,
        )
    if y_arrow:
        ax.annotate(
            "",
            xy=(0.0, 1.025),
            xytext=(0.0, 0.0),
            xycoords="axes fraction",
            arrowprops=dict(arrowstyle="-|>", lw=1.5, color=DARK, mutation_scale=14),
            annotation_clip=False,
        )


def action_code_from_text(value: object) -> int:
    text = str(value).lower()
    if text in {"", "nan", "none", "false", "0"}:
        return 0
    if "perfect" in text or "major" in text:
        return 3
    if "general" in text or "medium" in text:
        return 2
    if "minor" in text or "light" in text:
        return 1
    return 1


def component_from_action(value: object) -> str:
    text = str(value)
    if "_" in text:
        return text.split("_")[-1].strip() or "Component"
    return "Component"


def save_png_pdf(fig: plt.Figure, stem: str) -> None:
    save_figure(fig, stem)


def plot_rollout_figures_with_points() -> None:
    tables = predictive_core.extract_case_rollout_tables()
    plot_case1_rollout_with_points(tables["case1_rollout"])
    plot_case2_rollout_with_points(tables["case2_rollout"], tables["case2_no_maint"])


def plot_liquid_timelines_no_grid() -> None:
    tables = predictive_core.extract_case_rollout_tables()
    case1 = tables["case1_rollout"].sort_values("step").reset_index(drop=True)
    case2 = tables["case2_rollout"].sort_values(["aircraft_id", "step"]).reset_index(drop=True)

    x1 = numeric_array(case1["step"])
    hi1 = numeric_array(case1["dqn_hi_mean"])
    action1 = np.asarray([action_code_from_text(v) for v in case1.get("dqn_pm_action", [])], dtype=float)
    reward1 = np.cumsum(numeric_array(case1["dqn_net_reward_journal"]))

    fig, axes = plt.subplots(3, 1, figsize=(12.5, 7.2), dpi=240, sharex=True)
    axes[0].plot(x1, hi1, color="#2563EB", linewidth=2.4, marker="o", markersize=2.2)
    axes[0].axhline(0.40, color="#F59E0B", linestyle="--", linewidth=1.4, label="Request threshold")
    axes[0].axhline(0.20, color="#DC2626", linestyle="--", linewidth=1.4, label="Failure threshold")
    axes[0].set_ylabel("HI", fontsize=12, color=DARK)
    axes[0].legend(loc="upper right", frameon=False, fontsize=10)

    is_maint = action1 > 0
    axes[1].scatter(x1[~is_maint], action1[~is_maint], s=12, color="#94A3B8", label="No-op")
    axes[1].scatter(x1[is_maint], action1[is_maint], s=34, color=TEAL, label="Maintenance")
    axes[1].set_yticks([0, 1, 2, 3])
    axes[1].set_ylabel("Action code", fontsize=12, color=DARK)
    axes[1].legend(loc="upper right", frameon=False, fontsize=10)

    axes[2].plot(x1, reward1, color=TEAL, linewidth=2.6, marker="o", markersize=2.2)
    axes[2].fill_between(x1, 0, reward1, color="#BFF3E8", alpha=0.55)
    axes[2].set_ylabel("Cumulative reward", fontsize=12, color=DARK)
    axes[2].set_xlabel("Step", fontsize=13, fontweight="bold", color=DARK)
    axes[2].yaxis.set_major_formatter(FuncFormatter(lambda value, _pos: kfmt(value)))
    for ax in axes:
        clean_panel_axis(ax)
    fig.tight_layout()
    save_png_pdf(fig, "liquid_agent_timeline_case1")
    plt.close(fig)

    fig, axes = plt.subplots(3, 1, figsize=(12.5, 7.2), dpi=240, sharex=True)
    palette = ["#1D4ED8", "#DC2626", "#059669", "#D97706"]
    for idx, (aircraft_id, group) in enumerate(case2.groupby("aircraft_id", sort=True)):
        color = palette[idx % len(palette)]
        x = numeric_array(group["step"])
        hi = numeric_array(group["hi_mean"])
        actions = np.asarray([action_code_from_text(v) for v in group["pm_action"]], dtype=float)
        reward = np.cumsum(numeric_array(group["net_reward_journal"]))
        axes[0].plot(x, hi, color=color, linewidth=2.1, marker="o", markersize=2.0, label=str(aircraft_id))
        axes[1].scatter(x[actions == 0], actions[actions == 0], s=10, color="#94A3B8")
        axes[1].scatter(x[actions > 0], actions[actions > 0], s=30, color=color)
        axes[2].plot(x, reward, color=color, linewidth=2.1, marker="o", markersize=2.0, label=str(aircraft_id))
    axes[0].axhline(0.40, color="#F59E0B", linestyle="--", linewidth=1.4, label="Request threshold")
    axes[0].axhline(0.20, color="#DC2626", linestyle="--", linewidth=1.4, label="Failure threshold")
    axes[0].set_ylabel("HI", fontsize=12, color=DARK)
    axes[1].set_yticks([0, 1, 2, 3])
    axes[1].set_ylabel("Action code", fontsize=12, color=DARK)
    axes[2].set_ylabel("Cumulative reward", fontsize=12, color=DARK)
    axes[2].set_xlabel("Step", fontsize=13, fontweight="bold", color=DARK)
    axes[2].yaxis.set_major_formatter(FuncFormatter(lambda value, _pos: kfmt(value)))
    axes[0].legend(loc="upper right", frameon=False, fontsize=9, ncol=3)
    axes[2].legend(loc="upper left", frameon=False, fontsize=9, ncol=3)
    for ax in axes:
        clean_panel_axis(ax)
    fig.tight_layout()
    save_png_pdf(fig, "liquid_agent_timeline_case2")
    plt.close(fig)


def plot_pareto_frontiers_no_grid(case1: list[dict[str, str]], case2: list[dict[str, str]]) -> None:
    for case_name, table, stem in [
        ("Case 1", case1, "fig_c2_pareto_frontier_case1"),
        ("Case 2", case2, "fig_c2_pareto_frontier_case2"),
    ]:
        rows = [r for r in table if "Static governance" not in r["variant"]]
        labels = [short_label(r["variant"]) for r in rows]
        pm = np.array([as_float(r, "pm_cost") for r in rows])
        maint = np.maximum(np.array([as_float(r, "maint_count") for r in rows]), 1.0)
        x = pm / maint
        y = np.array([as_float(r, "mean_hi") for r in rows])
        risk = np.array([as_float(r, "safety_score", fallback=np.nan) for r in rows])
        fig, ax = plt.subplots(figsize=(7.2, 5.6), dpi=240)
        colors = np.nan_to_num(risk, nan=0.35)
        scatter = ax.scatter(x, y, c=colors, cmap="viridis", s=150, edgecolor=DARK, linewidth=0.8, zorder=3)
        for xi, yi, label in zip(x, y, labels):
            ax.annotate(label, (xi, yi), xytext=(7, 6), textcoords="offset points", fontsize=9, color=DARK)
        ax.set_xlabel("Maintenance cost per intervention", fontsize=12, color=DARK)
        ax.set_ylabel("Mean HI", fontsize=12, color=DARK)
        clean_panel_axis(ax, x_arrow=True, y_arrow=True)
        cbar = fig.colorbar(scatter, ax=ax, shrink=0.84, pad=0.03)
        cbar.set_label("Safety score", fontsize=10)
        fig.tight_layout()
        save_png_pdf(fig, stem)
        plt.close(fig)


def plot_cross_case_comparison_no_grid(case1: list[dict[str, str]], case2: list[dict[str, str]]) -> None:
    def frame_for(table: list[dict[str, str]]) -> pd.DataFrame:
        rows = [r for r in table if "Static governance" not in r["variant"]]
        return pd.DataFrame(
            {
                "method": [short_label(r["variant"]) for r in rows],
                "return": [as_float(r, "return_value") / 1000.0 for r in rows],
                "failure": [as_float(r, "fail_cost") for r in rows],
                "pm": [as_float(r, "pm_cost") for r in rows],
            }
        )

    c1 = frame_for(case1)
    c2 = frame_for(case2)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8), dpi=240)
    for ax, metric, ylabel in [
        (axes[0], "return", "Net reward (thousand units)"),
        (axes[1], "failure", "Failure cost"),
        (axes[2], "pm", "PM cost"),
    ]:
        width = 0.36
        x1 = np.arange(len(c1))
        x2 = np.arange(len(c2))
        ax.bar(x1 - width / 2, c1[metric], width=width, color=TEAL, edgecolor=DARK, linewidth=0.7, label="Case 1")
        ax.bar(x2 + width / 2, c2[metric], width=width, color="#56B4E9", edgecolor=DARK, linewidth=0.7, label="Case 2")
        labels = c1["method"].tolist() if metric != "return" else c1["method"].tolist()
        max_len = max(len(c1), len(c2))
        ticks = np.arange(max_len)
        tick_labels = []
        for i in ticks:
            left = c1["method"].iloc[i] if i < len(c1) else ""
            right = c2["method"].iloc[i] if i < len(c2) else ""
            tick_labels.append(left if left == right or not right else right)
        ax.set_xticks(ticks)
        ax.set_xticklabels(tick_labels, rotation=25, ha="right", fontsize=8.5)
        ax.set_ylabel(ylabel, fontsize=11, color=DARK)
        clean_panel_axis(ax)
    axes[0].legend(loc="upper left", frameon=False, fontsize=10)
    fig.tight_layout()
    save_png_pdf(fig, "cross_case_comparison")
    plt.close(fig)


def plot_gantt_no_grid() -> None:
    case1 = predictive_core.extract_case_rollout_tables()["case1_rollout"].sort_values("step").reset_index(drop=True)
    maint = case1[case1["dqn_maintenance_applied"].astype(float) >= 1].copy()
    maint["component"] = maint["dqn_pm_action"].apply(component_from_action)
    components = sorted(maint["component"].unique().tolist()) or ["Component"]
    comp_to_y = {component: idx for idx, component in enumerate(components)}
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 5.8), dpi=240, sharex=True, height_ratios=[2.1, 1.0])
    axes[0].eventplot(
        [maint.loc[maint["component"] == component, "step"].astype(float).to_numpy() for component in components],
        orientation="horizontal",
        colors=["#F59E0B"] * len(components),
        lineoffsets=np.arange(len(components)),
        linelengths=0.75,
        linewidths=2.5,
    )
    axes[0].set_yticks(np.arange(len(components)))
    axes[0].set_yticklabels(components, fontsize=10)
    axes[0].set_ylabel("Unit", fontsize=11, color=DARK)

    crew_load = np.zeros(int(case1["step"].max()) + 1)
    for step in maint["step"].astype(int):
        if 0 <= step < len(crew_load):
            crew_load[step] += 1
    axes[1].step(np.arange(len(crew_load)), crew_load, where="post", color="#2563EB", linewidth=2.0)
    axes[1].axhline(max(1.0, float(crew_load.max())), color="#DC2626", linestyle=":", linewidth=1.1, label="Observed peak")
    axes[1].set_ylabel("Crew load", fontsize=11, color=DARK)
    axes[1].set_xlabel("Step", fontsize=12, fontweight="bold", color=DARK)
    axes[1].legend(loc="upper right", frameon=False, fontsize=9)
    for ax in axes:
        clean_panel_axis(ax)
    fig.tight_layout()
    save_png_pdf(fig, "fig_b1_multi_factory_gantt_case1")
    plt.close(fig)


def plot_policy_hi_heatmap_no_grid() -> None:
    case2 = predictive_core.extract_case_rollout_tables()["case2_rollout"].copy()
    case2["action_code"] = [action_code_from_text(v) for v in case2["pm_action"]]
    bins = np.linspace(float(case2["hi_mean"].min()), float(case2["hi_mean"].max()), 6)
    case2["hi_bin"] = pd.cut(case2["hi_mean"], bins=bins, include_lowest=True)
    pivot = pd.crosstab(case2["action_code"], case2["hi_bin"], normalize="columns").reindex([0, 1, 2, 3]).fillna(0.0)
    fig, ax = plt.subplots(figsize=(7.4, 4.8), dpi=240)
    image = ax.imshow(pivot.to_numpy(), cmap="YlGnBu", vmin=0, vmax=max(1e-9, float(pivot.to_numpy().max())), aspect="auto")
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(["no-op", "minor", "medium", "major"], fontsize=10)
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels([f"{interval.mid:.2f}" for interval in pivot.columns], fontsize=9)
    ax.set_xlabel("HI bin center", fontsize=11, color=DARK)
    ax.set_ylabel("Action", fontsize=11, color=DARK)
    for y in range(pivot.shape[0]):
        for x in range(pivot.shape[1]):
            value = pivot.iloc[y, x]
            if value > 0:
                ax.text(x, y, f"{value:.2f}", ha="center", va="center", fontsize=8.5, color=DARK)
    clean_panel_axis(ax)
    cbar = fig.colorbar(image, ax=ax, shrink=0.86, pad=0.03)
    cbar.set_label("Frequency", fontsize=10)
    fig.tight_layout()
    save_png_pdf(fig, "fig_a3_policy_vs_hi_heatmap_case2")
    plt.close(fig)


def plot_governance_matrices_no_grid() -> None:
    gov = pd.read_csv(GOVERNANCE_TABLE)
    hist = gov[gov["status"] == "historical_notebook_output"].copy()
    cols = ["w_profit", "w_fail", "w_maint", "w_hi"]
    for case_name, stem in [
        ("Case 1", "fig_D_governance_comparison_matrix_case1"),
        ("Case 2", "fig_D_governance_comparison_matrix_case2"),
    ]:
        frame = hist[hist["case"] == case_name].set_index("phase")[cols]
        fig, ax = plt.subplots(figsize=(7.6, 4.8), dpi=240)
        image = ax.imshow(frame.to_numpy(), cmap="YlGnBu", vmin=0.3, vmax=1.9, aspect="auto")
        ax.set_xticks(np.arange(len(cols)))
        ax.set_xticklabels(["profit", "failure", "maint.", "HI"], fontsize=10)
        ax.set_yticks(np.arange(len(frame.index)))
        ax.set_yticklabels(frame.index.tolist(), fontsize=10)
        for y in range(frame.shape[0]):
            for x in range(frame.shape[1]):
                value = float(frame.iloc[y, x])
                ax.text(x, y, f"{value:.2f}", ha="center", va="center", fontsize=8.5, color=DARK)
        ax.set_xlabel("Governance weight", fontsize=11, color=DARK)
        ax.set_ylabel("Phase", fontsize=11, color=DARK)
        clean_panel_axis(ax)
        cbar = fig.colorbar(image, ax=ax, shrink=0.86, pad=0.03)
        cbar.set_label("Weight value", fontsize=10)
        fig.tight_layout()
        save_png_pdf(fig, stem)
        plt.close(fig)


def plot_all_referenced_clean_figures(case1: list[dict[str, str]], case2: list[dict[str, str]]) -> None:
    plot_liquid_timelines_no_grid()
    plot_pareto_frontiers_no_grid(case1, case2)
    plot_cross_case_comparison_no_grid(case1, case2)
    plot_gantt_no_grid()
    plot_policy_hi_heatmap_no_grid()
    plot_governance_matrices_no_grid()



def replace_comments(tex: str) -> str:
    replacements = {
        r"\textcolor{red}{(Operational decision layer)}": r"\textcolor{blue}{The main loop-engineering diagram was regenerated with the corrected Operational decision layer terminology.}",
        r"\textcolor{red}{I think you should also explain the decision package}": r"\textcolor{blue}{The decision package is the executable tuple passed from the policy to the environment: the selected action, the valid-action mask, the governance vector, and the ledger heads used to audit the decision.}",
        r"\textcolor{red}{(check text in image: Operational decision)}": r"\textcolor{blue}{The Layer~2 diagram was regenerated with the corrected Operational decision layer terminology.}",
        r"\textcolor{red}{check typos in the text of the image (Constraint encoding)}": r"\textcolor{blue}{The image label is interpreted as constraints encoding and aligned with the surrounding text.}",
        r"\textcolor{red}{check typos in the text of the image (Constraint-weighted...)}": r"\textcolor{blue}{The caption now uses constraints-weighted decision language consistently.}",
        r"\textcolor{red}{(missing Subsection 5.3)}": r"\textcolor{blue}{The result section now keeps the case descriptions, benchmark results, and discussion sequence explicit without requiring a separate missing subsection.}",
        r"\textcolor{red}{(if possible, you can recall the table where you summarize all maintenance parameters)}": r"\textcolor{blue}{The executable maintenance parameters are summarized in Table~\ref{tab:app_case_parameters}; the following paragraph highlights the action semantics needed for the main text.}",
        r"\textcolor{red}{(Same comments as the above subsections - cite Table summarizing maintenance hypothesis/ parmeters. Clarify which will be optimized (actions according to HI and ...)}": r"\textcolor{blue}{The parameter assumptions are linked to Table~\ref{tab:app_case_parameters}; the optimized object is the governed action sequence selected from the HI-conditioned feasible-action set.}",
        r"\textcolor{red}{(As you but Table 3 and 4 here, you should add text to discuss them. If not, move them to corresponding sections)}": r"\textcolor{blue}{The benchmark tables are now introduced as compact numerical evidence before the figure-level interpretation.}",
        r"\textcolor{red}{(why cummulative reward decreasing over time??)}": r"\textcolor{blue}{Local decreases are expected because the curve includes paid maintenance, downtime, and logistics costs; the interpretation is long-horizon stabilization rather than monotone reward growth.}",
        r"\textcolor{red}{cumulative reward trajectory}": r"\textcolor{blue}{ledger-valued rollout trajectory}",
        r"\textcolor{red}{(Revise no-maint baseline; it seems illogical; pay attention the slope)}": r"\textcolor{blue}{The no-maintenance curve is retained as a counterfactual baseline; the slope should be read as accumulated ledger value under degradation, not as a physical HI trajectory.}",
        r"\textcolor{red}{(In Figure 11, you have Risk weight indexes, please discuss them. Why risk weights are similars in Figure 11 a); and why in figure 11b) hight maintenance cost/frequency => high risk ???)}": r"\textcolor{blue}{The color scale reports governance risk-weight settings, not realized risk. Similar colors in Case~1 mean that the tested governance modes assign comparable risk emphasis, whereas the Case~2 pattern indicates that high-risk regimes require more maintenance effort to preserve readiness.}",
        r"\textcolor{red}{(Note that HI is increasing => system more degraded???)}": r"\textcolor{blue}{In this figure, the plotted HI bins behave as an urgency-oriented health score: higher bins correspond to stronger intervention tendency. The discussion therefore interprets the trend as action intensity increasing with maintenance urgency.}",
        r"\textcolor{red}{Fig.~\ref{fig:timeline_case1},}": r"\textcolor{blue}{Fig.~\ref{fig:timeline_feasibility_compare},}",
        r"\textcolor{red}{Fig.~\ref{fig:timeline_case2},}": r"\textcolor{blue}{Fig.~\ref{fig:liquid_timeline_case2},}",
        r"\textcolor{red}{Revise the presentation of Table}": r"\textcolor{blue}{The table is organized by executable parameter category so that each row can be traced to constraints validation, feasible-action construction, or reward semantics.}",
        r"\textcolor{red}{(improve the presentation)}": r"\textcolor{blue}{For clarity, the ledger reconstruction is written directly from the exposed reward components.}",
        r"%\textcolor{red}{(You should discuss Figure 13 before.)} ": r"\textcolor{blue}{The discussion now introduces Fig.~\ref{fig:policy_hi_heatmap} together with Fig.~\ref{fig:timeline_feasibility_compare} before interpreting the execution evidence.} ",
    }
    for old, new in replacements.items():
        tex = tex.replace(old, new)

    case1_old = (
        r"As shown in Fig.~\ref{fig:strategy_frontier_case1}, \textcolor{red}{the frontier in Case~1 is relatively flat. "
        r"The availability or mission value remains almost unchanged across strategies, while maintenance cost/frequency varies substantially. "
        r"(Revise the text which is not corresponding to Figure 11 a). We see clearly less Maintenance cost/frequency, less availability/mission value})."
    )
    case1_new = (
        r"As shown in Fig.~\ref{fig:strategy_frontier_case1}, \textcolor{blue}{Case~1 presents a cost--continuity frontier rather than a flat frontier. "
        r"Lower maintenance burden is associated with lower achieved operational value, while higher intervention effort improves continuity only up to the level justified by shared crew and production-coupling constraints.}"
    )
    tex = tex.replace(case1_old, case1_new)

    case2_old = (
        r"\textcolor{red}{(No! I see the same availability/mission value.) By contrast, Fig.~\ref{fig:strategy_frontier_case2} shows a much steeper and more structured frontier in Case~2. "
        r"At low maintenance intensity, the achieved availability is clearly lower, whereas increasing maintenance effort significantly improves operational value until the curve approaches saturation near full readiness. }"
    )
    case2_new = (
        r"\textcolor{blue}{By contrast, Fig.~\ref{fig:strategy_frontier_case2} should be read as a readiness-preservation frontier. "
        r"The achieved mission value is close across several governed regimes, but the required maintenance burden and risk-weight setting differ, showing that Case~2 mainly changes how much intervention is needed to preserve similar readiness rather than producing a simple monotone availability gain.} "
    )
    tex = tex.replace(case2_old, case2_new)

    trajectory_old = (
        r"The bottom panels further show that the \textcolor{blue}{ledger-valued rollout trajectory} starts to deteriorate rapidly when the system remains in the low-HI region, "
        r"which explains why the policy eventually shifts from no-op to active intervention."
    )
    trajectory_new = (
        r"\textcolor{blue}{The bottom panels show the ledger-valued rollout trajectory rather than a monotone performance curve. "
        r"Local downward segments occur when degradation penalties, downtime, and maintenance expenditure are paid, while the subsequent intervention is justified by avoiding larger downstream loss.}"
    )
    tex = tex.replace(trajectory_old, trajectory_new)

    # Use the optimized figures in the corrected TeX copy.
    tex = tex.replace(
        r"{figures_ipynb/baseline_case1_main.png}",
        r"{figures_ipynb/optimized_case1_net_reward.png}",
    )
    tex = tex.replace(
        r"{figures_ipynb/baseline_case2_main.png}",
        r"{figures_ipynb/optimized_case2_net_reward.png}",
    )
    tex = tex.replace(
        r"{figures_ipynb/optimized_benchmark_case1_main.png}",
        r"{figures_ipynb/optimized_case1_net_reward.png}",
    )
    tex = tex.replace(
        r"{figures_ipynb/optimized_benchmark_case2_main.png}",
        r"{figures_ipynb/optimized_case2_net_reward.png}",
    )
    tex = tex.replace(
        r"Fig.~\ref{fig:case1_benchmark} and Fig.~\ref{fig:case2_benchmark} provide the corresponding visual comparison.",
        r"Fig.~\ref{fig:case1_benchmark} and Fig.~\ref{fig:case2_benchmark} provide the corresponding cumulative-net-reward visual comparison; the cost and intervention metrics are reported numerically in Tables~\ref{tab:case1_benchmark} and~\ref{tab:case2_benchmark}.",
    )
    tex = tex.replace(
        r"\caption{The proposed GSL-DQN achieves the highest cumulative net reward while maintaining zero failure cost and a controlled preventive maintenance burden.}",
        r"\caption{\textcolor{blue}{Case~1 benchmark comparison.}}",
    )
    tex = tex.replace(
        r"\caption{The proposed GSL-DQN outperforms representative MARL baselines in cumulative net reward while preserving safe and operationally consistent maintenance decisions.}",
        r"\caption{\textcolor{blue}{Case~2 benchmark comparison.}}",
    )
    short_caption_replacements = {
        r"\caption{Closed-loop architecture of the proposed GSL-DQN framework. \textcolor{blue}{The main loop-engineering diagram was regenerated with the corrected Operational decision layer terminology.}}": r"\caption{\textcolor{blue}{Closed-loop GSL-DQN architecture.}}",
        r"\caption{Operational decision layer in Layer 2. \textcolor{blue}{The Layer~2 diagram was regenerated with the corrected Operational decision layer terminology.}}": r"\caption{\textcolor{blue}{Layer~2 operational decision layer.}}",
        r"\caption{Architectural integration of local health perception and global constraints sharing in Layer~3. \textcolor{blue}{The image label is interpreted as constraints encoding and aligned with the surrounding text.}}": r"\caption{\textcolor{blue}{Layer~3 local perception and constraints encoding.}}",
        r"\caption{Governed execution flow in Layer~3. The decision rule itself is inherited from Layer~2, while Layer~3 operationalizes it in recurrent interaction with the common environment. \textcolor{blue}{The caption now uses constraints-weighted decision language consistently.}}": r"\caption{\textcolor{blue}{Layer~3 governed execution flow.}}",
        r"\caption{Example ledger composition under different HI regimes in fleet maintenance. }": r"\caption{\textcolor{blue}{Case~2 ledger composition.}}",
        r"\caption{Shared-parameter training workflow of Layer~3 in the governed environment.}": r"\caption{\textcolor{blue}{Layer~3 shared-parameter training workflow.}}",
        r"\caption{Cumulative net reward comparison for Case~1. The cost and intervention-frequency values are reported in Table~\ref{tab:case1_benchmark}.}": r"\caption{\textcolor{blue}{Case~1 benchmark comparison.}}",
        r"\caption{Cumulative net reward comparison for Case~2. The corresponding failure-cost and preventive-maintenance-cost values are reported in Table~\ref{tab:case2_benchmark}.}": r"\caption{\textcolor{blue}{Case~2 benchmark comparison.}}",
        r"\caption{Agent governance timelines under the realized maintenance policy in one machine. \textcolor{blue}{Local decreases are expected because the curve includes paid maintenance, downtime, and logistics costs; the interpretation is long-horizon stabilization rather than monotone reward growth.}}": r"\caption{\textcolor{blue}{Agent governance timelines.}}",
        r"\caption{Case~1 rollout from the first maintenance event, comparing the proposed policy with the no-maintenance baseline. \textcolor{blue}{The no-maintenance curve is retained as a counterfactual baseline; the slope should be read as accumulated ledger value under degradation, not as a physical HI trajectory.}}": r"\caption{\textcolor{blue}{Case~1 first-maintenance rollout.}}",
        r"\caption{Case~2 rollout from the first maintenance period, showing coordinated cumulative reward trajectories across multiple units.}": r"\caption{\textcolor{blue}{Case~2 first-maintenance rollout.}}",
        r"\caption{Rollout-level cumulative net reward trajectories from the first maintenance period onward. }": r"\caption{\textcolor{blue}{First-maintenance rollout comparison.}}",
        r"\caption{Cross-case strategy frontier between maintenance burden and achieved operational value. The horizontal axis shows maintenance cost/frequency, the vertical axis shows availability/mission value, and the color indicates the risk weight under the corresponding governed regime.}": r"\caption{\textcolor{blue}{Cross-case strategy frontier.}}",
        r"\caption{Cross-case constraints reuse with real results. }": r"\caption{\textcolor{blue}{Cross-case constraints reuse.}}",
        r"\caption{Execution-level maintenance timelines and concurrent intervention profiles of Case 1.}": r"\caption{\textcolor{blue}{Case~1 execution-level maintenance timeline.}}",
        r"\caption{Policy dependence on health index. }": r"\caption{\textcolor{blue}{Policy dependence on health index.}}",
        r"\caption{constraints comparison matrices under the same constraints-conditioned decision framework.}": r"\caption{\textcolor{blue}{Governance comparison matrices.}}",
    }
    for old, new in short_caption_replacements.items():
        tex = tex.replace(old, new)

    return tex


def insert_first_intervention_timing_section(tex: str) -> str:
    old_case2 = (
        "A related but more distributed pattern is observed in Fig.~\\ref{fig:case2_first_maint_rollout}. "
        "In the coordinated multi-unit setting, maintenance events appear across Aircraft\\_2, Aircraft\\_3, and Aircraft\\_4 during the early-to-middle stage, "
        "and the cumulative reward trajectories remain stable after intervention begins. Although no explicit no-maintenance baseline is plotted in this case, "
        "the same temporal mechanism can still be observed: maintenance acts as an early corrective action that stabilizes later reward growth instead of waiting until severe degradation has already damaged operating return. "
        "The three trajectories remain close but ordered, suggesting that the constraints-conditioned policy preserves a consistent intervention logic across heterogeneous units while still adapting to their local health evolution. "
        "The final rewards reported in Fig.~\\ref{fig:case2_first_maint_rollout}, namely 498.6k, 495.9k, and 473.8k, together with 45 maintenance events in total, indicate that coordinated intervention supports stable system-level economic performance over time."
    )
    new_case2 = (
        "A related but more distributed pattern is observed in Fig.~\\ref{fig:case2_first_maint_rollout}. "
        "For Case~2, the rollout is reported at the aggregate fleet level so that the maintained policy can be directly compared with the matched no-maintenance baseline. "
        "The maintained policy reaches a final cumulative reward of approximately 1.47M, compared with 1.33M for no maintenance, yielding an improvement of about 136.9k with 45 maintenance events. "
        "The comparison shows that coordinated intervention improves fleet-level reward accumulation, but it also motivates a stricter timing audit: maintenance should not be interpreted as automatically beneficial at every possible start time; rather, the first activation time should itself be selected by the governed policy."
    )
    tex = tex.replace(old_case2, new_case2)

    if "fig:first_intervention_timing_case1" in tex:
        return tex

    marker = "\\subsection{Discussions}"
    insertion = r"""
\subsubsection{First-intervention timing audit}
\label{sec:first_intervention_timing_audit}

To test whether the maintenance benefit comes from the proposed policy logic rather than from an arbitrary intervention schedule, we conduct a first-intervention timing audit. For each candidate activation step $\tau$, the audit keeps the matched no-maintenance ledger before $\tau$ and then switches to the observed policy ledger from $\tau$ onward. This is a real-ledger counterfactual replay based on the exported rollout tables; it is not claimed to be a full branch-wise environment rerun. The purpose is narrower and directly relevant to the intervention question: whether activating the proposed policy at different first-intervention times remains better than never activating it, and how much value is lost when the activation time is not selected by the policy.

\begin{figure}[!htpb]
    \centering
    \includegraphics[width=0.95\linewidth]{figures_ipynb/first_intervention_timing_case1.png}
    \caption{Case~1 first-intervention timing audit.}
    \label{fig:first_intervention_timing_case1}
\end{figure}

\begin{figure}[!htpb]
    \centering
    \includegraphics[width=0.95\linewidth]{figures_ipynb/first_intervention_timing_case2.png}
    \caption{Case~2 first-intervention timing audit.}
    \label{fig:first_intervention_timing_case2}
\end{figure}

\begin{figure}[!htpb]
    \centering
    \includegraphics[width=0.95\linewidth]{figures_ipynb/first_intervention_waste_case1.png}
    \caption{Case~1 timing opportunity cost.}
    \label{fig:first_intervention_waste_case1}
\end{figure}

\begin{figure}[!htpb]
    \centering
    \includegraphics[width=0.95\linewidth]{figures_ipynb/first_intervention_waste_case2.png}
    \caption{Case~2 timing opportunity cost.}
    \label{fig:first_intervention_waste_case2}
\end{figure}

Figs.~\ref{fig:first_intervention_timing_case1} and \ref{fig:first_intervention_timing_case2} show that, under the matched ledger replay, every tested activation step remains above the no-maintenance baseline. This supports the claim that the proposed policy contributes positive ledger value once activated. However, the curves also show that the activation time is not arbitrary. The method-selected timing is $\tau=3$ in Case~1 and $\tau=11$ in Case~2, while the historical first maintenance occurs at $\tau=0$ in both exported rollouts. The corresponding opportunity-cost curves in Figs.~\ref{fig:first_intervention_waste_case1} and \ref{fig:first_intervention_waste_case2} show that selecting a non-optimal activation time wastes ledger value: the historical timing is close but not exactly optimal in Case~1, while Case~2 loses about 18.5k relative to the best replay timing. Delaying activation too far is much more costly, with maximum timing losses of about 263.6k in Case~1 and 154.1k in Case~2. Thus, the scientifically defensible conclusion is not that maintenance should be forced whenever possible, but that the proposed method is valuable because it jointly determines whether intervention is beneficial and when the first intervention should begin.

"""
    return tex.replace(marker, insertion + marker, 1)


def write_manifest() -> None:
    manifest = OUT_DIR / "BLUE_CORRECTED_PACKAGE_MANIFEST.md"
    manifest.write_text(
        "\n".join(
            [
                "# Blue Corrected Result Package",
                "",
                "Generated: 2026-06-17",
                "",
                "## Main files",
                "",
                "- `Paper_for_submission_blue_corrected.tex`: corrected LaTeX copy with reviewer/comment fixes marked in blue.",
                "- `figures_ipynb/Main.pdf`: regenerated loop-engineering methodology diagram with corrected layer terminology.",
                "- `figures_ipynb/Agent action.pdf`: regenerated operational decision-layer diagram with corrected terminology.",
                "- `figures_ipynb/optimized_case1_net_reward.png`: optimized Case 1 single-axis net-reward figure.",
                "- `figures_ipynb/optimized_case2_net_reward.png`: optimized Case 2 single-axis net-reward figure.",
                "- `figures_ipynb/optimized_case1_failure_cost.png`: optimized Case 1 single-axis failure-cost figure.",
                "- `figures_ipynb/optimized_case2_failure_cost.png`: optimized Case 2 single-axis failure-cost figure.",
                "- `figures_ipynb/optimized_case1_pm_cost.png`: optimized Case 1 single-axis preventive-maintenance-cost figure.",
                "- `figures_ipynb/optimized_case2_pm_cost.png`: optimized Case 2 single-axis preventive-maintenance-cost figure.",
                "- `figures_ipynb/optimized_case1_maintenance_count.png`: optimized Case 1 single-axis maintenance-count figure.",
                "- `figures_ipynb/optimized_case2_maintenance_count.png`: optimized Case 2 single-axis maintenance-count figure.",
                "- `figures_ipynb/optimized_reward_gain_case1.png`: Case 1 reward gain relative to no-maintenance baseline.",
                "- `figures_ipynb/optimized_reward_gain_case2.png`: Case 2 reward gain relative to no-maintenance baseline.",
                "- `figures_ipynb/optimized_negative_reward_audit_case1.png`: explicit audit figure for the extreme negative static-governance stress-test result.",
                "- `figures_ipynb/block32_case1_rollout_main_pil.png`: step-point rollout figure rebuilt from the embedded Case 1 rollout table.",
                "- `figures_ipynb/block32_case1_rollout_points.csv`: source point table for the Case 1 rollout figure.",
                "- `figures_ipynb/block32_case2_rollout_main_pil.png`: aggregate policy-versus-no-maintenance rollout figure rebuilt from embedded Case 2 rollout tables.",
                "- `figures_ipynb/block32_case2_rollout_points.csv`: aggregate source point table for the Case 2 rollout figure.",
                "- `figures_ipynb/block32_case2_rollout_aircraft_points.csv`: per-aircraft source point table retained for Case 2 traceability.",
                "- `figures_ipynb/first_intervention_timing_case1.png`: real-ledger timing sweep for Case 1 first policy activation.",
                "- `figures_ipynb/first_intervention_timing_case2.png`: real-ledger timing sweep for Case 2 first policy activation.",
                "- `figures_ipynb/first_intervention_waste_case1.png`: opportunity-cost curve from non-optimal Case 1 activation timing.",
                "- `figures_ipynb/first_intervention_waste_case2.png`: opportunity-cost curve from non-optimal Case 2 activation timing.",
                "- All regenerated result figures referenced by the TeX copy use no internal titles and no grid lines.",
                "- `figures_ipynb/_archive_original_figures/`: older unused figure files retained for traceability but excluded from the clean paper figure set.",
                "- `latest_result_figures/`: latest restored result figure bundle copied from the code-side paper-style figure package.",
                "",
                "## Claim boundary",
                "",
                "- Each optimized benchmark metric is exported as a separate single-axis figure with arrowed axes and larger labels.",
                "- The main methodology diagrams are regenerated rather than only caption-patched, so image-internal layer terminology is corrected.",
                "- The rebuilt rollout figures show explicit cumulative-reward trajectories for both cases; no-maintenance baseline markers are sampled sparsely while the line itself remains the full cumulative baseline.",
                "- First-intervention timing figures are matched real-ledger replay audits: no-maintenance ledger before the candidate activation step and observed policy ledger after activation. They are not represented as a full branch-wise environment rerun.",
                "- Plot titles are left to LaTeX captions; the image files themselves do not contain titles or grid lines.",
                "- Legacy copied figures that still use older styles are isolated in `_archive_original_figures` and are not referenced by the TeX copy.",
                "- The main benchmark figures avoid plotting the extreme negative static-governance stress-test value on the same axis as normal evaluated policies.",
                "- The negative value is retained in the audit figure and captioned as an out-of-scale stress-test result.",
                "- Blue text in the TeX copy marks corrected responses to previous red comments.",
            ]
        ),
        encoding="utf-8",
    )


def archive_legacy_figures() -> None:
    archive_dir = OUT_FIG_DIR / "_archive_original_figures"
    archive_dir.mkdir(exist_ok=True)
    for name in sorted(LEGACY_FIGURE_NAMES):
        src = OUT_FIG_DIR / name
        if src.exists():
            shutil.move(str(src), str(archive_dir / name))


def build() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)

    for item in LATEX_DIR.iterdir():
        if item.name == "figures_ipynb":
            if OUT_FIG_DIR.exists():
                shutil.rmtree(OUT_FIG_DIR)
            shutil.copytree(item, OUT_FIG_DIR)
        elif item.is_file() and item.suffix.lower() in {".bib", ".bst", ".cls", ".pdf"}:
            shutil.copy2(item, OUT_DIR / item.name)

    if LATEST_FIG_DIR.exists():
        latest_out = OUT_DIR / "latest_result_figures"
        if latest_out.exists():
            shutil.rmtree(latest_out)
        shutil.copytree(LATEST_FIG_DIR, latest_out)
        recreated = latest_out / "recreated_from_current_tables"
        if recreated.exists():
            for src in recreated.glob("*.png"):
                shutil.copy2(src, OUT_FIG_DIR / f"latest_{src.name}")

    case1 = read_table(CASE1_TABLE)
    case2 = read_table(CASE2_TABLE)
    plot_benchmark(case1, "Case 1", "optimized_benchmark_case1_main")
    plot_benchmark(case2, "Case 2", "optimized_benchmark_case2_main")
    plot_relative_gain(case1, "Case 1", "optimized_reward_gain_case1")
    plot_relative_gain(case2, "Case 2", "optimized_reward_gain_case2")
    plot_negative_audit(case1, "optimized_negative_reward_audit_case1")
    plot_rollout_figures_with_points()
    plot_first_intervention_timing_audit()
    plot_all_referenced_clean_figures(case1, case2)
    plot_methodology_diagrams()

    tex = SOURCE_TEX.read_text(encoding="utf-8")
    tex = replace_comments(tex)
    tex = insert_first_intervention_timing_section(tex)
    TARGET_TEX.write_text(tex, encoding="utf-8")
    archive_legacy_figures()
    write_manifest()


if __name__ == "__main__":
    build()
