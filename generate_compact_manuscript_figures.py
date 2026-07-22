from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch
from matplotlib.ticker import FuncFormatter


CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
RESULT_FIG_DIR = PROJECT_ROOT / "blue_corrected_results_20260617" / "figures_ipynb"
LATEX_FIG_DIR = PROJECT_ROOT / "Latex" / "figures_ipynb"

DARK = "#172033"
BLUE = "#0B587C"
FILL = "#DFF1FA"
GRAY = "#6B7280"
LIGHT_GRAY = "#CBD5E1"
ORANGE = "#F97316"
RED = "#E3342F"
GREEN = "#188A63"
SKY = "#9ED8F5"

TICK_FONT = 17
LABEL_FONT = 24
PANEL_FONT = 20
LEGEND_FONT = 17
VALUE_FONT = 13
LINE_WIDTH = 3.4


def _ensure_dirs() -> None:
    RESULT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    LATEX_FIG_DIR.mkdir(parents=True, exist_ok=True)


def _save(fig: plt.Figure, stem: str) -> None:
    for folder in (RESULT_FIG_DIR, LATEX_FIG_DIR):
        fig.savefig(folder / f"{stem}.png", dpi=300, bbox_inches="tight")
        fig.savefig(folder / f"{stem}.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _k_formatter(value: float, _pos: int) -> str:
    abs_value = abs(value)
    if abs_value >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if abs_value >= 1_000:
        return f"{value / 1_000:.1f}k"
    if abs_value < 10 and value != 0:
        return f"{value:.1f}"
    return f"{value:.0f}"


def _short_number(value: float) -> str:
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if abs(value) >= 1_000:
        return f"{value / 1_000:.1f}k"
    if abs(value) >= 100:
        return f"{value:.0f}"
    return f"{value:.1f}"


def _arrow_axes(ax: plt.Axes, *, x_at_zero: bool = False) -> None:
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(False)
    ax.tick_params(axis="both", colors=DARK, labelsize=TICK_FONT, width=0)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    y_base = 0 if x_at_zero and y0 < 0 < y1 else y0
    ax.add_patch(
        FancyArrowPatch(
            (x0, y_base),
            (x1, y_base),
            arrowstyle="-|>",
            mutation_scale=18,
            linewidth=1.8,
            color=DARK,
            clip_on=False,
        )
    )
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0),
            (x0, y1),
            arrowstyle="-|>",
            mutation_scale=18,
            linewidth=1.8,
            color=DARK,
            clip_on=False,
        )
    )


def _panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        0.02,
        0.96,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=PANEL_FONT,
        fontweight="bold",
        color=DARK,
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=DARK, lw=1.0, alpha=0.94),
        zorder=10,
    )


def _read_benchmark() -> pd.DataFrame:
    recreated = (
        CODE_DIR
        / "outputs"
        / "predictive_loop"
        / "20260614_014401"
        / "paper_style_correct_figures"
        / "recreated_from_current_tables"
    )

    def convert(path: Path, case: str) -> pd.DataFrame:
        raw = pd.read_csv(path)
        labels = {
            "GSL-DQN": "Proposed",
            "GSL-DQN (QMIX-based)": "Proposed",
            "DQN": "DQN",
            "PPO": "PPO",
            "Dueling DQN": "Dueling",
            "Double DQN": "Double",
            "QMIX": "QMIX",
            "MAPPO": "MAPPO",
            "IQL": "IQL",
            "VDN": "VDN",
        }
        out = pd.DataFrame(
            {
                "case": case,
                "short": raw["model"].map(labels),
                "return_value": raw["net_reward"],
                "fail_cost": raw["fail_cost"],
                "pm_cost": raw["pm_cost"],
                "maint_count": raw["maintenance_count"],
            }
        )
        return out[out["short"].notna()].copy()

    case1 = convert(recreated / "case1_benchmark_with_errorbars.csv", "Case 1")
    case2 = convert(recreated / "case2_benchmark_with_errorbars.csv", "Case 2")
    baselines = pd.concat(
        [
            pd.read_csv(CODE_DIR / "table_case1_benchmark.csv"),
            pd.read_csv(CODE_DIR / "table_case2_benchmark.csv"),
        ],
        ignore_index=True,
    )
    baselines = baselines[baselines["variant"].eq("No-maint baseline")].copy()
    baselines = baselines.rename(
        columns={
            "return_value": "return_value",
            "fail_cost": "fail_cost",
            "pm_cost": "pm_cost",
            "maint_count": "maint_count",
        }
    )
    baselines["short"] = "No-maint"
    baselines = baselines[["case", "short", "return_value", "fail_cost", "pm_cost", "maint_count"]]
    return pd.concat([case1, case2, baselines], ignore_index=True)


def _plot_benchmark_panel(ax: plt.Axes, frame: pd.DataFrame, *, case: str, metric: str, label: str) -> None:
    orders = {
        "Case 1": ["Proposed", "DQN", "PPO", "Dueling", "Double", "No-maint"],
        "Case 2": ["Proposed", "QMIX", "MAPPO", "IQL", "VDN", "No-maint"],
    }
    data = frame[frame["case"] == case].copy()
    data["order"] = data["short"].map({name: idx for idx, name in enumerate(orders[case])})
    data = data.sort_values("order")
    values = pd.to_numeric(data[metric], errors="coerce").fillna(0.0).to_numpy()
    labels = data["short"].tolist()
    colors = [BLUE if item == "Proposed" else (GRAY if item == "No-maint" else LIGHT_GRAY) for item in labels]
    x = np.arange(len(labels))
    bars = ax.bar(x, values, color=colors, edgecolor=DARK, linewidth=0.8, zorder=3)
    high = max(float(np.nanmax(values)), 1.0)
    low = min(float(np.nanmin(values)), 0.0)
    span = max(high - low, 1.0)
    ax.set_ylim(low - 0.08 * span, high + 0.23 * span)
    ax.set_xlim(-0.6, len(labels) - 0.35)
    for bar, value in zip(bars, values):
        ax.annotate(
            _short_number(float(value)),
            xy=(bar.get_x() + bar.get_width() / 2, value),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=VALUE_FONT,
            color=DARK,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=12, color=DARK)
    ax.yaxis.set_major_formatter(FuncFormatter(_k_formatter))
    _panel_label(ax, f"{case} {label}")
    _arrow_axes(ax, x_at_zero=True)


def plot_benchmark_dashboard() -> None:
    frame = _read_benchmark()
    fig, axes = plt.subplots(2, 4, figsize=(21.0, 10.8))
    fig.patch.set_facecolor("white")
    metrics = [
        ("return_value", "net reward"),
        ("fail_cost", "failure cost"),
        ("pm_cost", "PM cost"),
        ("maint_count", "maintenance count"),
    ]
    for row, case in enumerate(["Case 1", "Case 2"]):
        for col, (metric, label) in enumerate(metrics):
            _plot_benchmark_panel(axes[row, col], frame, case=case, metric=metric, label=label)
    fig.supxlabel("Compared policy", fontsize=LABEL_FONT, fontweight="bold", color=DARK, y=0.045)
    fig.supylabel("Ledger value", fontsize=LABEL_FONT, fontweight="bold", color=DARK, x=0.012)
    fig.tight_layout(rect=(0.03, 0.07, 1.0, 1.0), h_pad=2.0, w_pad=1.6)
    _save(fig, "benchmark_comparison_cases")


def _read_first_intervention(case: str) -> pd.DataFrame:
    stem = "case1" if case == "Case 1" else "case2"
    return pd.read_csv(RESULT_FIG_DIR / f"first_intervention_timing_{stem}.csv")


def _plot_timing_reward(ax: plt.Axes, frame: pd.DataFrame, *, case: str) -> None:
    x = frame["first_activation_step"].to_numpy(dtype=float)
    y = frame["final_reward_if_activated_here"].to_numpy(dtype=float)
    no_maint = float(frame["no_maintenance_reward"].iloc[0])
    method_tau = int(frame["method_selected_first_activation_step"].iloc[0])
    historical_tau = int(frame["actual_policy_first_maintenance_step"].iloc[0])
    method_reward = float(frame["method_selected_reward"].iloc[0])
    markevery = max(1, len(frame) // 12)
    ax.plot(x, y, color=BLUE, linewidth=LINE_WIDTH, marker="o", markersize=4.0, markevery=markevery, label="Policy activated at tau")
    ax.axhline(no_maint, color=GRAY, linewidth=2.5, linestyle="--", label="No-maint baseline")
    ax.scatter([method_tau], [method_reward], marker="*", s=290, color="#FBBF24", edgecolor=DARK, linewidth=0.9, zorder=6, label="Method-selected tau")
    hist_y = float(frame.loc[frame["first_activation_step"] == historical_tau, "final_reward_if_activated_here"].iloc[0])
    ax.scatter([historical_tau], [hist_y], marker="^", s=160, color=RED, edgecolor=DARK, linewidth=0.8, zorder=6, label="Historical first maintenance")
    ymin = min(float(np.nanmin(y)), no_maint)
    ymax = max(float(np.nanmax(y)), no_maint)
    span = max(ymax - ymin, 1.0)
    ax.set_ylim(ymin - 0.08 * span, ymax + 0.22 * span)
    ax.set_xlim(float(np.nanmin(x)), float(np.nanmax(x)))
    ax.yaxis.set_major_formatter(FuncFormatter(_k_formatter))
    ax.set_ylabel("Final cumulative reward", fontsize=LABEL_FONT - 2, fontweight="bold", color=DARK)
    _panel_label(ax, f"{case} activation value")
    _arrow_axes(ax)


def _plot_timing_cost(ax: plt.Axes, frame: pd.DataFrame, *, case: str) -> None:
    x = frame["first_activation_step"].to_numpy(dtype=float)
    y = frame["timing_opportunity_cost"].to_numpy(dtype=float)
    method_tau = int(frame["method_selected_first_activation_step"].iloc[0])
    markevery = max(1, len(frame) // 12)
    ax.plot(x, y, color=ORANGE, linewidth=LINE_WIDTH, marker="o", markersize=4.0, markevery=markevery)
    ax.scatter([method_tau], [0.0], marker="*", s=290, color="#FBBF24", edgecolor=DARK, linewidth=0.9, zorder=6)
    ymax = max(float(np.nanmax(y)), 1.0)
    ax.set_ylim(0, ymax * 1.22)
    ax.set_xlim(float(np.nanmin(x)), float(np.nanmax(x)))
    ax.yaxis.set_major_formatter(FuncFormatter(_k_formatter))
    ax.set_xlabel("First intervention activation step", fontsize=LABEL_FONT - 1, fontweight="bold", color=DARK)
    ax.set_ylabel("Opportunity cost", fontsize=LABEL_FONT - 2, fontweight="bold", color=DARK)
    _panel_label(ax, f"{case} timing loss")
    _arrow_axes(ax)


def plot_first_intervention_dashboard() -> None:
    case1 = _read_first_intervention("Case 1")
    case2 = _read_first_intervention("Case 2")
    fig, axes = plt.subplots(2, 2, figsize=(18.6, 11.2), sharex="col")
    fig.patch.set_facecolor("white")
    _plot_timing_reward(axes[0, 0], case1, case="Case 1")
    _plot_timing_reward(axes[0, 1], case2, case="Case 2")
    _plot_timing_cost(axes[1, 0], case1, case="Case 1")
    _plot_timing_cost(axes[1, 1], case2, case="Case 2")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    legend = fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=LEGEND_FONT)
    for text in legend.get_texts():
        text.set_color(DARK)
    fig.tight_layout(rect=(0.025, 0.09, 1.0, 1.0), h_pad=2.0, w_pad=1.8)
    _save(fig, "first_intervention_audit_cases")


def _read_single_step(case: str) -> pd.DataFrame:
    stem = "case1" if case == "Case 1" else "case2"
    return pd.read_csv(LATEX_FIG_DIR / f"single_step_decision_impact_{stem}.csv")


def _plot_single_step_panel(ax: plt.Axes, frame: pd.DataFrame, *, case: str, include_logistics: bool) -> None:
    data = frame.copy()
    data["delta_hi_scaled"] = data["delta_hi"].astype(float) * 10000.0
    metrics = [
        ("delta_hi_scaled", "HI delta x 10^4", GREEN),
        ("delta_gross_profit", "Gross-profit delta", SKY),
        ("pm_cost", "PM cost", ORANGE),
        ("delta_net_reward", "Net-reward delta", BLUE),
    ]
    if include_logistics:
        metrics.insert(3, ("delta_logistics_cost", "Logistics-cost delta", GRAY))
    x = np.arange(len(data))
    width = 0.14 if include_logistics else 0.17
    offsets = (np.arange(len(metrics)) - (len(metrics) - 1) / 2) * width
    values_all: list[float] = []
    for idx, (column, label, color) in enumerate(metrics):
        values = pd.to_numeric(data[column], errors="coerce").fillna(0.0).to_numpy()
        values_all.extend(values.tolist())
        bars = ax.bar(x + offsets[idx], values, width=width * 0.9, color=color, edgecolor=DARK, linewidth=0.75, label=label, zorder=3)
        for bar, value in zip(bars, values):
            va = "bottom" if value >= 0 else "top"
            pad = 7 if value >= 0 else -7
            ax.annotate(
                _short_number(float(value)),
                xy=(bar.get_x() + bar.get_width() / 2, value),
                xytext=(0, pad),
                textcoords="offset points",
                ha="center",
                va=va,
                fontsize=VALUE_FONT,
                color=DARK,
            )
    low = min(values_all + [0.0])
    high = max(values_all + [0.0])
    span = max(high - low, 1.0)
    ax.set_ylim(low - 0.18 * span, high + 0.25 * span)
    ax.set_xlim(-0.65, len(data) - 0.35)
    labels = [f"{row.decision_unit}\nstep {int(row.step)}\n{row.action}" for row in data.itertuples(index=False)]
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11.5, color=DARK)
    ax.set_ylabel("Ledger units and HI delta", fontsize=LABEL_FONT - 2, fontweight="bold", color=DARK)
    _panel_label(ax, f"{case} one-step action effect")
    _arrow_axes(ax, x_at_zero=True)


def plot_single_step_dashboard() -> None:
    case1 = _read_single_step("Case 1")
    case2 = _read_single_step("Case 2")
    fig, axes = plt.subplots(2, 1, figsize=(18.8, 11.5))
    fig.patch.set_facecolor("white")
    _plot_single_step_panel(axes[0], case1, case="Case 1", include_logistics=False)
    _plot_single_step_panel(axes[1], case2, case="Case 2", include_logistics=True)
    handles, labels = axes[1].get_legend_handles_labels()
    legend = fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=LEGEND_FONT)
    for text in legend.get_texts():
        text.set_color(DARK)
    fig.supxlabel("Decision unit and selected one-step action", fontsize=LABEL_FONT, fontweight="bold", color=DARK, y=0.055)
    fig.tight_layout(rect=(0.02, 0.105, 1.0, 1.0), h_pad=1.8)
    _save(fig, "single_step_decision_impact_cases")


def _short_variant(text: str) -> str:
    if "GSL-DQN" in text:
        return "Proposed"
    if "Dueling" in text:
        return "Dueling"
    if "PPO" in text:
        return "PPO"
    if "DQN" in text:
        return "DQN"
    if "QMIX" in text:
        return "QMIX"
    if "VDN" in text:
        return "VDN"
    if "IQL" in text:
        return "IQL"
    if "MAPPO" in text:
        return "MAPPO"
    return text[:12]


def _plot_frontier_panel(ax: plt.Axes, frame: pd.DataFrame, *, case: str) -> None:
    data = frame[frame["case"] == case].copy()
    data = data[~data["variant"].str.contains("Static governance", na=False)].copy()
    data["x"] = pd.to_numeric(data["pm_cost"], errors="coerce") / np.maximum(
        pd.to_numeric(data["maint_count"], errors="coerce").fillna(0.0).to_numpy(),
        1.0,
    )
    data["y"] = pd.to_numeric(data["mean_hi"], errors="coerce")
    data["safety"] = pd.to_numeric(data["safety_score"], errors="coerce").fillna(0.0)
    data = data.replace([np.inf, -np.inf], np.nan).dropna(subset=["x", "y"])
    scatter = ax.scatter(
        data["x"],
        data["y"],
        c=data["safety"],
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        s=185,
        edgecolor=DARK,
        linewidth=0.9,
        zorder=3,
    )
    for row in data.itertuples(index=False):
        ax.annotate(
            _short_variant(str(row.variant)),
            xy=(float(row.x), float(row.y)),
            xytext=(8, 7),
            textcoords="offset points",
            fontsize=VALUE_FONT,
            color=DARK,
            ha="left",
        )
    xmin, xmax = float(data["x"].min()), float(data["x"].max())
    ymin, ymax = float(data["y"].min()), float(data["y"].max())
    ax.set_xlim(xmin - 0.14 * max(xmax - xmin, 1.0), xmax + 0.23 * max(xmax - xmin, 1.0))
    ax.set_ylim(ymin - 0.16 * max(ymax - ymin, 0.01), ymax + 0.18 * max(ymax - ymin, 0.01))
    ax.set_xlabel("Maintenance cost per intervention", fontsize=LABEL_FONT - 2, fontweight="bold", color=DARK)
    ax.set_ylabel("Mean HI", fontsize=LABEL_FONT - 2, fontweight="bold", color=DARK)
    _panel_label(ax, f"{case} strategy frontier")
    _arrow_axes(ax)
    return scatter


def plot_strategy_frontier_dashboard() -> None:
    frame = pd.read_csv(CODE_DIR / "table_ablation.csv")
    fig, axes = plt.subplots(1, 2, figsize=(17.8, 7.5))
    fig.patch.set_facecolor("white")
    scatter = _plot_frontier_panel(axes[0], frame, case="Case 1")
    _plot_frontier_panel(axes[1], frame, case="Case 2")
    fig.subplots_adjust(left=0.06, right=0.86, bottom=0.14, top=0.95, wspace=0.32)
    cax = fig.add_axes([0.90, 0.22, 0.018, 0.56])
    cbar = fig.colorbar(scatter, cax=cax)
    cbar.set_label("Safety score", fontsize=LABEL_FONT - 3, fontweight="bold", color=DARK)
    cbar.ax.tick_params(labelsize=TICK_FONT - 1, colors=DARK)
    _save(fig, "strategy_frontier_cases")


def main() -> None:
    _ensure_dirs()
    plot_benchmark_dashboard()
    plot_first_intervention_dashboard()
    plot_single_step_dashboard()
    plot_strategy_frontier_dashboard()
    print("Generated compact manuscript dashboards.")


if __name__ == "__main__":
    main()
