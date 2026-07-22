from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, FancyArrowPatch
from matplotlib.ticker import FuncFormatter


CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
OUT_FIG_DIR = PROJECT_ROOT / "blue_corrected_results_20260617" / "figures_ipynb"
LATEX_FIG_DIR = PROJECT_ROOT / "Latex" / "figures_ipynb"

DARK = "#172033"
BLUE = "#0B587C"
LIGHT_BLUE = "#8ECFE8"
GRAY = "#6B7280"
RED = "#DC2626"
ORANGE = "#F97316"
GREEN = "#188A63"
PURPLE = "#7C3AED"
PINK = "#DB2777"
BROWN = "#92400E"
TEAL = "#0F766E"
GOLD = "#B7791F"
SLATE = "#334155"

TICK_FONT = 17
LABEL_FONT = 25
LEGEND_FONT = 18
CALLOUT_FONT = 18
EPISODE_FONT = 17
PANEL_FONT = 21
SMALL_PANEL_FONT = 16
LINE_POLICY = 3.8
LINE_BASELINE = 3.0
LINE_ACTION = 3.2


def _import_core():
    sys.path.insert(0, str(CODE_DIR))
    import predictive_loop_core as plc  # noqa: WPS433

    return plc


def _level_from_action(action: object) -> float:
    text = str(action).lower()
    if text in {"false", "0", "none", "nan"}:
        return 0.0
    if "minor" in text:
        return 1.0
    if "general" in text:
        return 2.0
    if "perfect" in text or "major" in text:
        return 3.0
    return 1.0


def _k_formatter(value: float, _pos: int) -> str:
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if abs(value) >= 1000:
        return f"{value / 1000:.1f}k"
    if abs(value) < 1e-9:
        return "0"
    return f"{value:.1f}"


def _arrow_axes(ax: plt.Axes, *, x_axis_at_zero: bool = False) -> None:
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis="both", colors=DARK, labelsize=TICK_FONT, width=0.0)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    y_base = 0.0 if x_axis_at_zero and y0 < 0 < y1 else y0
    ax.add_patch(
        FancyArrowPatch(
            (x0, y_base),
            (x1, y_base),
            arrowstyle="-|>",
            mutation_scale=22,
            linewidth=2.2,
            color=DARK,
            clip_on=False,
        )
    )
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0),
            (x0, y1),
            arrowstyle="-|>",
            mutation_scale=22,
            linewidth=2.2,
            color=DARK,
            clip_on=False,
        )
    )


def _save(fig: plt.Figure, stem: str) -> None:
    for folder in (OUT_FIG_DIR, LATEX_FIG_DIR):
        folder.mkdir(parents=True, exist_ok=True)
        fig.savefig(folder / f"{stem}.png", dpi=300, bbox_inches="tight")
        fig.savefig(folder / f"{stem}.pdf", dpi=300, bbox_inches="tight")


def _near_baseline_discontinuity(frame: pd.DataFrame, idx: int, *, lookback: int = 6) -> bool:
    lo = max(0, idx - lookback)
    hi = min(len(frame), idx + 1)
    if "baseline_fail_cost" in frame.columns:
        if (frame["baseline_fail_cost"].astype(float).iloc[lo:hi] > 0).any():
            return True
    if "baseline_net_reward" in frame.columns:
        if (frame["baseline_net_reward"].astype(float).iloc[lo:hi].abs() < 1e-9).any():
            return True
    return False


def _select_no_maint_baseline_event(
    frame: pd.DataFrame,
    y_baseline: str,
    *,
    cumulative: bool,
) -> int | None:
    if y_baseline != "baseline_hi_mean" and not (cumulative and y_baseline == "baseline_net_reward"):
        return None

    x = frame["step"].astype(float).to_numpy()
    raw = frame[y_baseline].astype(float).to_numpy()
    if len(raw) < 3:
        return None

    x_span = max(float(x.max() - x.min()), 1.0)
    mid_mask = (x >= x.min() + 0.12 * x_span) & (x <= x.min() + 0.90 * x_span)
    changes = np.diff(raw, prepend=raw[0])
    scores = np.full(len(raw), -np.inf)

    if y_baseline == "baseline_hi_mean":
        positive = changes > 0
        local = np.array([_near_baseline_discontinuity(frame, i) for i in range(len(raw))])
        scores[mid_mask & positive & local] = changes[mid_mask & positive & local]
        if not np.isfinite(scores).any():
            scores[mid_mask & positive] = changes[mid_mask & positive]
        threshold = max(0.03, 4.0 * float(np.nanmedian(np.abs(np.diff(raw)))))
    else:
        positive_recovery = changes > 0
        local = np.array([_near_baseline_discontinuity(frame, i) for i in range(len(raw))])
        scores[mid_mask & positive_recovery & local] = changes[mid_mask & positive_recovery & local]
        if not np.isfinite(scores).any():
            scores[mid_mask & positive_recovery] = changes[mid_mask & positive_recovery]
        threshold = max(1000.0, 2.0 * float(np.nanmedian(np.abs(np.diff(raw)))))

    if not np.isfinite(scores).any():
        return None
    idx = int(np.nanargmax(scores))
    return idx if scores[idx] >= threshold else None


def _baseline_event_label(frame: pd.DataFrame, idx: int) -> str:
    start, end, detail = _baseline_event_window(frame, idx)
    if start == end:
        return f"No-maint baseline\nevent t={end}\n{detail}"
    return f"No-maint baseline\nevent t={start}-{end}\n{detail}"


def _baseline_event_window(frame: pd.DataFrame, idx: int) -> tuple[int, int, str]:
    x = frame["step"].astype(int).to_numpy()
    lo = max(0, idx - 6)
    event_steps: list[int] = []

    if "baseline_fail_cost" in frame.columns:
        fail = frame["baseline_fail_cost"].astype(float).to_numpy()
        event_steps.extend(int(x[i]) for i in range(lo, idx + 1) if fail[i] > 0)
    if "baseline_net_reward" in frame.columns:
        reward = frame["baseline_net_reward"].astype(float).to_numpy()
        event_steps.extend(int(x[i]) for i in range(lo, idx + 1) if abs(reward[i]) < 1e-9)

    start = min(event_steps) if event_steps else int(x[max(0, idx - 1)])
    end = int(x[idx])
    detail = "failure/logistics reset" if "baseline_logistics_cost" in frame.columns else "failure/outage reset"
    return start, end, detail


def _annotate_no_maint_baseline_event(
    ax: plt.Axes,
    frame: pd.DataFrame,
    y_baseline: str,
    baseline: np.ndarray,
    *,
    cumulative: bool,
) -> None:
    idx = _select_no_maint_baseline_event(frame, y_baseline, cumulative=cumulative)
    if idx is None:
        return

    x = frame["step"].astype(float).to_numpy()
    x_i = float(x[idx])
    y_i = float(baseline[idx])
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    x_span = max(x1 - x0, 1.0)
    y_span = max(y1 - y0, 1.0)

    if x_i < x0 + 0.48 * x_span:
        text_x = min(x_i + 0.18 * x_span, x1 - 0.10 * x_span)
        ha = "left"
    else:
        text_x = max(x_i - 0.22 * x_span, x0 + 0.10 * x_span)
        ha = "right"

    text_y = y_i + 0.18 * y_span
    va = "bottom"
    if text_y > y1 - 0.08 * y_span:
        text_y = y_i - 0.18 * y_span
        va = "top"

    ax.scatter(
        [x_i],
        [y_i],
        marker="o",
        s=120,
        facecolor="white",
        edgecolor=ORANGE,
        linewidth=2.4,
        zorder=10,
    )
    ax.annotate(
        _baseline_event_label(frame, idx),
        xy=(x_i, y_i),
        xytext=(text_x, text_y),
        ha=ha,
        va=va,
        fontsize=CALLOUT_FONT,
        color=BROWN,
        bbox={"boxstyle": "round,pad=0.34", "facecolor": "white", "edgecolor": ORANGE, "linewidth": 1.9},
        arrowprops={"arrowstyle": "-|>", "linewidth": 2.1, "color": ORANGE, "shrinkA": 5, "shrinkB": 5},
        zorder=11,
    )


def _plot_policy_baseline_panel(
    ax: plt.Axes,
    frame: pd.DataFrame,
    *,
    panel_label: str,
    y_policy: str,
    y_baseline: str,
    y_label: str,
    cumulative: bool = False,
    sequential_arrows: bool = False,
    annotate_baseline_event: bool = True,
    show_x_axis: bool = True,
) -> None:
    df = frame.copy()
    x = df["step"].astype(int).to_numpy()
    policy = df[y_policy].astype(float).to_numpy()
    baseline = df[y_baseline].astype(float).to_numpy()
    if cumulative:
        policy = np.cumsum(policy)
        baseline = np.cumsum(baseline)

    ax.set_facecolor("white")
    ax.plot(
        x,
        baseline,
        color=GRAY,
        linewidth=LINE_BASELINE,
        linestyle="--",
        marker="D",
        markevery=max(1, len(x) // 12),
        markersize=4.8,
        markerfacecolor="white",
        markeredgewidth=1.15,
        zorder=3,
    )
    ax.plot(x, policy, color=BLUE, linewidth=LINE_POLICY, zorder=5)
    ax.fill_between(x, baseline, policy, color=LIGHT_BLUE, alpha=0.18, linewidth=0.0, zorder=2)

    maint_mask = df["maintenance_count"].astype(float).to_numpy() > 0
    if maint_mask.any():
        ax.scatter(
            x[maint_mask],
            policy[maint_mask],
            marker="^",
            s=96,
            color=RED,
            edgecolor=DARK,
            linewidth=0.7,
            zorder=7,
        )

    all_values = np.concatenate([policy, baseline])
    low = float(np.nanmin(all_values))
    high = float(np.nanmax(all_values))
    span = max(high - low, 1.0)
    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(low - 0.12 * span, high + 0.22 * span)
    if show_x_axis:
        ax.set_xlabel("Time step", fontsize=LABEL_FONT - 3, fontweight="bold", color=DARK, labelpad=10)
    else:
        ax.set_xlabel("")
        ax.tick_params(axis="x", labelbottom=False)
    ax.set_ylabel(y_label, fontsize=LABEL_FONT - 3, fontweight="bold", color=DARK, labelpad=10)
    ax.yaxis.set_major_formatter(FuncFormatter(_k_formatter))
    ax.grid(False)

    if sequential_arrows:
        selected = _select_sequential_events(df, max_events=3)
        label_shift = 0.08 * span
        for rank, idx in enumerate(selected, start=1):
            x_i = float(x[idx])
            y0 = float(baseline[idx])
            y1 = float(policy[idx])
            if abs(y1 - y0) < 1e-12:
                y1 = y0 + 0.015 * span
            ax.annotate(
                "",
                xy=(x_i, y1),
                xytext=(x_i, y0),
                arrowprops={
                    "arrowstyle": "-|>",
                    "linewidth": 2.4,
                    "color": RED,
                    "shrinkA": 0,
                    "shrinkB": 0,
                },
                zorder=8,
            )
            ax.text(
                x_i,
                y1 + label_shift if y1 >= y0 else y1 - label_shift,
                f"{rank}",
                ha="center",
                va="center",
                fontsize=EPISODE_FONT,
                fontweight="bold",
                color=RED,
                bbox={"boxstyle": "circle,pad=0.23", "facecolor": "white", "edgecolor": RED, "linewidth": 1.5},
                zorder=9,
            )

    if annotate_baseline_event:
        _annotate_no_maint_baseline_event(ax, df, y_baseline, baseline, cumulative=cumulative)
    ax.text(
        0.03,
        0.94,
        panel_label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=PANEL_FONT,
        fontweight="bold",
        color=DARK,
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "white", "edgecolor": DARK, "linewidth": 1.2},
        zorder=12,
    )
    _arrow_axes(ax)


def _draw_cross_panel_baseline_event_guide(
    fig: plt.Figure,
    top_ax: plt.Axes,
    bottom_ax: plt.Axes,
    frame: pd.DataFrame,
    *,
    label_x_fraction: float,
) -> None:
    idx_candidates = [
        _select_no_maint_baseline_event(frame, "baseline_hi_mean", cumulative=False),
        _select_no_maint_baseline_event(frame, "baseline_net_reward", cumulative=True),
    ]
    valid = [idx for idx in idx_candidates if idx is not None]
    if not valid:
        return

    windows = [_baseline_event_window(frame, int(idx)) for idx in valid]
    start = min(item[0] for item in windows)
    end = max(item[1] for item in windows)
    detail = windows[-1][2]
    center = 0.5 * (start + end)

    for ax in (top_ax, bottom_ax):
        ax.axvspan(start, end, color=ORANGE, alpha=0.08, linewidth=0.0, zorder=1)
        ax.axvline(center, color=ORANGE, linestyle=(0, (4, 4)), linewidth=2.2, alpha=0.95, zorder=2)

    bridge = ConnectionPatch(
        xyA=(center, 0.0),
        coordsA=top_ax.get_xaxis_transform(),
        xyB=(center, 1.0),
        coordsB=bottom_ax.get_xaxis_transform(),
        arrowstyle="-",
        linewidth=2.2,
        linestyle=(0, (4, 4)),
        color=ORANGE,
        alpha=0.95,
        clip_on=False,
        zorder=2,
    )
    fig.add_artist(bridge)

    bbox = top_ax.get_position()
    text_x = bbox.x0 + label_x_fraction * bbox.width
    text_y = min(0.985, bbox.y1 + 0.030)
    label = f"No-maint baseline event\n t={start}-{end}: {detail}"
    top_ax.annotate(
        label,
        xy=(center, 1.0),
        xycoords=top_ax.get_xaxis_transform(),
        xytext=(text_x, text_y),
        textcoords=fig.transFigure,
        ha="center",
        va="bottom",
        fontsize=CALLOUT_FONT,
        color=BROWN,
        bbox={"boxstyle": "round,pad=0.34", "facecolor": "white", "edgecolor": ORANGE, "linewidth": 1.9},
        arrowprops={"arrowstyle": "-|>", "linewidth": 2.0, "color": ORANGE, "shrinkA": 5, "shrinkB": 5},
        annotation_clip=False,
        zorder=20,
    )


def _plot_cross_case_comparison(
    case1: pd.DataFrame,
    case2: pd.DataFrame,
    *,
    stem: str,
    sequential_arrows: bool,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(18.8, 12.6))
    fig.patch.set_facecolor("white")
    panels = [
        (axes[0, 0], case1, "Case 1 HI", "policy_hi_mean", "baseline_hi_mean", "Mean HI", False),
        (axes[0, 1], case2, "Case 2 HI", "policy_hi_mean", "baseline_hi_mean", "Mean HI", False),
        (
            axes[1, 0],
            case1,
            "Case 1 cumulative reward",
            "policy_net_reward",
            "baseline_net_reward",
            "Cumulative net reward",
            True,
        ),
        (
            axes[1, 1],
            case2,
            "Case 2 cumulative reward",
            "policy_net_reward",
            "baseline_net_reward",
            "Cumulative net reward",
            True,
        ),
    ]
    for ax, frame, panel_label, y_policy, y_baseline, y_label, cumulative in panels:
        _plot_policy_baseline_panel(
            ax,
            frame,
            panel_label=panel_label,
            y_policy=y_policy,
            y_baseline=y_baseline,
            y_label=y_label,
            cumulative=cumulative,
            sequential_arrows=sequential_arrows,
            annotate_baseline_event=True,
            show_x_axis=True,
        )

    handles = [
        Line2D([0], [0], color=GRAY, linewidth=LINE_BASELINE, linestyle="--", marker="D", markerfacecolor="white", label="No-maint baseline"),
        Line2D([0], [0], color=BLUE, linewidth=LINE_POLICY, label="Our policy"),
        Line2D([0], [0], color=RED, marker="^", linestyle="None", markersize=10, markeredgecolor=DARK, label="Maintenance point"),
        Line2D([0], [0], color=ORANGE, marker="o", linestyle="None", markersize=9, markerfacecolor="white", markeredgewidth=2.0, label="No-maint baseline event"),
    ]
    legend = fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=4,
        frameon=False,
        fontsize=LEGEND_FONT,
        handlelength=2.8,
        columnspacing=1.4,
    )
    for text in legend.get_texts():
        text.set_color(DARK)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.965, bottom=0.13, hspace=0.34, wspace=0.22)
    _save(fig, stem)
    plt.close(fig)


def _plot_metric_curve(
    frame: pd.DataFrame,
    stem: str,
    y_policy: str,
    y_baseline: str,
    y_label: str,
    *,
    maintenance_col: str = "maintenance_count",
    cumulative: bool = False,
    y_zero_axis: bool = False,
) -> None:
    df = frame.copy()
    x = df["step"].to_numpy()
    policy = df[y_policy].astype(float).to_numpy()
    baseline = df[y_baseline].astype(float).to_numpy()
    if cumulative:
        policy = np.cumsum(policy)
        baseline = np.cumsum(baseline)

    fig, ax = plt.subplots(figsize=(14.4, 7.2))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.plot(x, policy, color=BLUE, linewidth=LINE_POLICY, label="Our policy", zorder=4)
    ax.plot(
        x,
        baseline,
        color=GRAY,
        linewidth=LINE_BASELINE,
        linestyle="--",
        marker="D",
        markevery=max(1, len(x) // 20),
        markersize=5.0,
        markerfacecolor="white",
        markeredgewidth=1.1,
        label="No-maint baseline",
        zorder=3,
    )

    maint_mask = df[maintenance_col].astype(float).to_numpy() > 0
    if maint_mask.any():
        ax.scatter(
            x[maint_mask],
            policy[maint_mask],
            marker="^",
            s=104,
            color=RED,
            edgecolor=DARK,
            linewidth=0.6,
            label="Maintenance action",
            zorder=5,
        )

    low = float(np.nanmin([policy.min(), baseline.min(), 0.0 if y_zero_axis else min(policy.min(), baseline.min())]))
    high = float(np.nanmax([policy.max(), baseline.max(), 0.0 if y_zero_axis else max(policy.max(), baseline.max())]))
    span = max(high - low, 1.0)
    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(low - 0.08 * span, high + 0.12 * span)
    ax.set_xlabel("Time step", fontsize=LABEL_FONT, fontweight="bold", color=DARK, labelpad=14)
    ax.set_ylabel(y_label, fontsize=LABEL_FONT, fontweight="bold", color=DARK, labelpad=14)
    ax.yaxis.set_major_formatter(FuncFormatter(_k_formatter))
    ax.grid(False)
    _annotate_no_maint_baseline_event(ax, df, y_baseline, baseline, cumulative=cumulative)
    _arrow_axes(ax, x_axis_at_zero=y_zero_axis)

    legend = ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3,
        frameon=False,
        fontsize=LEGEND_FONT,
        handlelength=2.4,
        columnspacing=1.6,
    )
    for text in legend.get_texts():
        text.set_color(DARK)

    _save(fig, stem)
    plt.close(fig)


def _plot_metric_pair_panel(
    ax: plt.Axes,
    frame: pd.DataFrame,
    *,
    panel_label: str,
    y_policy: str,
    y_baseline: str,
    y_label: str,
    cumulative: bool = False,
    show_x_axis: bool = True,
    y_zero_axis: bool = False,
) -> None:
    df = frame.copy()
    x = df["step"].astype(int).to_numpy()
    policy = df[y_policy].astype(float).to_numpy()
    baseline = df[y_baseline].astype(float).to_numpy()
    if cumulative:
        policy = np.cumsum(policy)
        baseline = np.cumsum(baseline)

    ax.set_facecolor("white")
    ax.plot(x, policy, color=BLUE, linewidth=3.0, label="Our policy", zorder=4)
    ax.plot(
        x,
        baseline,
        color=GRAY,
        linewidth=2.35,
        linestyle="--",
        marker="D",
        markevery=max(1, len(x) // 10),
        markersize=3.7,
        markerfacecolor="white",
        markeredgewidth=0.9,
        label="No-maint baseline",
        zorder=3,
    )
    maint_mask = df["maintenance_count"].astype(float).to_numpy() > 0
    if maint_mask.any():
        ax.scatter(
            x[maint_mask],
            policy[maint_mask],
            marker="^",
            s=58,
            color=RED,
            edgecolor=DARK,
            linewidth=0.45,
            zorder=5,
        )

    low = float(np.nanmin([policy.min(), baseline.min(), 0.0 if y_zero_axis else min(policy.min(), baseline.min())]))
    high = float(np.nanmax([policy.max(), baseline.max(), 0.0 if y_zero_axis else max(policy.max(), baseline.max())]))
    span = max(high - low, 1.0)
    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(low - 0.10 * span, high + 0.16 * span)
    ax.set_ylabel(y_label, fontsize=SMALL_PANEL_FONT, fontweight="bold", color=DARK, labelpad=8)
    if show_x_axis:
        ax.set_xlabel("Time step", fontsize=SMALL_PANEL_FONT, fontweight="bold", color=DARK, labelpad=8)
    else:
        ax.set_xlabel("")
        ax.tick_params(axis="x", labelbottom=False)
    ax.yaxis.set_major_formatter(FuncFormatter(_k_formatter))
    ax.grid(False)
    _arrow_axes(ax, x_axis_at_zero=y_zero_axis)
    ax.text(
        0.03,
        0.92,
        panel_label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=SMALL_PANEL_FONT,
        fontweight="bold",
        color=DARK,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": DARK, "linewidth": 1.0},
        zorder=9,
    )


def _plot_action_panel(ax: plt.Axes, frame: pd.DataFrame, *, case_tag: str, show_x_axis: bool = True) -> None:
    df = frame.copy()
    x = df["step"].astype(int).to_numpy()
    ax.set_facecolor("white")
    if "average_action_level" in df.columns:
        count = df["maintenance_count"].astype(float).to_numpy()
        avg_level = df["average_action_level"].astype(float).to_numpy()
        ax.step(x, count, where="post", color=BLUE, linewidth=2.8, label="Maintained count", zorder=4)
        ax.plot(x, avg_level, color=ORANGE, linewidth=2.5, label="Average level", zorder=4)
        y_high = max(3.4, float(np.nanmax(count)) + 0.5)
        mask = count > 0
        if mask.any():
            ax.scatter(x[mask], count[mask], marker="^", s=62, color=RED, edgecolor=DARK, linewidth=0.45, zorder=5)
        y_label = "Action count / level"
    else:
        level = df["policy_action"].map(_level_from_action).astype(float).to_numpy()
        ax.step(x, level, where="post", color=BLUE, linewidth=2.8, label="Action level", zorder=4)
        y_high = 3.35
        mask = level > 0
        if mask.any():
            ax.scatter(x[mask], level[mask], marker="^", s=62, color=RED, edgecolor=DARK, linewidth=0.45, zorder=5)
        ax.set_yticks([0, 1, 2, 3])
        ax.set_yticklabels(["None", "Minor", "General", "Perfect"], color=DARK, fontsize=11)
        y_label = "Action level"

    ax.plot(x, np.zeros_like(x), color=GRAY, linestyle="--", linewidth=2.0, zorder=3)
    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(-0.25, y_high)
    ax.set_ylabel(y_label, fontsize=SMALL_PANEL_FONT, fontweight="bold", color=DARK, labelpad=8)
    if show_x_axis:
        ax.set_xlabel("Time step", fontsize=SMALL_PANEL_FONT, fontweight="bold", color=DARK, labelpad=8)
    else:
        ax.set_xlabel("")
        ax.tick_params(axis="x", labelbottom=False)
    ax.grid(False)
    _arrow_axes(ax)
    ax.text(
        0.03,
        0.92,
        f"{case_tag} action",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=SMALL_PANEL_FONT,
        fontweight="bold",
        color=DARK,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": DARK, "linewidth": 1.0},
        zorder=9,
    )


def _plot_full_curve_dashboard(frame: pd.DataFrame, *, case_tag: str) -> None:
    fig, axes = plt.subplots(4, 2, figsize=(15.2, 19.4))
    fig.patch.set_facecolor("white")
    panels = [
        ("HI", "policy_hi_mean", "baseline_hi_mean", "Mean HI", False, False),
        ("Step reward", "policy_net_reward", "baseline_net_reward", "Step net reward", False, True),
        ("Cumulative reward", "policy_net_reward", "baseline_net_reward", "Cumulative net reward", True, False),
        ("Gross profit", "policy_gross_profit", "baseline_gross_profit", "Gross profit", False, False),
        ("PM cost", "policy_pm_cost", "baseline_pm_cost", "PM cost", False, True),
        ("Failure cost", "policy_fail_cost", "baseline_fail_cost", "Failure cost", False, True),
    ]

    _plot_metric_pair_panel(
        axes[0, 0],
        frame,
        panel_label=f"{case_tag} {panels[0][0]}",
        y_policy=panels[0][1],
        y_baseline=panels[0][2],
        y_label=panels[0][3],
        cumulative=panels[0][4],
        y_zero_axis=panels[0][5],
        show_x_axis=False,
    )
    _plot_action_panel(axes[0, 1], frame, case_tag=case_tag, show_x_axis=False)
    metric_axes = [axes[1, 0], axes[1, 1], axes[2, 0], axes[2, 1], axes[3, 0]]
    for ax, spec in zip(metric_axes, panels[1:]):
        label, y_policy, y_baseline, y_label, cumulative, y_zero_axis = spec
        _plot_metric_pair_panel(
            ax,
            frame,
            panel_label=f"{case_tag} {label}",
            y_policy=y_policy,
            y_baseline=y_baseline,
            y_label=y_label,
            cumulative=cumulative,
            y_zero_axis=y_zero_axis,
            show_x_axis=ax in axes[3, :],
        )

    if "policy_logistics_cost" in frame.columns:
        _plot_metric_pair_panel(
            axes[3, 1],
            frame,
            panel_label=f"{case_tag} logistics cost",
            y_policy="policy_logistics_cost",
            y_baseline="baseline_logistics_cost",
            y_label="Logistics cost",
            y_zero_axis=True,
            show_x_axis=True,
        )
    else:
        _plot_metric_pair_panel(
            axes[3, 1],
            frame,
            panel_label=f"{case_tag} proxy reward",
            y_policy="policy_net_reward_proxy",
            y_baseline="baseline_net_reward_proxy",
            y_label="Step proxy reward",
            y_zero_axis=True,
            show_x_axis=True,
        )

    handles = [
        Line2D([0], [0], color=BLUE, linewidth=3.0, label="Our policy"),
        Line2D([0], [0], color=GRAY, linewidth=2.35, linestyle="--", marker="D", markerfacecolor="white", label="No-maint baseline"),
        Line2D([0], [0], color=RED, marker="^", linestyle="None", markersize=9, markeredgecolor=DARK, label="Maintenance point"),
    ]
    legend = fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=3,
        frameon=False,
        fontsize=LEGEND_FONT,
        handlelength=2.8,
        columnspacing=1.6,
    )
    for text in legend.get_texts():
        text.set_color(DARK)
    fig.subplots_adjust(left=0.09, right=0.985, top=0.985, bottom=0.075, hspace=0.34, wspace=0.28)
    _save(fig, f"dashboard_full_curve_{case_tag.lower().replace(' ', '_')}")
    plt.close(fig)


def _plot_impact_curve(
    frame: pd.DataFrame,
    stem: str,
    y_policy: str,
    y_baseline: str,
    y_label: str,
    *,
    maintenance_col: str = "maintenance_count",
    cumulative: bool = False,
) -> pd.Series:
    df = frame.copy()
    x = df["step"].to_numpy()
    policy = df[y_policy].astype(float).to_numpy()
    baseline = df[y_baseline].astype(float).to_numpy()
    impact = policy - baseline
    if cumulative:
        impact = np.cumsum(impact)

    fig, ax = plt.subplots(figsize=(14.4, 6.8))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.plot(x, impact, color=BLUE, linewidth=LINE_POLICY, label="Policy impact", zorder=4)
    ax.plot(x, np.zeros_like(x), color=GRAY, linewidth=LINE_BASELINE, linestyle="--", label="No-maint reference", zorder=3)

    maint_mask = df[maintenance_col].astype(float).to_numpy() > 0
    if maint_mask.any():
        ax.scatter(
            x[maint_mask],
            impact[maint_mask],
            marker="^",
            s=102,
            color=RED,
            edgecolor=DARK,
            linewidth=0.6,
            label="Maintenance action",
            zorder=5,
        )

    low = float(np.nanmin([impact.min(), 0.0]))
    high = float(np.nanmax([impact.max(), 0.0]))
    span = max(high - low, 1.0)
    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(low - 0.10 * span, high + 0.14 * span)
    ax.set_xlabel("Time step", fontsize=LABEL_FONT, fontweight="bold", color=DARK, labelpad=14)
    ax.set_ylabel(y_label, fontsize=LABEL_FONT, fontweight="bold", color=DARK, labelpad=14)
    ax.yaxis.set_major_formatter(FuncFormatter(_k_formatter))
    ax.grid(False)
    _arrow_axes(ax, x_axis_at_zero=True)

    legend = ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3,
        frameon=False,
        fontsize=LEGEND_FONT,
        handlelength=2.4,
        columnspacing=1.6,
    )
    for text in legend.get_texts():
        text.set_color(DARK)

    _save(fig, stem)
    plt.close(fig)
    return pd.Series(impact, name=stem)


def _make_impact_curves(
    frame: pd.DataFrame,
    *,
    case_tag: str,
    metrics: list[dict[str, object]],
) -> pd.DataFrame:
    impact_frame = pd.DataFrame({"step": frame["step"].astype(int)})
    manifest_rows: list[dict[str, object]] = []
    for metric in metrics:
        stem = f"impact_curve_{case_tag}_{metric['stem']}"
        series = _plot_impact_curve(
            frame,
            stem,
            str(metric["policy"]),
            str(metric["baseline"]),
            str(metric["label"]),
            cumulative=bool(metric.get("cumulative", False)),
        )
        impact_frame[stem] = series.to_numpy()
        manifest_rows.append(
            {
                "case": case_tag,
                "figure_stem": stem,
                "policy_column": metric["policy"],
                "baseline_column": metric["baseline"],
                "cumulative": bool(metric.get("cumulative", False)),
                "y_label": metric["label"],
            }
        )

    manifest = pd.DataFrame(manifest_rows)
    for folder in (OUT_FIG_DIR, LATEX_FIG_DIR):
        impact_frame.to_csv(folder / f"impact_curve_{case_tag}_source.csv", index=False)
        manifest.to_csv(folder / f"impact_curve_{case_tag}_manifest.csv", index=False)
    return impact_frame


def _plot_impact_panel(
    ax: plt.Axes,
    frame: pd.DataFrame,
    metric: dict[str, object],
    *,
    show_x_axis: bool,
) -> None:
    df = frame.copy()
    x = df["step"].astype(int).to_numpy()
    impact = _impact_values(
        df,
        str(metric["policy"]),
        str(metric["baseline"]),
        cumulative=bool(metric.get("cumulative", False)),
    )
    ax.set_facecolor("white")
    ax.plot(x, impact, color=BLUE, linewidth=2.8, zorder=4)
    ax.plot(x, np.zeros_like(x), color=GRAY, linewidth=2.1, linestyle="--", zorder=3)
    maint_mask = df["maintenance_count"].astype(float).to_numpy() > 0
    if maint_mask.any():
        ax.scatter(
            x[maint_mask],
            impact[maint_mask],
            marker="^",
            s=54,
            color=RED,
            edgecolor=DARK,
            linewidth=0.45,
            zorder=5,
        )

    low = float(np.nanmin([impact.min(), 0.0]))
    high = float(np.nanmax([impact.max(), 0.0]))
    span = max(high - low, 1.0)
    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(low - 0.14 * span, high + 0.18 * span)
    if show_x_axis:
        ax.set_xlabel("Time step", fontsize=SMALL_PANEL_FONT, fontweight="bold", color=DARK, labelpad=8)
    else:
        ax.set_xlabel("")
        ax.tick_params(axis="x", labelbottom=False)
    ax.set_ylabel("Impact", fontsize=SMALL_PANEL_FONT, fontweight="bold", color=DARK, labelpad=8)
    ax.yaxis.set_major_formatter(FuncFormatter(_k_formatter))
    ax.grid(False)
    _arrow_axes(ax, x_axis_at_zero=True)
    label = str(metric["label"]).replace("Delta ", "")
    ax.text(
        0.03,
        0.92,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=SMALL_PANEL_FONT,
        fontweight="bold",
        color=DARK,
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": DARK, "linewidth": 1.0},
        zorder=9,
    )


def _plot_impact_dashboard(
    frame: pd.DataFrame,
    *,
    case_tag: str,
    metrics: list[dict[str, object]],
) -> None:
    ncols = 4
    nrows = int(np.ceil(len(metrics) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(22.8, 5.4 * nrows))
    fig.patch.set_facecolor("white")
    axes_array = np.asarray(axes).reshape(nrows, ncols)
    for idx, metric in enumerate(metrics):
        row, col = divmod(idx, ncols)
        _plot_impact_panel(
            axes_array[row, col],
            frame,
            metric,
            show_x_axis=row == nrows - 1,
        )
    for idx in range(len(metrics), nrows * ncols):
        row, col = divmod(idx, ncols)
        axes_array[row, col].axis("off")

    handles = [
        Line2D([0], [0], color=BLUE, linewidth=2.8, label="Policy minus no-maint baseline"),
        Line2D([0], [0], color=GRAY, linewidth=2.1, linestyle="--", label="Zero impact"),
        Line2D([0], [0], color=RED, marker="^", linestyle="None", markersize=9, markeredgecolor=DARK, label="Maintenance point"),
    ]
    legend = fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=3,
        frameon=False,
        fontsize=LEGEND_FONT,
        handlelength=2.8,
        columnspacing=1.5,
    )
    for text in legend.get_texts():
        text.set_color(DARK)
    fig.subplots_adjust(left=0.055, right=0.99, top=0.975, bottom=0.12, hspace=0.34, wspace=0.27)
    _save(fig, f"dashboard_impact_{case_tag.lower().replace(' ', '_')}")
    plt.close(fig)


def _impact_values(frame: pd.DataFrame, policy_col: str, baseline_col: str, *, cumulative: bool = False) -> np.ndarray:
    impact = frame[policy_col].astype(float).to_numpy() - frame[baseline_col].astype(float).to_numpy()
    if cumulative:
        impact = np.cumsum(impact)
    return impact


def _normalize_impact(values: np.ndarray) -> tuple[np.ndarray, float]:
    scale = float(np.nanmax(np.abs(values))) if len(values) else 0.0
    if not np.isfinite(scale) or scale <= 1e-12:
        return np.zeros_like(values, dtype=float), 0.0
    return values / scale, scale


def _plot_normalized_impact_bundle(
    frame: pd.DataFrame,
    *,
    case_tag: str,
    metrics: list[dict[str, object]],
) -> pd.DataFrame:
    df = frame.copy()
    x = df["step"].astype(int).to_numpy()
    normalized_frame = pd.DataFrame({"step": x})
    manifest_rows: list[dict[str, object]] = []

    fig, ax = plt.subplots(figsize=(15.0, 7.6))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    for metric in metrics:
        raw = _impact_values(
            df,
            str(metric["policy"]),
            str(metric["baseline"]),
            cumulative=bool(metric.get("cumulative", False)),
        )
        normalized, scale = _normalize_impact(raw)
        column = f"normalized_{metric['stem']}"
        normalized_frame[column] = normalized
        manifest_rows.append(
            {
                "case": case_tag,
                "metric": metric["label"],
                "normalized_column": column,
                "policy_column": metric["policy"],
                "baseline_column": metric["baseline"],
                "cumulative": bool(metric.get("cumulative", False)),
                "normalization": "impact / max_abs_impact_over_horizon",
                "max_abs_impact": scale,
            }
        )
        ax.plot(
            x,
            normalized,
            color=str(metric["color"]),
            linestyle=str(metric.get("linestyle", "-")),
            linewidth=float(metric.get("linewidth", 2.8)),
            label=str(metric["label"]),
            zorder=int(metric.get("zorder", 4)),
        )

    ax.plot(x, np.zeros_like(x), color=GRAY, linewidth=LINE_BASELINE, linestyle="--", label="No-maint reference", zorder=3)
    maint_mask = df["maintenance_count"].astype(float).to_numpy() > 0
    if maint_mask.any():
        ax.scatter(
            x[maint_mask],
            np.full(maint_mask.sum(), -1.08),
            marker="^",
            s=92,
            color=RED,
            edgecolor=DARK,
            linewidth=0.5,
            label="Maintenance action",
            zorder=6,
        )

    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(-1.15, 1.15)
    ax.set_xlabel("Time step", fontsize=LABEL_FONT, fontweight="bold", color=DARK, labelpad=14)
    ax.set_ylabel("Normalized impact", fontsize=LABEL_FONT, fontweight="bold", color=DARK, labelpad=14)
    ax.grid(False)
    _arrow_axes(ax, x_axis_at_zero=True)
    legend = ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=4,
        frameon=False,
        fontsize=13.5,
        handlelength=2.4,
        columnspacing=1.1,
    )
    for text in legend.get_texts():
        text.set_color(DARK)

    stem = f"normalized_impact_{case_tag}_all_metrics"
    _save(fig, stem)
    plt.close(fig)

    manifest = pd.DataFrame(manifest_rows)
    for folder in (OUT_FIG_DIR, LATEX_FIG_DIR):
        normalized_frame.to_csv(folder / f"{stem}_source.csv", index=False)
        manifest.to_csv(folder / f"{stem}_manifest.csv", index=False)
    return normalized_frame


def _select_sequential_events(frame: pd.DataFrame, *, max_events: int = 3) -> list[int]:
    x = frame["step"].astype(int).to_numpy()
    event_indices = np.flatnonzero(frame["maintenance_count"].astype(float).to_numpy() > 0)
    if len(event_indices) == 0:
        return []

    min_gap = max(4, int(round(len(x) / 10)))
    selected: list[int] = []
    for idx in event_indices:
        if not selected or int(x[idx] - x[selected[-1]]) >= min_gap:
            selected.append(int(idx))
        if len(selected) >= max_events:
            break

    if len(selected) < min(max_events, len(event_indices)):
        for idx in event_indices:
            if int(idx) not in selected:
                selected.append(int(idx))
            if len(selected) >= max_events:
                break

    return sorted(selected[:max_events])


def _plot_sequential_intervention_path(
    frame: pd.DataFrame,
    stem: str,
    y_policy: str,
    y_baseline: str,
    y_label: str,
    *,
    cumulative: bool = False,
    max_labeled_events: int = 3,
) -> None:
    df = frame.copy()
    x = df["step"].astype(int).to_numpy()
    policy = df[y_policy].astype(float).to_numpy()
    baseline = df[y_baseline].astype(float).to_numpy()
    if cumulative:
        policy = np.cumsum(policy)
        baseline = np.cumsum(baseline)

    fig, ax = plt.subplots(figsize=(14.8, 7.2))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.plot(
        x,
        baseline,
        color=GRAY,
        linewidth=LINE_BASELINE,
        linestyle="--",
        marker="D",
        markevery=max(1, len(x) // 18),
        markersize=5.0,
        markerfacecolor="white",
        markeredgewidth=1.0,
        label="No-maint baseline",
        zorder=3,
    )
    ax.plot(x, policy, color=BLUE, linewidth=LINE_POLICY, label="Post-intervention policy path", zorder=5)
    ax.fill_between(x, baseline, policy, color=LIGHT_BLUE, alpha=0.18, linewidth=0.0, zorder=2)

    maint_mask = df["maintenance_count"].astype(float).to_numpy() > 0
    if maint_mask.any():
        ax.scatter(
            x[maint_mask],
            policy[maint_mask],
            marker="^",
            s=104,
            color=RED,
            edgecolor=DARK,
            linewidth=0.55,
            label="Maintenance point",
            zorder=7,
        )

    selected = _select_sequential_events(df, max_events=max_labeled_events)
    all_values = np.concatenate([policy, baseline])
    low = float(np.nanmin(all_values))
    high = float(np.nanmax(all_values))
    span = max(high - low, 1.0)
    label_shift = 0.07 * span
    for rank, idx in enumerate(selected, start=1):
        x_i = float(x[idx])
        y0 = float(baseline[idx])
        y1 = float(policy[idx])
        if abs(y1 - y0) < 1e-12:
            y1 = y0 + 0.015 * span
        ax.annotate(
            "",
            xy=(x_i, y1),
            xytext=(x_i, y0),
            arrowprops={
                "arrowstyle": "-|>",
                "linewidth": 2.5,
                "color": RED,
                "shrinkA": 0,
                "shrinkB": 0,
            },
            zorder=8,
        )
        y_text = y1 + label_shift if y1 >= y0 else y1 - label_shift
        ax.text(
            x_i,
            y_text,
            f"{rank}",
            ha="center",
            va="center",
            fontsize=EPISODE_FONT,
            fontweight="bold",
            color=RED,
            bbox={"boxstyle": "circle,pad=0.24", "facecolor": "white", "edgecolor": RED, "linewidth": 1.4},
            zorder=9,
        )

    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(low - 0.12 * span, high + 0.18 * span)
    ax.set_xlabel("Time step", fontsize=LABEL_FONT, fontweight="bold", color=DARK, labelpad=14)
    ax.set_ylabel(y_label, fontsize=LABEL_FONT, fontweight="bold", color=DARK, labelpad=14)
    ax.yaxis.set_major_formatter(FuncFormatter(_k_formatter))
    ax.grid(False)
    _annotate_no_maint_baseline_event(ax, df, y_baseline, baseline, cumulative=cumulative)
    _arrow_axes(ax)
    legend = ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=3,
        frameon=False,
        fontsize=LEGEND_FONT,
        handlelength=2.4,
        columnspacing=1.3,
    )
    for text in legend.get_texts():
        text.set_color(DARK)

    _save(fig, stem)
    plt.close(fig)

    source = pd.DataFrame(
        {
            "step": x,
            "policy_path": policy,
            "no_maint_baseline": baseline,
            "policy_minus_no_maint_gap": policy - baseline,
            "maintenance_count": df["maintenance_count"].astype(float).to_numpy(),
            "labeled_impact_episode": 0,
        }
    )
    for rank, idx in enumerate(selected, start=1):
        source.loc[idx, "labeled_impact_episode"] = rank
    for folder in (OUT_FIG_DIR, LATEX_FIG_DIR):
        source.to_csv(folder / f"{stem}_source.csv", index=False)


def _plot_case1_action_sequence(frame: pd.DataFrame) -> None:
    df = frame.copy()
    df["action_level"] = df["dqn_pm_action"].map(_level_from_action)
    x = df["step"].to_numpy()
    y = df["action_level"].to_numpy()

    fig, ax = plt.subplots(figsize=(14.4, 6.2))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.step(x, y, where="post", color=BLUE, linewidth=LINE_ACTION, label="Our policy action level", zorder=4)
    ax.plot(x, np.zeros_like(x), color=GRAY, linestyle="--", linewidth=LINE_BASELINE, label="No-maint baseline", zorder=3)
    mask = y > 0
    ax.scatter(x[mask], y[mask], marker="^", s=108, color=RED, edgecolor=DARK, linewidth=0.7, label="Maintenance action", zorder=5)
    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(-0.2, 3.35)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_yticklabels(["None", "Minor", "General", "Perfect"], color=DARK, fontsize=TICK_FONT)
    ax.set_xlabel("Time step", fontsize=LABEL_FONT, fontweight="bold", color=DARK, labelpad=14)
    ax.set_ylabel("Action level", fontsize=LABEL_FONT, fontweight="bold", color=DARK, labelpad=14)
    ax.grid(False)
    _arrow_axes(ax)
    legend = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False, fontsize=LEGEND_FONT)
    for text in legend.get_texts():
        text.set_color(DARK)
    _save(fig, "full_curve_case1_action_sequence")
    plt.close(fig)


def _plot_case2_action_sequence(frame: pd.DataFrame) -> None:
    x = frame["step"].to_numpy()
    count = frame["maintenance_count"].astype(float).to_numpy()
    avg_level = frame["average_action_level"].astype(float).to_numpy()

    fig, ax = plt.subplots(figsize=(14.4, 6.2))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.step(x, count, where="post", color=BLUE, linewidth=LINE_ACTION, label="Maintained aircraft count", zorder=4)
    ax.plot(x, avg_level, color=ORANGE, linewidth=3.0, label="Average action level", zorder=4)
    ax.plot(x, np.zeros_like(x), color=GRAY, linestyle="--", linewidth=LINE_BASELINE, label="No-maint baseline", zorder=3)
    mask = count > 0
    ax.scatter(x[mask], count[mask], marker="^", s=108, color=RED, edgecolor=DARK, linewidth=0.7, label="Maintenance period", zorder=5)
    ax.set_xlim(x.min(), x.max())
    ax.set_ylim(-0.25, max(3.4, count.max() + 0.5))
    ax.set_xlabel("Time step", fontsize=LABEL_FONT, fontweight="bold", color=DARK, labelpad=14)
    ax.set_ylabel("Action count / level", fontsize=LABEL_FONT, fontweight="bold", color=DARK, labelpad=14)
    ax.grid(False)
    _arrow_axes(ax)
    legend = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4, frameon=False, fontsize=LEGEND_FONT)
    for text in legend.get_texts():
        text.set_color(DARK)
    _save(fig, "full_curve_case2_action_sequence")
    plt.close(fig)


def _build_case1_curve(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    df = tables["case1_rollout"].copy()
    curve = pd.DataFrame(
        {
            "step": df["step"].astype(int),
            "policy_hi_mean": df["dqn_hi_mean"].astype(float),
            "baseline_hi_mean": df["none_hi_mean"].astype(float),
            "policy_net_reward": df["dqn_net_reward_journal"].astype(float),
            "baseline_net_reward": df["none_net_reward_journal"].astype(float),
            "policy_net_reward_proxy": df["dqn_net_reward_proxy"].astype(float),
            "baseline_net_reward_proxy": df["none_net_reward_proxy"].astype(float),
            "policy_gross_profit": df["dqn_gross_profit"].astype(float),
            "baseline_gross_profit": df["none_gross_profit"].astype(float),
            "policy_pm_cost": df["dqn_pm_cost"].astype(float),
            "baseline_pm_cost": df["none_pm_cost"].astype(float),
            "policy_fail_cost": df["dqn_fail_cost"].astype(float),
            "baseline_fail_cost": df["none_fail_cost"].astype(float),
            "maintenance_count": df["dqn_maintenance_applied"].astype(int),
            "policy_action": df["dqn_pm_action"].astype(str),
        }
    )
    return curve


def _build_case2_curve(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    policy = tables["case2_rollout"].copy()
    none = tables["case2_no_maint"].copy()
    policy["action_level"] = policy["pm_action"].map(_level_from_action)

    p = (
        policy.groupby("step")
        .agg(
            policy_hi_mean=("hi_mean", "mean"),
            policy_net_reward=("net_reward_journal", "sum"),
            policy_net_reward_proxy=("net_reward_proxy", "sum"),
            policy_gross_profit=("gross_profit", "sum"),
            policy_pm_cost=("pm_cost", "sum"),
            policy_fail_cost=("fail_cost", "sum"),
            policy_logistics_cost=("logistics_cost", "sum"),
            maintenance_count=("maintenance_applied", "sum"),
            average_action_level=("action_level", "mean"),
        )
        .reset_index()
    )
    n = (
        none.groupby("step")
        .agg(
            baseline_hi_mean=("hi_mean", "mean"),
            baseline_net_reward=("net_reward_journal", "sum"),
            baseline_net_reward_proxy=("net_reward_proxy", "sum"),
            baseline_gross_profit=("gross_profit", "sum"),
            baseline_pm_cost=("pm_cost", "sum"),
            baseline_fail_cost=("fail_cost", "sum"),
            baseline_logistics_cost=("logistics_cost", "sum"),
        )
        .reset_index()
    )
    return p.merge(n, on="step", how="inner")


def main() -> None:
    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    LATEX_FIG_DIR.mkdir(parents=True, exist_ok=True)
    plc = _import_core()
    tables = plc.extract_case_rollout_tables()

    case1 = _build_case1_curve(tables)
    case2 = _build_case2_curve(tables)

    for folder in (OUT_FIG_DIR, LATEX_FIG_DIR):
        case1.to_csv(folder / "full_curve_case1_source.csv", index=False)
        case2.to_csv(folder / "full_curve_case2_source.csv", index=False)

    _plot_cross_case_comparison(
        case1,
        case2,
        stem="comparison_full_curve_hi_reward_cases",
        sequential_arrows=False,
    )
    _plot_cross_case_comparison(
        case1,
        case2,
        stem="comparison_sequential_hi_reward_cases",
        sequential_arrows=True,
    )
    _plot_full_curve_dashboard(case1, case_tag="Case 1")
    _plot_full_curve_dashboard(case2, case_tag="Case 2")

    _plot_metric_curve(case1, "full_curve_case1_hi_mean", "policy_hi_mean", "baseline_hi_mean", "Mean HI")
    _plot_metric_curve(case1, "full_curve_case1_step_net_reward", "policy_net_reward", "baseline_net_reward", "Step net reward", y_zero_axis=True)
    _plot_metric_curve(case1, "full_curve_case1_cumulative_net_reward", "policy_net_reward", "baseline_net_reward", "Cumulative net reward", cumulative=True)
    _plot_metric_curve(case1, "full_curve_case1_step_proxy_reward", "policy_net_reward_proxy", "baseline_net_reward_proxy", "Step proxy reward", y_zero_axis=True)
    _plot_metric_curve(case1, "full_curve_case1_cumulative_proxy_reward", "policy_net_reward_proxy", "baseline_net_reward_proxy", "Cumulative proxy reward", cumulative=True)
    _plot_metric_curve(case1, "full_curve_case1_gross_profit", "policy_gross_profit", "baseline_gross_profit", "Gross profit")
    _plot_metric_curve(case1, "full_curve_case1_pm_cost", "policy_pm_cost", "baseline_pm_cost", "PM cost", y_zero_axis=True)
    _plot_metric_curve(case1, "full_curve_case1_fail_cost", "policy_fail_cost", "baseline_fail_cost", "Failure cost", y_zero_axis=True)
    _plot_case1_action_sequence(tables["case1_rollout"])
    _plot_sequential_intervention_path(case1, "sequential_effect_case1_hi_path", "policy_hi_mean", "baseline_hi_mean", "Mean HI")
    _plot_sequential_intervention_path(case1, "sequential_effect_case1_cumulative_net_reward_path", "policy_net_reward", "baseline_net_reward", "Cumulative net reward", cumulative=True)

    _plot_metric_curve(case2, "full_curve_case2_hi_mean", "policy_hi_mean", "baseline_hi_mean", "Mean HI")
    _plot_metric_curve(case2, "full_curve_case2_step_net_reward", "policy_net_reward", "baseline_net_reward", "Step net reward", y_zero_axis=True)
    _plot_metric_curve(case2, "full_curve_case2_cumulative_net_reward", "policy_net_reward", "baseline_net_reward", "Cumulative net reward", cumulative=True)
    _plot_metric_curve(case2, "full_curve_case2_step_proxy_reward", "policy_net_reward_proxy", "baseline_net_reward_proxy", "Step proxy reward", y_zero_axis=True)
    _plot_metric_curve(case2, "full_curve_case2_cumulative_proxy_reward", "policy_net_reward_proxy", "baseline_net_reward_proxy", "Cumulative proxy reward", cumulative=True)
    _plot_metric_curve(case2, "full_curve_case2_gross_profit", "policy_gross_profit", "baseline_gross_profit", "Gross profit")
    _plot_metric_curve(case2, "full_curve_case2_pm_cost", "policy_pm_cost", "baseline_pm_cost", "PM cost", y_zero_axis=True)
    _plot_metric_curve(case2, "full_curve_case2_fail_cost", "policy_fail_cost", "baseline_fail_cost", "Failure cost", y_zero_axis=True)
    _plot_metric_curve(case2, "full_curve_case2_logistics_cost", "policy_logistics_cost", "baseline_logistics_cost", "Logistics cost", y_zero_axis=True)
    _plot_case2_action_sequence(case2)
    _plot_sequential_intervention_path(case2, "sequential_effect_case2_hi_path", "policy_hi_mean", "baseline_hi_mean", "Mean HI")
    _plot_sequential_intervention_path(case2, "sequential_effect_case2_cumulative_net_reward_path", "policy_net_reward", "baseline_net_reward", "Cumulative net reward", cumulative=True)

    case1_impact_metrics = [
        {"stem": "hi_mean_delta", "policy": "policy_hi_mean", "baseline": "baseline_hi_mean", "label": "Delta mean HI"},
        {"stem": "step_net_reward_delta", "policy": "policy_net_reward", "baseline": "baseline_net_reward", "label": "Delta step net reward"},
        {"stem": "cumulative_net_reward_delta", "policy": "policy_net_reward", "baseline": "baseline_net_reward", "label": "Delta cumulative net reward", "cumulative": True},
        {"stem": "step_proxy_reward_delta", "policy": "policy_net_reward_proxy", "baseline": "baseline_net_reward_proxy", "label": "Delta step proxy reward"},
        {"stem": "cumulative_proxy_reward_delta", "policy": "policy_net_reward_proxy", "baseline": "baseline_net_reward_proxy", "label": "Delta cumulative proxy reward", "cumulative": True},
        {"stem": "gross_profit_delta", "policy": "policy_gross_profit", "baseline": "baseline_gross_profit", "label": "Delta gross profit"},
        {"stem": "cumulative_gross_profit_delta", "policy": "policy_gross_profit", "baseline": "baseline_gross_profit", "label": "Delta cumulative gross profit", "cumulative": True},
        {"stem": "pm_cost_delta", "policy": "policy_pm_cost", "baseline": "baseline_pm_cost", "label": "Delta PM cost"},
        {"stem": "cumulative_pm_cost_delta", "policy": "policy_pm_cost", "baseline": "baseline_pm_cost", "label": "Delta cumulative PM cost", "cumulative": True},
        {"stem": "fail_cost_delta", "policy": "policy_fail_cost", "baseline": "baseline_fail_cost", "label": "Delta failure cost"},
        {"stem": "cumulative_fail_cost_delta", "policy": "policy_fail_cost", "baseline": "baseline_fail_cost", "label": "Delta cumulative failure cost", "cumulative": True},
    ]
    case2_impact_metrics = [
        *case1_impact_metrics,
        {"stem": "logistics_cost_delta", "policy": "policy_logistics_cost", "baseline": "baseline_logistics_cost", "label": "Delta logistics cost"},
        {"stem": "cumulative_logistics_cost_delta", "policy": "policy_logistics_cost", "baseline": "baseline_logistics_cost", "label": "Delta cumulative logistics cost", "cumulative": True},
    ]
    _make_impact_curves(case1, case_tag="case1", metrics=case1_impact_metrics)
    _make_impact_curves(case2, case_tag="case2", metrics=case2_impact_metrics)
    _plot_impact_dashboard(case1, case_tag="Case 1", metrics=case1_impact_metrics)
    _plot_impact_dashboard(case2, case_tag="Case 2", metrics=case2_impact_metrics)

    case1_normalized_metrics = [
        {"stem": "hi_mean_delta", "policy": "policy_hi_mean", "baseline": "baseline_hi_mean", "label": "HI", "color": BLUE, "linewidth": 2.9},
        {"stem": "step_net_reward_delta", "policy": "policy_net_reward", "baseline": "baseline_net_reward", "label": "Step net reward", "color": ORANGE},
        {"stem": "cumulative_net_reward_delta", "policy": "policy_net_reward", "baseline": "baseline_net_reward", "label": "Cumulative net reward", "color": ORANGE, "linestyle": "--", "linewidth": 2.6, "cumulative": True},
        {"stem": "step_proxy_reward_delta", "policy": "policy_net_reward_proxy", "baseline": "baseline_net_reward_proxy", "label": "Step proxy reward", "color": PURPLE},
        {"stem": "cumulative_proxy_reward_delta", "policy": "policy_net_reward_proxy", "baseline": "baseline_net_reward_proxy", "label": "Cumulative proxy reward", "color": PURPLE, "linestyle": "--", "linewidth": 2.6, "cumulative": True},
        {"stem": "gross_profit_delta", "policy": "policy_gross_profit", "baseline": "baseline_gross_profit", "label": "Gross profit", "color": GREEN},
        {"stem": "pm_cost_delta", "policy": "policy_pm_cost", "baseline": "baseline_pm_cost", "label": "PM cost", "color": RED},
        {"stem": "fail_cost_delta", "policy": "policy_fail_cost", "baseline": "baseline_fail_cost", "label": "Failure cost", "color": BROWN},
    ]
    case2_normalized_metrics = [
        *case1_normalized_metrics,
        {"stem": "logistics_cost_delta", "policy": "policy_logistics_cost", "baseline": "baseline_logistics_cost", "label": "Logistics cost", "color": TEAL},
    ]
    _plot_normalized_impact_bundle(case1, case_tag="case1", metrics=case1_normalized_metrics)
    _plot_normalized_impact_bundle(case2, case_tag="case2", metrics=case2_normalized_metrics)

    print("Generated full-curve maintenance-effect figures.")
    print("Case 1 rows:", len(case1), "Case 2 rows:", len(case2))


if __name__ == "__main__":
    main()
