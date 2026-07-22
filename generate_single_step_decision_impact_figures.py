from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch


CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
OUT_FIG_DIR = PROJECT_ROOT / "blue_corrected_results_20260617" / "figures_ipynb"
LATEX_FIG_DIR = PROJECT_ROOT / "Latex" / "figures_ipynb"

DARK = "#172033"
BLUE = "#0B587C"
SKY = "#9ED8F5"
ORANGE = "#F97316"
RED = "#C7364A"
GREEN = "#188A63"
GRAY = "#6B7280"


def _import_core():
    sys.path.insert(0, str(CODE_DIR))
    import predictive_loop_core as plc  # noqa: WPS433

    return plc


def _short_component(action: str) -> str:
    if "_" in str(action):
        return str(action).split("_")[-1]
    return str(action)


def _short_action(action: str) -> str:
    text = str(action)
    if text == "False":
        return "No maintenance"
    if "minor" in text.lower():
        level = "Minor"
    elif "general" in text.lower():
        level = "General"
    elif "perfect" in text.lower() or "major" in text.lower():
        level = "Perfect"
    else:
        level = "Maintenance"
    return f"{level} {_short_component(text)}"


def _build_case1_frame(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    df = tables["case1_rollout"].copy()
    rows: list[dict[str, object]] = []
    maint = df[df["dqn_maintenance_applied"] > 0].head(3).copy()
    for _, row in maint.iterrows():
        action = str(row["dqn_pm_action"])
        rows.append(
            {
                "case": "Case 1",
                "decision_unit": _short_component(action),
                "step": int(row["step"]),
                "action": _short_action(action),
                "policy_hi": float(row["dqn_hi_mean"]),
                "counterfactual_hi": float(row["none_hi_mean"]),
                "delta_hi": float(row["dqn_hi_mean"] - row["none_hi_mean"]),
                "policy_net_reward": float(row["dqn_net_reward_journal"]),
                "counterfactual_net_reward": float(row["none_net_reward_journal"]),
                "delta_net_reward": float(row["dqn_net_reward_journal"] - row["none_net_reward_journal"]),
                "policy_gross_profit": float(row["dqn_gross_profit"]),
                "counterfactual_gross_profit": float(row["none_gross_profit"]),
                "delta_gross_profit": float(row["dqn_gross_profit"] - row["none_gross_profit"]),
                "pm_cost": float(row["dqn_pm_cost"]),
                "fail_cost": float(row["dqn_fail_cost"]),
                "policy_logistics_cost": np.nan,
                "counterfactual_logistics_cost": np.nan,
                "delta_logistics_cost": np.nan,
                "source_note": "embedded Case 1 historical rollout table; matched same-step no-maintenance counterfactual columns",
            }
        )
    return pd.DataFrame(rows)


def _build_case2_frame(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    policy = tables["case2_rollout"].copy()
    none = tables["case2_no_maint"].copy()
    step = int(policy.loc[policy["maintenance_applied"] > 0, "step"].min())
    policy_step = policy[(policy["step"] == step) & (policy["maintenance_applied"] > 0)].copy()
    none_step = none[none["step"] == step].copy()
    merged = policy_step.merge(none_step, on=["step", "aircraft_id"], suffixes=("_policy", "_none"))
    rows: list[dict[str, object]] = []
    for _, row in merged.iterrows():
        action = str(row["pm_action_policy"])
        rows.append(
            {
                "case": "Case 2",
                "decision_unit": str(row["aircraft_id"]).replace("_", " "),
                "step": int(row["step"]),
                "action": _short_action(action),
                "policy_hi": float(row["hi_mean_policy"]),
                "counterfactual_hi": float(row["hi_mean_none"]),
                "delta_hi": float(row["hi_mean_policy"] - row["hi_mean_none"]),
                "policy_net_reward": float(row["net_reward_journal_policy"]),
                "counterfactual_net_reward": float(row["net_reward_journal_none"]),
                "delta_net_reward": float(row["net_reward_journal_policy"] - row["net_reward_journal_none"]),
                "policy_gross_profit": float(row["gross_profit_policy"]),
                "counterfactual_gross_profit": float(row["gross_profit_none"]),
                "delta_gross_profit": float(row["gross_profit_policy"] - row["gross_profit_none"]),
                "pm_cost": float(row["pm_cost_policy"]),
                "fail_cost": float(row["fail_cost_policy"]),
                "policy_logistics_cost": float(row["logistics_cost_policy"]),
                "counterfactual_logistics_cost": float(row["logistics_cost_none"]),
                "delta_logistics_cost": float(row["logistics_cost_policy"] - row["logistics_cost_none"]),
                "source_note": "embedded Case 2 aircraft-level historical rollout table matched to same-step no-maintenance table",
            }
        )
    return pd.DataFrame(rows)


def _fmt_value(value: float) -> str:
    if abs(value) >= 1000:
        return f"{value / 1000:.1f}k"
    if abs(value) >= 100:
        return f"{value:.0f}"
    return f"{value:.1f}"


def _arrow_axes(ax: plt.Axes) -> None:
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis="both", colors=DARK, labelsize=12, width=0.0)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    y_base = 0 if y0 < 0 < y1 else y0
    ax.add_patch(
        FancyArrowPatch(
            (x0, y_base),
            (x1, y_base),
            arrowstyle="-|>",
            mutation_scale=18,
            linewidth=1.7,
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
            linewidth=1.7,
            color=DARK,
            clip_on=False,
        )
    )


def _plot_impact(frame: pd.DataFrame, case: str, stem: str, include_logistics: bool) -> None:
    metrics = [
        ("delta_hi_scaled", r"$\Delta$HI $\times 10^4$", GREEN),
        ("delta_gross_profit", r"$\Delta$gross profit", SKY),
        ("pm_cost", "PM cost", ORANGE),
        ("delta_net_reward", r"$\Delta$net reward", BLUE),
    ]
    if include_logistics:
        metrics.insert(3, ("delta_logistics_cost", r"$\Delta$logistics cost", GRAY))

    plot_df = frame.copy()
    plot_df["delta_hi_scaled"] = plot_df["delta_hi"] * 10000.0
    labels = [
        f"{r.decision_unit}\nstep {int(r.step)}\n{r.action}"
        for r in plot_df.itertuples(index=False)
    ]

    fig, ax = plt.subplots(figsize=(15.2, 7.8))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    x = np.arange(len(plot_df))
    width = 0.14 if include_logistics else 0.17
    offsets = (np.arange(len(metrics)) - (len(metrics) - 1) / 2) * width

    all_values: list[float] = []
    for metric_idx, (column, label, color) in enumerate(metrics):
        values = plot_df[column].astype(float).to_numpy()
        all_values.extend(values.tolist())
        bars = ax.bar(
            x + offsets[metric_idx],
            values,
            width=width * 0.9,
            color=color,
            edgecolor=DARK,
            linewidth=0.7,
            label=label,
            zorder=3,
        )
        for bar, value in zip(bars, values):
            va = "bottom" if value >= 0 else "top"
            pad = 22 if value >= 0 else -22
            ax.annotate(
                _fmt_value(value),
                xy=(bar.get_x() + bar.get_width() / 2, value),
                xytext=(0, pad),
                textcoords="offset points",
                ha="center",
                va=va,
                fontsize=9.5,
                color=DARK,
                rotation=0,
            )

    low = min(all_values + [0.0])
    high = max(all_values + [0.0])
    span = max(high - low, 1.0)
    ax.set_ylim(low - 0.22 * span, high + 0.26 * span)
    ax.set_xlim(-0.65, len(plot_df) - 0.35)
    ax.axhline(0, color=DARK, linewidth=1.1, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11.5, color=DARK)
    ax.set_ylabel(r"Ledger units and $\Delta$HI $\times 10^4$", fontsize=17, fontweight="bold", color=DARK)
    ax.set_xlabel("Decision unit and selected one-step action", fontsize=17, fontweight="bold", color=DARK, labelpad=14)
    ax.grid(False)
    _arrow_axes(ax)
    legend = ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        ncol=len(metrics),
        frameon=False,
        fontsize=11.5,
        handlelength=1.8,
        columnspacing=1.4,
    )
    for text in legend.get_texts():
        text.set_color(DARK)

    for suffix in ("png", "pdf"):
        out = OUT_FIG_DIR / f"{stem}.{suffix}"
        fig.savefig(out, dpi=300, bbox_inches="tight")
        fig.savefig(LATEX_FIG_DIR / f"{stem}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    LATEX_FIG_DIR.mkdir(parents=True, exist_ok=True)
    plc = _import_core()
    tables = plc.extract_case_rollout_tables()

    case1 = _build_case1_frame(tables)
    case2 = _build_case2_frame(tables)
    case1.to_csv(OUT_FIG_DIR / "single_step_decision_impact_case1.csv", index=False)
    case2.to_csv(OUT_FIG_DIR / "single_step_decision_impact_case2.csv", index=False)
    case1.to_csv(LATEX_FIG_DIR / "single_step_decision_impact_case1.csv", index=False)
    case2.to_csv(LATEX_FIG_DIR / "single_step_decision_impact_case2.csv", index=False)

    _plot_impact(case1, "Case 1", "single_step_decision_impact_case1", include_logistics=False)
    _plot_impact(case2, "Case 2", "single_step_decision_impact_case2", include_logistics=True)

    print("Generated single-step decision impact figures and CSV files.")
    print(case1.to_string(index=False))
    print(case2.to_string(index=False))


if __name__ == "__main__":
    main()
