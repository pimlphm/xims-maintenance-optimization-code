from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import re
from typing import Any, Iterable

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

import predictive_loop_core as core


CODE_DIR = core.CODE_DIR
OUTPUT_ROOT = core.OUTPUT_ROOT


@dataclass(frozen=True)
class GovernanceProfile:
    name: str
    w_profit: float
    w_fail: float
    w_maint: float
    w_hi: float
    source_label: str
    notes: str


def compute_empirical_nash_gap(
    current_utilities: Iterable[float],
    best_response_utilities: Iterable[float],
) -> float:
    """
    epsilon_Nash = max_i (BR_i - current_i)
    """
    current = np.asarray(list(current_utilities), dtype=float)
    best = np.asarray(list(best_response_utilities), dtype=float)
    if current.shape != best.shape:
        raise ValueError("current_utilities and best_response_utilities must have the same shape.")
    if current.size == 0:
        return 0.0
    return float(np.max(np.maximum(best - current, 0.0)))


def compute_one_step_deviation_gain(
    q_values: Any,
    selected_actions: Any,
    valid_action_masks: Any,
    agent_id: Any,
) -> float:
    """
    Estimate local unilateral gain from changing one agent's action
    while keeping other agents fixed.
    """
    if isinstance(q_values, dict):
        q_row = np.asarray(q_values[agent_id], dtype=float)
    else:
        q_arr = np.asarray(q_values, dtype=float)
        q_row = q_arr[int(agent_id)]

    if isinstance(selected_actions, dict):
        selected = int(selected_actions[agent_id])
    else:
        selected_arr = np.asarray(selected_actions)
        selected = int(selected_arr[int(agent_id)])

    if isinstance(valid_action_masks, dict):
        mask_raw = valid_action_masks[agent_id]
    else:
        mask_raw = np.asarray(valid_action_masks)[int(agent_id)]

    mask_arr = np.asarray(mask_raw)
    if mask_arr.dtype == bool:
        valid_idx = np.flatnonzero(mask_arr)
    else:
        valid_idx = np.flatnonzero(mask_arr.astype(bool))
        if valid_idx.size == 0 and mask_arr.ndim == 1:
            valid_idx = mask_arr.astype(int)

    if valid_idx.size == 0:
        return 0.0

    selected_value = float(q_row[selected])
    best_valid_value = float(np.max(q_row[valid_idx]))
    return max(0.0, best_valid_value - selected_value)


def compute_nash_stability_rate(agent_gains: Iterable[float], tolerance: float) -> float:
    """
    Fraction of agents whose unilateral gain is below tolerance.
    """
    gains = np.asarray(list(agent_gains), dtype=float)
    if gains.size == 0:
        return 1.0
    return float(np.mean(gains <= float(tolerance)))


def _player_from_action_label(action_label: Any) -> str:
    text = str(action_label)
    if text in {"False", "0", "None", "nan"}:
        return "system_hold"
    if "_" in text:
        return text.rsplit("_", 1)[-1].strip().lower()
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "unknown_unit"


def _governance_table() -> pd.DataFrame:
    return pd.read_csv(CODE_DIR / "table_governance_sensitivity.csv")


def governance_profiles_for_case(case_label: str) -> list[GovernanceProfile]:
    gov = _governance_table()
    rows = gov.loc[(gov["case"] == case_label) & (gov["status"] == "historical_notebook_output")].copy()
    phase_map = {str(row["phase"]).strip().lower(): row for _, row in rows.iterrows()}

    planned_balanced = gov.loc[
        (gov["case"] == case_label) & (gov["profile"] == "balanced") & (gov["status"] == "planned_only")
    ]
    if not planned_balanced.empty:
        balanced_weights = planned_balanced.iloc[0]
        baseline = GovernanceProfile(
            name="baseline",
            w_profit=float(balanced_weights["w_profit"]),
            w_fail=float(balanced_weights["w_fail"]),
            w_maint=float(balanced_weights["w_maint"]),
            w_hi=float(balanced_weights["w_hi"]),
            source_label="planned_balanced_profile",
            notes="Balanced governance weights exported as planned-only metadata.",
        )
    else:
        baseline = GovernanceProfile(
            name="baseline",
            w_profit=1.0,
            w_fail=1.0,
            w_maint=1.0,
            w_hi=1.0,
            source_label="constructed_balanced_default",
            notes="Balanced default used because no case-specific balanced row was exported.",
        )

    disruption = gov.loc[
        (gov["case"] == case_label) & (gov["profile"] == "conservative") & (gov["status"] == "planned_only")
    ]
    if not disruption.empty:
        disruption_row = disruption.iloc[0]
        disruption_profile = GovernanceProfile(
            name="disruption-mode",
            w_profit=float(disruption_row["w_profit"]),
            w_fail=float(disruption_row["w_fail"]),
            w_maint=float(disruption_row["w_maint"]),
            w_hi=float(disruption_row["w_hi"]),
            source_label="planned_conservative_profile",
            notes="Conservative stress profile reused as disruption-mode governance.",
        )
    else:
        disruption_profile = GovernanceProfile(
            name="disruption-mode",
            w_profit=0.85,
            w_fail=1.50,
            w_maint=1.10,
            w_hi=1.20,
            source_label="constructed_conservative_stress",
            notes="Constructed conservative stress profile for disruption-mode audit.",
        )

    def _phase_profile(phase_name: str, public_name: str) -> GovernanceProfile:
        row = phase_map.get(phase_name.lower())
        if row is None:
            raise KeyError(f"Missing governance phase '{phase_name}' for {case_label}.")
        return GovernanceProfile(
            name=public_name,
            w_profit=float(row["w_profit"]),
            w_fail=float(row["w_fail"]),
            w_maint=float(row["w_maint"]),
            w_hi=float(row["w_hi"]),
            source_label=f"historical_phase_{phase_name.lower()}",
            notes=f"Weights exported from the historical notebook's {phase_name} phase.",
        )

    return [
        baseline,
        _phase_profile("Profit", "availability-first"),
        _phase_profile("Cost", "cost-saving"),
        _phase_profile("Safety", "safety-first"),
        disruption_profile,
    ]


def _residual_penalty(
    gross_profit: float,
    pm_cost: float,
    fail_cost: float,
    proxy_utility: float,
    fixed_extra_costs: float = 0.0,
) -> float:
    value = float(gross_profit) - float(pm_cost) - float(fail_cost) - float(fixed_extra_costs) - float(proxy_utility)
    return max(0.0, value)


def _reweighted_utility(
    gross_profit: float,
    pm_cost: float,
    fail_cost: float,
    residual_penalty: float,
    weights: GovernanceProfile,
    fixed_extra_costs: float = 0.0,
) -> float:
    return (
        weights.w_profit * float(gross_profit)
        - float(fixed_extra_costs)
        - weights.w_maint * float(pm_cost)
        - weights.w_fail * float(fail_cost)
        - weights.w_hi * float(residual_penalty)
    )


def _case1_base_table() -> pd.DataFrame:
    rollout = core.extract_case_rollout_tables()["case1_rollout"].copy()
    rollout["case"] = "Case 1"
    rollout["agent_id"] = rollout["dqn_pm_action"].apply(_player_from_action_label)
    rollout["current_action"] = rollout["dqn_pm_action"].astype(str)
    rollout["best_response_action_candidate"] = "False"
    rollout["current_proxy_utility"] = rollout["dqn_net_reward_proxy"].astype(float)
    rollout["candidate_proxy_utility"] = rollout["none_net_reward_proxy"].astype(float)
    rollout["current_gross_profit"] = rollout["dqn_gross_profit"].astype(float)
    rollout["candidate_gross_profit"] = rollout["none_gross_profit"].astype(float)
    rollout["current_pm_cost"] = rollout["dqn_pm_cost"].astype(float)
    rollout["candidate_pm_cost"] = rollout["none_pm_cost"].astype(float)
    rollout["current_fail_cost"] = rollout["dqn_fail_cost"].astype(float)
    rollout["candidate_fail_cost"] = rollout["none_fail_cost"].astype(float)
    rollout["current_logistics_cost"] = 0.0
    rollout["candidate_logistics_cost"] = 0.0
    rollout["current_hi_mean"] = rollout["dqn_hi_mean"].astype(float)
    rollout["candidate_hi_mean"] = rollout["none_hi_mean"].astype(float)
    rollout["current_maintenance_applied"] = rollout["dqn_maintenance_applied"].astype(int)
    rollout["candidate_maintenance_applied"] = 0
    rollout["mask_status"] = "observed_current_plus_observed_no_maintenance"
    rollout["audit_scope"] = (
        "Case 1 historical export identifies the acted-on unit via the action label; "
        "the unilateral deviation proxy therefore audits the active maintenance-unit decision."
    )
    return rollout


def _case2_base_table() -> pd.DataFrame:
    current = core.extract_case_rollout_tables()["case2_rollout"].copy()
    baseline = core.extract_case_rollout_tables()["case2_no_maint"].copy()

    merged = current.merge(
        baseline,
        on=["step", "aircraft_id"],
        suffixes=("_current", "_candidate"),
        how="inner",
        validate="one_to_one",
    )
    merged["case"] = "Case 2"
    merged["agent_id"] = merged["aircraft_id"].astype(str)
    merged["current_action"] = merged["pm_action_current"].astype(str)
    merged["best_response_action_candidate"] = merged["pm_action_candidate"].astype(str)
    merged["current_proxy_utility"] = merged["net_reward_proxy_current"].astype(float)
    merged["candidate_proxy_utility"] = merged["net_reward_proxy_candidate"].astype(float)
    merged["current_gross_profit"] = merged["gross_profit_current"].astype(float)
    merged["candidate_gross_profit"] = merged["gross_profit_candidate"].astype(float)
    merged["current_pm_cost"] = merged["pm_cost_current"].astype(float)
    merged["candidate_pm_cost"] = merged["pm_cost_candidate"].astype(float)
    merged["current_fail_cost"] = merged["fail_cost_current"].astype(float)
    merged["candidate_fail_cost"] = merged["fail_cost_candidate"].astype(float)
    merged["current_logistics_cost"] = merged["logistics_cost_current"].astype(float)
    merged["candidate_logistics_cost"] = merged["logistics_cost_candidate"].astype(float)
    merged["current_hi_mean"] = merged["hi_mean_current"].astype(float)
    merged["candidate_hi_mean"] = merged["hi_mean_candidate"].astype(float)
    merged["current_maintenance_applied"] = merged["maintenance_applied_current"].astype(int)
    merged["candidate_maintenance_applied"] = merged["maintenance_applied_candidate"].astype(int)
    merged["mask_status"] = "observed_current_plus_observed_no_maintenance"
    merged["audit_scope"] = (
        "Case 2 historical export is aircraft-level, so the local unilateral deviation proxy is evaluated per aircraft per step."
    )
    return merged


def base_table_for_case(case_label: str) -> pd.DataFrame:
    if case_label == "Case 1":
        return _case1_base_table()
    if case_label == "Case 2":
        return _case2_base_table()
    raise ValueError(f"Unsupported case label: {case_label}")


def run_local_no_maintenance_nash_audit(case_label: str) -> pd.DataFrame:
    base = base_table_for_case(case_label)
    profiles = governance_profiles_for_case(case_label)
    fixed_group_load = base.groupby("step")["current_maintenance_applied"].sum().to_dict()

    results: list[dict[str, Any]] = []
    for profile in profiles:
        for _, row in base.iterrows():
            current_extra = float(row.get("current_logistics_cost", 0.0))
            candidate_extra = float(row.get("candidate_logistics_cost", 0.0))

            current_residual = _residual_penalty(
                gross_profit=row["current_gross_profit"],
                pm_cost=row["current_pm_cost"],
                fail_cost=row["current_fail_cost"],
                proxy_utility=row["current_proxy_utility"],
                fixed_extra_costs=current_extra,
            )
            candidate_residual = _residual_penalty(
                gross_profit=row["candidate_gross_profit"],
                pm_cost=row["candidate_pm_cost"],
                fail_cost=row["candidate_fail_cost"],
                proxy_utility=row["candidate_proxy_utility"],
                fixed_extra_costs=candidate_extra,
            )

            current_utility = _reweighted_utility(
                gross_profit=row["current_gross_profit"],
                pm_cost=row["current_pm_cost"],
                fail_cost=row["current_fail_cost"],
                residual_penalty=current_residual,
                weights=profile,
                fixed_extra_costs=current_extra,
            )
            candidate_utility = _reweighted_utility(
                gross_profit=row["candidate_gross_profit"],
                pm_cost=row["candidate_pm_cost"],
                fail_cost=row["candidate_fail_cost"],
                residual_penalty=candidate_residual,
                weights=profile,
                fixed_extra_costs=candidate_extra,
            )

            nash_gap = max(0.0, candidate_utility - current_utility)
            best_utility = max(current_utility, candidate_utility)
            best_action = row["best_response_action_candidate"] if candidate_utility > current_utility else row["current_action"]
            current_load = int(fixed_group_load.get(int(row["step"]), 0))
            deviation_load = current_load - int(row["current_maintenance_applied"]) + int(row["candidate_maintenance_applied"])
            failure_risk_change = (1.0 - float(row["candidate_hi_mean"])) - (1.0 - float(row["current_hi_mean"]))

            results.append(
                {
                    "agent_id": row["agent_id"],
                    "case": case_label,
                    "governance_profile": profile.name,
                    "profile_source_label": profile.source_label,
                    "profile_notes": profile.notes,
                    "step": int(row["step"]),
                    "current_utility": current_utility,
                    "best_response_utility": best_utility,
                    "candidate_deviation_utility": candidate_utility,
                    "nash_gap": nash_gap,
                    "relative_nash_gap": nash_gap / max(abs(current_utility), 1e-6),
                    "current_action": row["current_action"],
                    "best_response_action": best_action,
                    "candidate_action": row["best_response_action_candidate"],
                    "hi_value": float(row["current_hi_mean"]),
                    "candidate_hi_value": float(row["candidate_hi_mean"]),
                    "mask_status": row["mask_status"],
                    "resource_conflict_change": deviation_load - current_load,
                    "failure_risk_change": failure_risk_change,
                    "deviation_failure_risk": max(failure_risk_change, 0.0),
                    "deviation_resource_violation_count": 0,
                    "deviation_ledger_shift": candidate_utility - current_utility,
                    "current_resource_load": current_load,
                    "candidate_resource_load": deviation_load,
                    "current_maintenance_applied": int(row["current_maintenance_applied"]),
                    "candidate_maintenance_applied": int(row["candidate_maintenance_applied"]),
                    "current_proxy_utility": float(row["current_proxy_utility"]),
                    "candidate_proxy_utility": float(row["candidate_proxy_utility"]),
                    "current_gross_profit": float(row["current_gross_profit"]),
                    "candidate_gross_profit": float(row["candidate_gross_profit"]),
                    "current_pm_cost": float(row["current_pm_cost"]),
                    "candidate_pm_cost": float(row["candidate_pm_cost"]),
                    "current_fail_cost": float(row["current_fail_cost"]),
                    "candidate_fail_cost": float(row["candidate_fail_cost"]),
                    "current_logistics_cost": current_extra,
                    "candidate_logistics_cost": candidate_extra,
                    "current_residual_penalty": current_residual,
                    "candidate_residual_penalty": candidate_residual,
                    "w_profit": profile.w_profit,
                    "w_fail": profile.w_fail,
                    "w_maint": profile.w_maint,
                    "w_hi": profile.w_hi,
                    "local_proxy_scope": "observed_current_action_vs_observed_no_maintenance_only",
                    "audit_scope": row["audit_scope"],
                }
            )

    df = pd.DataFrame(results)
    for profile_name, idx in df.groupby("governance_profile").groups.items():
        subset = df.loc[idx]
        tolerance = 0.05 * float(np.median(np.abs(subset["current_gross_profit"]))) if len(subset) else 0.0
        df.loc[idx, "tolerance"] = tolerance
        df.loc[idx, "nash_stability_rate"] = compute_nash_stability_rate(subset["nash_gap"], tolerance)
        df.loc[idx, "mean_nash_gap"] = float(subset["nash_gap"].mean())
        df.loc[idx, "max_nash_gap"] = float(subset["nash_gap"].max())
        df.loc[idx, "epsilon_nash"] = compute_empirical_nash_gap(subset["current_utility"], subset["best_response_utility"])
    return df


def aggregate_case_summary(results_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for profile_name, subset in results_df.groupby("governance_profile", sort=False):
        tol = float(subset["tolerance"].iloc[0]) if "tolerance" in subset else 0.0
        unstable_row = subset.sort_values("nash_gap", ascending=False).iloc[0]
        profitable = subset.loc[subset["nash_gap"] > 0.0]
        common_action = (
            profitable["candidate_action"].mode().iloc[0]
            if not profitable.empty
            else unstable_row["candidate_action"]
        )
        rows.append(
            {
                "case": subset["case"].iloc[0],
                "governance_profile": profile_name,
                "profile_source_label": subset["profile_source_label"].iloc[0],
                "mean_nash_gap": float(subset["nash_gap"].mean()),
                "max_nash_gap": float(subset["nash_gap"].max()),
                "epsilon_nash": compute_empirical_nash_gap(subset["current_utility"], subset["best_response_utility"]),
                "tolerance": tol,
                "nash_stability_rate": compute_nash_stability_rate(subset["nash_gap"], tol),
                "profitable_deviation_rate": float(np.mean(subset["nash_gap"] > 0.0)),
                "mean_failure_risk_change": float(subset["failure_risk_change"].mean()),
                "positive_failure_risk_rate": float(np.mean(subset["failure_risk_change"] > 0.0)),
                "mean_resource_conflict_change": float(subset["resource_conflict_change"].mean()),
                "most_unstable_agent": str(unstable_row["agent_id"]),
                "most_unstable_step": int(unstable_row["step"]),
                "most_unstable_gap": float(unstable_row["nash_gap"]),
                "most_common_profitable_deviation": str(common_action),
                "observation_count": int(len(subset)),
            }
        )
    return pd.DataFrame(rows)


def _format_thousands(value: float, _: int | None = None) -> str:
    magnitude = abs(value)
    if magnitude >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"
    if magnitude >= 1_000:
        return f"{value / 1_000:.1f}k"
    return f"{value:.0f}"


def plot_case_summary(summary_df: pd.DataFrame, output_path: Path, case_label: str) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Cambria", "DejaVu Serif"],
            "font.size": 11,
            "axes.titlesize": 16,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
        }
    )

    order = ["baseline", "availability-first", "cost-saving", "safety-first", "disruption-mode"]
    plot_df = summary_df.set_index("governance_profile").reindex(order).reset_index()
    x = np.arange(len(plot_df))
    width = 0.35

    fig, ax1 = plt.subplots(figsize=(12, 6.5))
    ax2 = ax1.twinx()

    bars1 = ax1.bar(x - width / 2, plot_df["mean_nash_gap"], width=width, color="#1f7a72", label="Mean Nash gap")
    bars2 = ax1.bar(x + width / 2, plot_df["max_nash_gap"], width=width, color="#c7d3e0", edgecolor="#3d556b", label="Max Nash gap")
    ax2.plot(x, plot_df["nash_stability_rate"], color="#b91c1c", marker="o", linewidth=2.0, label="Stability rate")

    ax1.set_title(f"{case_label}: empirical epsilon-Nash stability audit", pad=12)
    ax1.set_ylabel("Utility gap")
    ax2.set_ylabel("Stability rate")
    ax1.set_xticks(x)
    ax1.set_xticklabels(plot_df["governance_profile"], rotation=20, ha="right")
    ax1.yaxis.set_major_formatter(FuncFormatter(_format_thousands))
    ax2.set_ylim(0.0, 1.05)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    ax1.set_axisbelow(True)

    for bars in (bars1, bars2):
        for bar in bars:
            height = float(bar.get_height())
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                height + max(abs(height) * 0.03, 1.0),
                _format_thousands(height),
                ha="center",
                va="bottom",
                fontsize=8,
            )

    for idx, rate in enumerate(plot_df["nash_stability_rate"]):
        ax2.text(x[idx], float(rate) + 0.03, f"{float(rate):.2f}", ha="center", color="#991b1b", fontsize=8)

    fig.text(
        0.5,
        0.01,
        "Local one-step deviation proxy: observed joint action versus observed no-maintenance counterfactual under the same exported ledger frame.",
        ha="center",
        fontsize=9,
        color="#475569",
    )
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=False)
    fig.tight_layout(rect=[0.02, 0.05, 0.98, 0.98])
    fig.savefig(output_path, dpi=240, bbox_inches="tight")
    plt.close(fig)


def _normalize_metric(values: Iterable[float], lower_is_better: bool) -> np.ndarray:
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return arr
    finite = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if np.allclose(finite.max(), finite.min()):
        return np.ones_like(finite)
    if lower_is_better:
        return (finite.max() - finite) / (finite.max() - finite.min())
    return (finite - finite.min()) / (finite.max() - finite.min())


def plot_governance_matrix(summary_df: pd.DataFrame, output_path: Path, case_label: str) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Cambria", "DejaVu Serif"],
            "font.size": 11,
            "axes.titlesize": 16,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 11,
        }
    )

    order = ["baseline", "availability-first", "cost-saving", "safety-first", "disruption-mode"]
    plot_df = summary_df.set_index("governance_profile").reindex(order).reset_index()

    mean_gap_score = _normalize_metric(plot_df["mean_nash_gap"], lower_is_better=True)
    max_gap_score = _normalize_metric(plot_df["max_nash_gap"], lower_is_better=True)
    stability_score = _normalize_metric(plot_df["nash_stability_rate"], lower_is_better=False)
    incentive_score = _normalize_metric(plot_df["profitable_deviation_rate"], lower_is_better=True)
    safety_score = _normalize_metric(plot_df["positive_failure_risk_rate"], lower_is_better=True)
    robustness_score = np.mean(
        np.vstack([mean_gap_score, max_gap_score, stability_score, incentive_score, safety_score]),
        axis=0,
    )

    matrix = np.column_stack(
        [
            mean_gap_score,
            max_gap_score,
            stability_score,
            incentive_score,
            safety_score,
            robustness_score,
        ]
    )
    labels = [
        "Mean gap",
        "Worst gap",
        "Stability",
        "Deviation\nsuppression",
        "Safety\nretention",
        "Robustness",
    ]

    fig, ax = plt.subplots(figsize=(12.5, 5.8))
    image = ax.imshow(matrix, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=1.0)
    ax.set_title(f"{case_label}: Nash stability governance comparison", pad=14)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticks(np.arange(len(plot_df)))
    ax.set_yticklabels(plot_df["governance_profile"])

    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = float(matrix[row, col])
            text_color = "#f8fafc" if value >= 0.55 else "#172554"
            ax.text(
                col,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=10,
                fontweight="semibold",
            )

    for spine in ax.spines.values():
        spine.set_linewidth(1.1)
        spine.set_color("#1f2937")

    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    colorbar.set_label("Normalized score (higher is better)")

    fig.text(
        0.5,
        0.02,
        "Scores are normalized within each case. Lower Nash gaps, fewer profitable deviations, and lower failure-risk escalation receive higher scores.",
        ha="center",
        fontsize=9,
        color="#475569",
    )
    fig.tight_layout(rect=[0.02, 0.06, 0.98, 0.98])
    fig.savefig(output_path, dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_deviation_heatmap(results_df: pd.DataFrame, output_path: Path, case_label: str) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Cambria", "DejaVu Serif"],
            "font.size": 11,
            "axes.titlesize": 16,
            "axes.labelsize": 12,
            "xtick.labelsize": 9,
            "ytick.labelsize": 10,
        }
    )

    hotspot_df = (
        results_df.groupby(["agent_id", "step"], as_index=False)["nash_gap"]
        .max()
        .rename(columns={"nash_gap": "worst_case_nash_gap"})
    )
    pivot = hotspot_df.pivot(index="agent_id", columns="step", values="worst_case_nash_gap").sort_index()

    fig, ax = plt.subplots(figsize=(14, 4.8))
    image = ax.imshow(pivot.values, cmap="magma", aspect="auto")
    ax.set_title(f"{case_label}: unilateral deviation hotspot map", pad=14)
    ax.set_ylabel("Agent")
    ax.set_xlabel("Step")
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index.tolist())

    steps = pivot.columns.to_numpy(dtype=int)
    tick_count = min(9, len(steps))
    tick_positions = np.linspace(0, len(steps) - 1, tick_count, dtype=int)
    ax.set_xticks(tick_positions)
    ax.set_xticklabels([str(int(steps[pos])) for pos in tick_positions])

    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
    colorbar.set_label("Worst-case Nash gap across governance profiles")

    top_hotspot = hotspot_df.sort_values("worst_case_nash_gap", ascending=False).iloc[0]
    row_lookup = {agent: idx for idx, agent in enumerate(pivot.index.tolist())}
    col_lookup = {int(step): idx for idx, step in enumerate(pivot.columns.tolist())}
    y = row_lookup[str(top_hotspot["agent_id"])]
    x = col_lookup[int(top_hotspot["step"])]
    ax.scatter(x, y, s=70, facecolors="none", edgecolors="#f8fafc", linewidths=1.5)
    if float(x) >= float(len(pivot.columns)) * 0.65:
        label_x = max(1.0, float(x) - 7.5)
        label_ha = "left"
    else:
        label_x = min(float(len(pivot.columns)) - 2.0, float(x) + 2.5)
        label_ha = "left"
    label_y = max(0.15, float(y) - 0.28)
    ax.text(
        label_x,
        label_y,
        f"peak: {top_hotspot['agent_id']} @ step {int(top_hotspot['step'])}\n"
        f"gap = {float(top_hotspot['worst_case_nash_gap']):.1f}",
        color="#f8fafc",
        fontsize=8,
        ha=label_ha,
        va="top",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "#0f172a", "alpha": 0.72, "edgecolor": "none"},
    )

    fig.text(
        0.5,
        0.02,
        "Each cell reports the largest observed local unilateral-deviation gain at that agent-step pair across the tested governance profiles.",
        ha="center",
        fontsize=9,
        color="#475569",
    )
    fig.tight_layout(rect=[0.02, 0.06, 0.98, 0.98])
    fig.savefig(output_path, dpi=240, bbox_inches="tight")
    plt.close(fig)


def write_case_methodology_docs() -> None:
    audit_md = CODE_DIR / "nash_stability_audit.md"
    audit_md.write_text(
        "\n".join(
            [
                "# NASH_STABILITY_AUDIT_FOR_PDM",
                "",
                "## Scope",
                "",
                "- This module does not solve an exact Nash equilibrium.",
                "- It performs an empirical epsilon-Nash stability audit on the exported maintenance evidence.",
                "- The implemented result is a local one-step unilateral deviation proxy.",
                "",
                "## Candidate deviation set",
                "",
                "- The strongest reproducible deviation candidate present in both cases is `no maintenance / defer maintenance`.",
                "- The current action comes from the learned governed joint policy.",
                "- The deviation action comes from the matched exported no-maintenance baseline.",
                "- Both actions are treated as shield-compatible because they are explicitly present in the historical export pipeline.",
                "",
                "## Utility construction",
                "",
                "- Case 1 utility is reconstructed from gross profit, PM cost, failure cost, and the residual HI-risk penalty implied by the proxy reward export.",
                "- Case 2 utility is reconstructed from gross profit, PM cost, failure cost, logistics cost, and the residual HI-risk penalty implied by the proxy reward export.",
                "- Governance profiles reweight the same exported ledger components without altering the underlying rollout history.",
                "",
                "## Interpretation rule",
                "",
                "- A small gap means the exported no-maintenance deviation does not substantially improve local utility.",
                "- A large gap means the current joint policy leaves a profitable local deferment incentive under that governance profile.",
                "- This should be described as `empirical epsilon-Nash stability` or `approximate Nash-stability audit`, not as an exact equilibrium computation.",
                "- A full Chinese methodology aligned with the current code is exported to `epsilon_nash_methodology_complete_zh.md`.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    formulation_tex = CODE_DIR / "nash_markov_game_formulation.tex"
    formulation_tex.write_text(
        "\n".join(
            [
                r"\subsection*{Empirical $\epsilon$-Nash Stability Audit}",
                r"We treat the governed predictive-maintenance control problem as a constrained Markov game in which each plant (Case~1) or aircraft (Case~2) is a player.",
                r"The shared state includes health-index evidence, degradation context, operational conditions, shared-resource load, and the governance vector.",
                r"Each player chooses a maintenance action from the shield-feasible action set.",
                r"Let $U_i$ denote the exported individual ledger utility proxy for player $i$ under the current governance profile.",
                r"We do not claim that the cooperative GSL-DQN or QMIX-based policy solves a Nash equilibrium exactly.",
                r"Instead, we estimate an empirical unilateral-deviation gap under the same exported feasibility frame:",
                r"\begin{equation}",
                r"\epsilon_{\mathrm{Nash}} = \max_i \left[ U_i(a_i^{\mathrm{dev}}, a_{-i}^{\star}; g) - U_i(a_i^{\star}, a_{-i}^{\star}; g) \right]_+ .",
                r"\end{equation}",
                r"Here $a_i^{\star}$ is the exported policy action, $a_{-i}^{\star}$ are the fixed actions of the other players, $g$ is the governance vector, and $[\cdot]_+ = \max(\cdot, 0)$.",
                r"In the present reproducibility package, $a_i^{\mathrm{dev}}$ is instantiated as the matched no-maintenance counterfactual, yielding a local one-step deviation proxy rather than a full best-response solver.",
            ]
        ),
        encoding="utf-8",
    )

    methodology_zh = CODE_DIR / "epsilon_nash_methodology_complete_zh.md"
    methodology_zh.write_text(
        """# 在 ϵ-Nash 条件下的预测性维护完整方法论

## 1. 方法定位

这套方法论分成两层：

1. 理论上的完整 ϵ-Nash 审计方法。
2. 与你当前代码和导出数据严格一致的可复现实装版本。

需要明确的是：

- 当前 GSL-DQN 框架是一个 **governed cooperative maintenance executor**。
- 它当前 **不是** 一个 exact Nash equilibrium solver。
- 因此论文中必须使用 `empirical epsilon-Nash stability`、`approximate Nash-stability audit`、`unilateral deviation audit` 这类保守表述。
- 只有在显式实现 Nash-Q、minimax-Q、完整 best-response 求解或其他均衡求解器时，才可以声称“求解了 Nash equilibrium”。

---

## 2. 理论上的完整 ϵ-Nash 方法

### 2.1 将预测性维护问题表述为受约束 Markov game

记系统包含 `N` 个局部决策单元，玩家集合为：

- Case 1: 工厂 / 关键装置 / 维护单元。
- Case 2: 飞机 / 飞机组。

在时间步 `t`，系统状态记为 `s_t`，由以下部分组成：

- 健康指标 `HI_t`
- 劣化趋势与剩余退化信息
- 运行工况与任务上下文
- 备件库存与补给状态
- 维修班组 / 设施 / 机位等共享资源占用
- 预算或成本使用状态
- 治理向量 `g_t`

玩家 `i` 的动作集合记为 `A_i(s_t)`，但真正允许执行的动作必须经过同一个 feasibility shield，因此有效动作集合为：

```text
Ã_i(s_t) = { a_i in A_i(s_t) : shield(s_t, a_i) = valid }
```

联合动作为：

```text
a_t = (a_1,t, a_2,t, ..., a_N,t)
```

转移由环境动力学、维护行为、退化演化和共享资源约束共同决定。

### 2.2 治理条件下的个体 ledger utility

对每个玩家 `i`，定义治理条件下的局部效用：

```text
U_i =
  operating_value_i
  - preventive_maintenance_cost_i
  - corrective_maintenance_cost_i
  - failure_cost_i
  - downtime_or_delay_cost_i
  - stockout_cost_i
  - resource_conflict_penalty_i
  - HI_risk_penalty_i
```

治理向量 `g` 的作用不是改变历史轨迹，而是重加权 ledger 中的收益与惩罚项，例如：

```text
U_i^g = w_profit^g * value_i
      - w_maint^g * pm_cost_i
      - w_fail^g * fail_cost_i
      - w_hi^g * hi_risk_penalty_i
      - other_fixed_costs_i
```

### 2.3 完整的 ϵ-Nash 条件

对固定治理条件 `g`，若联合策略 `π*` 满足：

```text
U_i(a_i*, a_-i*; g) >= U_i(a_i, a_-i*; g) - ϵ
for all i, for all a_i in Ã_i(s_t)
```

则称该联合策略在该治理条件下是 `ϵ-Nash stable`。

等价地，可以定义完整的 Nash gap：

```text
ϵ_Nash(g) =
max_i max_{a_i in Ã_i(s_t)}
[
  U_i(a_i, a_-i*; g) - U_i(a_i*, a_-i*; g)
]_+
```

其中 `[x]_+ = max(x, 0)`。

若 `ϵ_Nash(g)` 足够小，则说明在固定其他玩家不变时，任何单个玩家都无法通过单边偏离显著改善自身效用。

### 2.4 理论上的完整审计流程

完整方法应当按下面步骤执行：

1. 训练 governed cooperative policy `π*`。
2. 固定 `π*`，执行评估 rollout，导出每一步的：
   - 状态
   - HI
   - valid-action mask
   - 当前联合动作
   - 个体 utility
   - 全局 reward
   - 资源占用
   - mask reason
3. 对每个玩家 `i` 和每个时间步 `t`：
   - 固定其他玩家动作 `a_-i*`
   - 枚举或近似搜索 `Ã_i(s_t)` 中的可行动作
   - 计算所有单边偏离的 utility gain
4. 若一步偏离不足以代表完整激励，可进一步训练 constrained best-response policy：
   - 冻结其他玩家
   - 仅训练玩家 `i`
   - 使用同一个 shield 和同一个 governance-conditioned ledger
5. 计算：
   - one-step deviation gain
   - rollout best-response gain
   - empirical ϵ-Nash gap
   - mean Nash gap
   - max Nash gap
   - Nash stability rate
6. 在多种治理条件下重复：
   - baseline
   - availability-first
   - cost-saving
   - safety-first
   - disruption mode
7. 若需要跨算法比较，则必须在所有算法上导出同粒度的 step-level local-utility evidence。

---

## 3. 与你当前代码严格一致的可复现实装版本

### 3.1 为什么当前实现必须使用 local proxy

你当前可复现的导出结果并没有同时提供：

- 所有 baseline 的逐步个体效用导出
- 每个时间步每个 agent 的完整 valid-action mask
- 每个可行动作的完整反事实 rollout
- 已训练好的 constrained best-response solver

因此，当前最严格且不作弊的做法是：

- 不声称 exact equilibrium
- 不虚构不存在的动作空间审计结果
- 只在现有导出数据真正支持的范围内，构造 **local one-step unilateral deviation proxy**

### 3.2 当前实现的偏离候选集合

当前代码使用的偏离候选集合不是“所有可行动作”，而是：

```text
D_i(s_t) = { current action, matched no-maintenance action }
```

也就是说，当前可复现审计只回答下面这个问题：

```text
在其他 agent 固定不变时，
如果 agent i 在当前步把动作改成“defer / no maintenance”，
它的局部 ledger utility 会不会变得更好？
```

所以当前实现得到的是：

```text
local empirical epsilon-Nash proxy
```

而不是完整的：

```text
full-action-space Nash equilibrium audit
```

### 3.3 当前代码中的状态、玩家与作用域

#### Case 1

当前 Case 1 的历史导出并不是一个完整的“每个 plant 同时动作向量”表，而是通过动作标签识别当前作用的维护单元。因此当前代码将玩家映射为：

- `compressor`
- `separator`
- `stripper`
- `system_hold`

这意味着：

- 理论上 Case 1 可以写成多 plant / 多单元 Markov game。
- 但在当前复现实装里，审计作用域更准确地说是：
  `active maintenance-unit decision audit`

#### Case 2

Case 2 的导出是 aircraft-level，因此当前代码把玩家直接定义为：

- `Aircraft_2`
- `Aircraft_3`
- `Aircraft_4`

并且将当前 rollout 与 no-maintenance baseline 按 `(step, aircraft_id)` 精确配对。

### 3.4 当前代码中的效用重构

#### Case 1

当前代码从导出的 ledger 列中重构局部效用：

```text
current_gross_profit  = dqn_gross_profit
current_pm_cost       = dqn_pm_cost
current_fail_cost     = dqn_fail_cost
current_proxy_utility = dqn_net_reward_proxy
```

偏离候选使用 no-maintenance 导出：

```text
candidate_gross_profit  = none_gross_profit
candidate_pm_cost       = none_pm_cost
candidate_fail_cost     = none_fail_cost
candidate_proxy_utility = none_net_reward_proxy
```

然后将 proxy reward 中没有显式拆出的风险部分，作为 residual HI-risk penalty 反推：

```text
residual_penalty =
max(0, gross_profit - pm_cost - fail_cost - proxy_utility)
```

治理重加权后的效用写成：

```text
U_i^g =
  w_profit^g * gross_profit
  - w_maint^g * pm_cost
  - w_fail^g * fail_cost
  - w_hi^g * residual_penalty
```

#### Case 2

Case 2 除了 gross profit、PM cost、failure cost 外，还有 logistics cost：

```text
U_i^g =
  w_profit^g * gross_profit
  - logistics_cost
  - w_maint^g * pm_cost
  - w_fail^g * fail_cost
  - w_hi^g * residual_penalty
```

其中：

```text
residual_penalty =
max(0, gross_profit - pm_cost - fail_cost - logistics_cost - proxy_utility)
```

### 3.5 当前实现的经验 ϵ-Nash gap

对每个 `(agent, step, governance_profile)`，当前实现计算：

```text
current_utility   = U_i^g(current action, fixed others)
candidate_utility = U_i^g(no maintenance, fixed others)
```

然后定义：

```text
nash_gap_i,t^g =
max(0, candidate_utility - current_utility)
```

并令：

```text
best_response_utility = max(current_utility, candidate_utility)
best_response_action  = argmax{current, candidate}
```

于是当前代码中的 profile-level empirical epsilon-Nash gap 为：

```text
epsilon_Nash^g =
max_{i,t} nash_gap_i,t^g
```

需要强调：

- 这不是对 `Ã_i(s_t)` 全动作空间取最大。
- 这是对当前观测到的 `{current, no-maintenance}` 候选集合取最大。
- 因此它是完整 Nash gap 的 **保守下界** 或 **局部代理值**。

### 3.6 当前实现的稳定性指标

当前代码导出的核心指标包括：

- `current_utility`
- `best_response_utility`
- `candidate_deviation_utility`
- `nash_gap`
- `relative_nash_gap`
- `current_action`
- `best_response_action`
- `hi_value`
- `failure_risk_change`
- `resource_conflict_change`
- `deviation_ledger_shift`

其中：

```text
relative_nash_gap = nash_gap / max(|current_utility|, 1e-6)
```

稳定率定义为：

```text
nash_stability_rate =
mean( nash_gap <= tolerance )
```

当前代码对每个治理 profile 使用的容忍阈值是：

```text
tolerance = 0.05 * median(|current_gross_profit|)
```

这不是理论上唯一合法的阈值，而是当前实现中一个可复现、尺度稳定、便于跨 profile 比较的经验阈值。

### 3.7 当前实现如何处理 failure risk 与 resource discipline

当前代码没有把所有风险与资源冲突完全货币化到单独列中，而是做了两层处理：

1. 在效用中，通过 residual HI-risk penalty 体现一部分安全风险。
2. 在审计指标中，单独监控偏离后风险与资源纪律的变化。

其中 failure-risk 变化定义为：

```text
failure_risk_change =
(1 - HI_candidate) - (1 - HI_current)
```

若该值为正，说明偏离提高了失败风险。

资源负载变化通过同一步其他 agent 固定、仅替换当前 agent 的 maintenance flag 来估算：

```text
resource_conflict_change =
candidate_resource_load - current_resource_load
```

由于当前偏离动作是 `no maintenance`，它通常只会减少资源占用，因此：

- `deviation_resource_violation_count` 当前实现中为 `0`
- 这不表示系统绝对不存在资源竞争
- 只表示当前这个“defer / no maintenance”反事实不会新增资源违例

### 3.8 当前代码中的治理 profile

当前实现使用 5 个治理 profile：

- `baseline`
- `availability-first`
- `cost-saving`
- `safety-first`
- `disruption-mode`

其来源为：

- 历史 notebook 已导出的 phase 权重
- `table_governance_sensitivity.csv`
- 若缺少某些 balanced / conservative 行，则使用保守构造值作为 fallback

这些治理 profile 只改变 ledger reweighting，不改变原始 rollout 轨迹。

---

## 4. 当前可复现方法的完整算法流程

下面给出与你当前代码一致的完整流程：

### Step 1. 保持原始 GSL-DQN 训练结果不变

先保留原始论文主结果：

- 累积回报
- failure cost
- PM cost
- HI trajectory
- governance sensitivity

Nash-stability audit 只作为附加审计层，不回写训练过程。

### Step 2. 读取历史 rollout 导出

从 `predictive_loop_core.py` 提供的导出函数中读取：

- `case1_rollout`
- `case2_rollout`
- `case2_no_maint`
- governance sensitivity 表

### Step 3. 构造 base audit table

#### Case 1

从当前 policy 与 no-maint baseline 中抽取：

- 当前动作
- 候选 no-maint 偏离动作
- 当前与候选的 gross profit / PM cost / failure cost / proxy utility / HI

#### Case 2

将当前 rollout 与 no-maint baseline 按 `(step, aircraft_id)` 合并，构成逐步反事实配对表。

### Step 4. 在每个治理 profile 下重构 utility

对每一行都分别计算：

- `current_residual_penalty`
- `candidate_residual_penalty`
- `current_utility`
- `candidate_utility`

### Step 5. 计算局部单边偏离增益

对每个 `(agent, step, profile)` 计算：

```text
nash_gap = max(0, candidate_utility - current_utility)
```

若 `nash_gap > 0`，说明该 agent 在该步存在一个有利可图的“延后维护 / 不维护”激励。

### Step 6. 聚合得到治理层面的 ϵ-Nash 指标

对每个治理 profile 聚合：

- `mean_nash_gap`
- `max_nash_gap`
- `epsilon_nash`
- `nash_stability_rate`
- `profitable_deviation_rate`
- `positive_failure_risk_rate`
- `most_unstable_agent`
- `most_unstable_step`

### Step 7. 生成审计图与报告

当前代码输出：

- 柱线组合主图
- governance comparison matrix 热图
- unilateral deviation hotspot map
- markdown 报告
- LaTeX subsection

---

## 5. 如何在论文中表述“ϵ-Nash 条件”

推荐使用下面这类表述：

```text
The learned governed maintenance policy is further evaluated through an empirical epsilon-Nash stability audit.
Under a fixed governance-conditioned ledger and the same feasibility shield, we freeze the actions of all non-deviating agents and estimate whether a local decision unit can improve its own utility through a unilateral deviation.
```

如果你要强调当前实现是保守审计，应继续补一句：

```text
Because the present reproducibility package only exports a matched no-maintenance counterfactual rather than the full feasible action set, the reported epsilon-Nash gap should be interpreted as a local one-step deviation proxy rather than an exact equilibrium computation.
```

中文可写成：

```text
本文进一步在相同治理账本与可行性屏蔽约束下，对所学习到的联合维护策略进行经验 ϵ-Nash 稳定性审计。
具体而言，在固定其他决策单元动作不变的条件下，我们估计单个局部单元是否能够通过单边偏离改善其自身效用。
由于当前可复现实验仅导出了与当前动作配对的 no-maintenance 反事实，而非完整可行动作集合，因此本文报告的是局部一步偏离意义下的经验 ϵ-Nash 代理值，而不是精确均衡求解结果。
```

---

## 6. 什么时候可以升级为“更强的 ϵ-Nash 方法”

如果后续你要把当前 local proxy 升级成更强版本，需要补齐下面任一项：

1. 导出每个 agent 在每一步的完整 valid-action mask。
2. 对每个 agent 枚举所有 shield-feasible 动作并计算 one-step counterfactual utility。
3. 增加 `constrained_best_response_training.py`：
   - 冻结其他 agent
   - 训练单个 agent 的 constrained DQN best response
   - 比较 rollout-level gain
4. 为 DQN / QMIX / IQL / VDN / MAPPO 等 baseline 导出相同粒度的局部 utility 轨迹。

做到这些之后，才能更严格地报告：

- full-action-space one-step epsilon-Nash gap
- rollout best-response epsilon-Nash gap
- cross-algorithm Nash-stability ranking

---

## 7. 你当前代码对应的最终科学结论边界

基于你当前的数据与实现，最严格、最稳妥的结论边界是：

- 你已经完成了 **empirical epsilon-Nash stability audit**
- 但尚未完成 **exact Nash equilibrium solving**
- 你当前报告的是 **local one-step unilateral deviation proxy**
- 偏离动作当前限定为 **matched no-maintenance counterfactual**
- 该结果可以作为“战略稳定性”证据
- 不能把它写成“本方法已求得 Nash equilibrium”

如果在论文里要一句话概括，可以直接用：

```text
The proposed governed maintenance policy is not claimed to solve an exact Nash equilibrium; instead, it is audited through an empirical epsilon-Nash stability analysis based on shield-consistent unilateral no-maintenance deviations under governance-conditioned ledger utilities.
```
""".strip()
        + "\n",
        encoding="utf-8",
    )


def build_report_and_paper_subsection() -> None:
    case_paths = {
        "Case 1": CODE_DIR / "nash_stability_results_case1.csv",
        "Case 2": CODE_DIR / "nash_stability_results_case2.csv",
    }
    loaded: dict[str, pd.DataFrame] = {}
    summaries: dict[str, pd.DataFrame] = {}
    for case_label, path in case_paths.items():
        if path.exists():
            df = pd.read_csv(path)
            loaded[case_label] = df
            summaries[case_label] = aggregate_case_summary(df)

    if not loaded:
        return

    report_lines = [
        "# FINAL_NASH_STABILITY_AUDIT_REPORT",
        "",
        "## Status",
        "",
        "1. Exact Nash equilibrium solved: No.",
        "2. Empirical epsilon-Nash stability evaluated: Yes.",
        "3. Audit type: local one-step unilateral deviation proxy using the observed no-maintenance counterfactual.",
        "4. Feasibility policy: the current action and the matched no-maintenance deviation are both taken from the exported shield-compatible evidence bundle.",
        "5. Baseline-algorithm comparison status: not re-estimated from step-level exports for DQN / QMIX / IQL / VDN / MAPPO because those baseline rollouts were not exported at the same per-step local-utility granularity.",
        "",
    ]

    for case_label, summary_df in summaries.items():
        overall_max = summary_df.sort_values("max_nash_gap", ascending=False).iloc[0]
        overall_mean = summary_df["mean_nash_gap"].mean()
        overall_rate = summary_df["nash_stability_rate"].mean()
        report_lines.extend(
            [
                f"## {case_label}",
                "",
                f"- Governance profiles tested: {', '.join(summary_df['governance_profile'].tolist())}.",
                f"- Maximum Nash gap: {overall_max['max_nash_gap']:.3f} under `{overall_max['governance_profile']}`.",
                f"- Mean Nash gap across profiles: {overall_mean:.3f}.",
                f"- Mean Nash-stability rate across profiles: {overall_rate:.3f}.",
                f"- Most unstable agent: `{overall_max['most_unstable_agent']}` at step `{int(overall_max['most_unstable_step'])}`.",
                f"- Most common profitable deviation: `{overall_max['most_common_profitable_deviation']}`.",
                f"- Positive failure-risk rate under profitable deviations: {summary_df['positive_failure_risk_rate'].mean():.3f}.",
                f"- Resource-discipline result: the exported no-maintenance deviation does not create new resource violations; it typically reduces simultaneous maintenance load.",
                "",
            ]
        )

    report_lines.extend(
        [
            "## Recommended paper claim",
            "",
            "The learned governed maintenance policy is further evaluated through an empirical epsilon-Nash stability audit. By freezing the actions of all other decision units and estimating unilateral gains for a matched no-maintenance deviation under the same exported feasibility frame and governance-conditioned ledger, the audit quantifies whether local units retain incentives to deviate from the joint policy. This provides a strategic-stability perspective complementary to cumulative reward and failure-cost evaluation, while remaining explicitly distinct from an exact equilibrium solver.",
            "",
            "## Limitation",
            "",
            "- The present audit is a lower-bound local deviation test over the observed candidate set `{current action, no maintenance}`.",
            "- It is therefore a conservative strategic-stability probe, not a full best-response or Nash-Q computation.",
            "- Step-level local rollouts for benchmark baselines were not exported, so cross-algorithm Nash-stability ranking remains unresolved in this reproducibility package.",
        ]
    )
    (CODE_DIR / "FINAL_NASH_STABILITY_AUDIT_REPORT.md").write_text("\n".join(report_lines), encoding="utf-8")

    paragraph_lines = [
        r"\subsection{Empirical Nash-Stability Audit}",
        r"The proposed GSL-DQN framework is trained as a governed cooperative maintenance executor rather than as an exact equilibrium solver.",
        r"To assess whether the learned joint policy is strategically robust to unilateral local incentives, we add an empirical $\epsilon$-Nash stability audit on top of the exported rollout evidence.",
        r"For each plant-level or aircraft-level decision unit, we keep the actions of the other units fixed and evaluate a matched no-maintenance deviation under the same exported feasibility frame and governance-conditioned ledger.",
        r"This yields a local one-step deviation proxy rather than a full best-response computation, so all claims are framed conservatively as approximate strategic-stability evidence.",
    ]
    for case_label, summary_df in summaries.items():
        stable = summary_df.sort_values("nash_stability_rate", ascending=False).iloc[0]
        unstable = summary_df.sort_values("max_nash_gap", ascending=False).iloc[0]
        paragraph_lines.append(
            rf"For {case_label}, the strongest observed stability profile is \texttt{{{stable['governance_profile']}}} with a stability rate of {stable['nash_stability_rate']:.2f}, whereas the largest local deviation incentive appears under \texttt{{{unstable['governance_profile']}}} with a maximum gap of {unstable['max_nash_gap']:.2f}."
        )
    paragraph_lines.extend(
        [
            r"A small gap indicates that the exported deviation candidate does not materially improve the local ledger utility, whereas a large gap reveals residual strategic tension or maintenance deferral incentives.",
            r"This audit therefore complements aggregate reward and failure-cost reporting with an explicit strategic-stability lens, while remaining clearly distinguished from exact Nash-equilibrium computation.",
        ]
    )
    (CODE_DIR / "paper_subsection_nash_stability.tex").write_text("\n".join(paragraph_lines), encoding="utf-8")


def write_case_outputs(case_label: str, results_df: pd.DataFrame, timestamp: str) -> dict[str, Path]:
    case_slug = case_label.lower().replace(" ", "_")
    run_dir = core.ensure_dir(OUTPUT_ROOT / timestamp / "nash_stability_audit")
    summary_df = aggregate_case_summary(results_df)

    csv_name = f"nash_stability_results_{case_slug}.csv".replace("case_1", "case1").replace("case_2", "case2")
    png_name = f"fig_nash_gap_{case_slug}.png".replace("case_1", "case1").replace("case_2", "case2")
    matrix_name = f"fig_nash_governance_matrix_{case_slug}.png".replace("case_1", "case1").replace("case_2", "case2")
    heatmap_name = f"fig_nash_deviation_heatmap_{case_slug}.png".replace("case_1", "case1").replace("case_2", "case2")
    summary_name = f"nash_stability_summary_{case_slug}.csv".replace("case_1", "case1").replace("case_2", "case2")

    canonical_csv = CODE_DIR / csv_name
    canonical_png = CODE_DIR / png_name
    canonical_matrix = CODE_DIR / matrix_name
    canonical_heatmap = CODE_DIR / heatmap_name
    run_csv = run_dir / csv_name
    run_png = run_dir / png_name
    run_matrix = run_dir / matrix_name
    run_heatmap = run_dir / heatmap_name
    run_summary = run_dir / summary_name

    results_df.to_csv(canonical_csv, index=False, encoding="utf-8-sig")
    results_df.to_csv(run_csv, index=False, encoding="utf-8-sig")
    summary_df.to_csv(run_summary, index=False, encoding="utf-8-sig")
    plot_case_summary(summary_df, canonical_png, case_label)
    plot_case_summary(summary_df, run_png, case_label)
    plot_governance_matrix(summary_df, canonical_matrix, case_label)
    plot_governance_matrix(summary_df, run_matrix, case_label)
    plot_deviation_heatmap(results_df, canonical_heatmap, case_label)
    plot_deviation_heatmap(results_df, run_heatmap, case_label)

    return {
        "run_dir": run_dir,
        "canonical_csv": canonical_csv,
        "canonical_png": canonical_png,
        "canonical_matrix": canonical_matrix,
        "canonical_heatmap": canonical_heatmap,
        "run_csv": run_csv,
        "run_png": run_png,
        "run_matrix": run_matrix,
        "run_heatmap": run_heatmap,
        "run_summary": run_summary,
    }
