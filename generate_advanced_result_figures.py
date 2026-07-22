from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from textwrap import dedent

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


ROOT_DIR = Path(__file__).resolve().parent
OUTPUT_ROOT = ROOT_DIR / "outputs" / "predictive_loop"
EXTERNAL_DIR = ROOT_DIR / "external_economic_support"

CASE1_BENCHMARK = ROOT_DIR / "table_case1_benchmark.csv"
CASE2_BENCHMARK = ROOT_DIR / "table_case2_benchmark.csv"
ABLATION_TABLE = ROOT_DIR / "table_ablation.csv"
GOVERNANCE_TABLE = ROOT_DIR / "table_governance_sensitivity.csv"
CASE1_PROXY = EXTERNAL_DIR / "cost_sensitivity_case1.csv"
CASE2_PROXY = EXTERNAL_DIR / "cost_sensitivity_case2.csv"
GAP_JSON = EXTERNAL_DIR / "implementation_gap_example.json"


def now_timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def style_plots() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "figure.facecolor": "#F7F5F2",
            "axes.facecolor": "#FCFBF9",
            "axes.edgecolor": "#D8D1C7",
            "axes.labelcolor": "#222222",
            "axes.titleweight": "bold",
            "axes.titlesize": 14,
            "axes.labelsize": 11,
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "font.size": 10,
            "grid.color": "#E6E0D6",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
            "savefig.facecolor": "#F7F5F2",
            "savefig.bbox": "tight",
        }
    )


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def read_gap_json(path: Path) -> dict[str, float]:
    return json.loads(path.read_text(encoding="utf-8"))


def ensure_output_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def short_label(text: str) -> str:
    return (
        text.replace("GSL-DQN (QMIX-based)", "GSL-DQN")
        .replace("GSL-DQN (full)", "GSL-DQN")
        .replace("Independent execution proxy (DQN)", "DQN proxy")
        .replace("Scalar value proxy (Dueling DQN)", "Dueling proxy")
        .replace("Actor-critic proxy (PPO)", "PPO proxy")
        .replace("Actor-critic proxy (MAPPO)", "MAPPO proxy")
        .replace("Shared-value proxy (QMIX)", "QMIX proxy")
        .replace("Value-decomposition proxy (VDN)", "VDN proxy")
        .replace("Independent learner proxy (IQL)", "IQL proxy")
        .replace("Static governance baseline", "Static gov.")
        .replace("No-maint baseline", "No maintenance")
    )


def note(ax: plt.Axes, text: str) -> None:
    ax.text(
        0.01,
        -0.16,
        text,
        transform=ax.transAxes,
        fontsize=9,
        color="#5A5A5A",
        va="top",
    )


def save_figure(fig: plt.Figure, base_path: Path) -> list[str]:
    png_path = base_path.with_suffix(".png")
    pdf_path = base_path.with_suffix(".pdf")
    fig.savefig(png_path, dpi=260)
    fig.savefig(pdf_path)
    plt.close(fig)
    return [str(png_path), str(pdf_path)]


def normalize_size(series: pd.Series, min_size: float = 280, max_size: float = 1700) -> pd.Series:
    values = np.log1p(pd.to_numeric(series, errors="coerce").fillna(0.0))
    lo = float(values.min())
    hi = float(values.max())
    if np.isclose(lo, hi):
        return pd.Series(np.full(len(values), (min_size + max_size) / 2.0), index=series.index)
    scaled = (values - lo) / (hi - lo)
    return pd.Series(min_size + scaled * (max_size - min_size), index=series.index)


def signed_log_projection(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").fillna(0.0)
    return np.sign(values) * np.log10(np.abs(values) + 1.0)


def score_series(series: pd.Series, *, higher_is_better: bool = True, signed_log: bool = False) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    if signed_log:
        values = np.sign(values) * np.log10(np.abs(values) + 1.0)
    if not higher_is_better:
        values = -values
    lo = float(values.min())
    hi = float(values.max())
    if np.isclose(lo, hi):
        return pd.Series(np.ones(len(values)), index=series.index)
    return (values - lo) / (hi - lo)


def plot_case_benchmark_bubble(df: pd.DataFrame, case_name: str, output_dir: Path) -> list[str]:
    df = df.copy()
    df["size"] = normalize_size(df["pm_cost"])
    df["plot_x"] = signed_log_projection(df["return_value"])
    cmap = plt.cm.YlGn
    safety_values = pd.to_numeric(df["safety_score"], errors="coerce")
    norm = colors.Normalize(vmin=0.0, vmax=1.0)
    label_offsets = {
        "GSL-DQN": (10, 10),
        "DQN proxy": (10, -8),
        "Dueling proxy": (10, 12),
        "PPO proxy": (10, -12),
        "MAPPO proxy": (10, 10),
        "QMIX proxy": (10, -12),
        "VDN proxy": (10, 10),
        "IQL proxy": (10, -12),
        "Static gov.": (10, -12),
        "No maintenance": (10, -14),
    }

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.axhspan(0.72, 1.0, color="#DFF3E6", alpha=0.55, zorder=0)
    ax.axhspan(0.0, 0.55, color="#F9DEDC", alpha=0.45, zorder=0)
    ax.axvline(0.0, color="#B8B0A6", linestyle=":", linewidth=1.2, zorder=1)

    for idx, row in df.iterrows():
        label = short_label(str(row["variant"]))
        is_full = "GSL-DQN" in str(row["variant"])
        is_baseline = "No-maint" in str(row["variant"])
        marker = "*" if is_full else ("D" if is_baseline else "o")
        color = "#A0A0A0" if pd.isna(safety_values.iloc[idx]) else cmap(norm(float(safety_values.iloc[idx])))
        edge = "#1A1A1A" if is_full else "#545454"
        ax.scatter(
            float(row["plot_x"]),
            float(row["mean_hi"]),
            s=float(row["size"]),
            marker=marker,
            c=[color],
            edgecolors=edge,
            linewidths=1.8 if is_full else 1.1,
            alpha=0.95,
            zorder=3,
        )
        dx, dy = label_offsets.get(label, (8, 8 if idx % 2 == 0 else -12))
        ax.annotate(
            label,
            (float(row["plot_x"]), float(row["mean_hi"])),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9,
            color="#202020",
        )

    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cbar = fig.colorbar(sm, ax=ax, shrink=0.86, pad=0.02)
    cbar.set_label("Safety score (historical notebook metric)")

    ax.set_xlabel("Signed log10(|historical return| + 1)")
    ax.set_ylabel("Mean HI")
    ax.set_title(f"{case_name}: Historical benchmark trade-off bubble map")
    ax.text(
        0.99,
        0.03,
        "Bubble size = PM cost\nGrey = safety score unavailable\nLeft of zero = negative return",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        color="#555555",
        bbox={"facecolor": "#FFFDF8", "edgecolor": "#D8D1C7", "boxstyle": "round,pad=0.35"},
    )

    legend_handles = [
        Line2D([0], [0], marker="*", color="w", label="GSL-DQN", markerfacecolor="#7CB342", markeredgecolor="#1A1A1A", markersize=14),
        Line2D([0], [0], marker="o", color="w", label="Other policy", markerfacecolor="#C6DBEF", markeredgecolor="#545454", markersize=10),
        Line2D([0], [0], marker="D", color="w", label="No-maint baseline", markerfacecolor="#A0A0A0", markeredgecolor="#545454", markersize=9),
    ]
    ax.legend(handles=legend_handles, loc="upper left", frameon=True)
    note(ax, "Provenance: historical_notebook_output only. This figure does not represent a fresh full rerun.")
    return save_figure(fig, output_dir / f"fig_advanced_{case_name.lower().replace(' ', '_')}_benchmark_bubble")


def heatmap_panel(ax: plt.Axes, frame: pd.DataFrame, title: str) -> None:
    image = ax.imshow(frame.to_numpy(), cmap="YlOrBr", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_title(title)
    ax.set_xticks(range(len(frame.columns)))
    ax.set_xticklabels(frame.columns, rotation=25, ha="right")
    ax.set_yticks(range(len(frame.index)))
    ax.set_yticklabels(frame.index)
    for y in range(frame.shape[0]):
        for x in range(frame.shape[1]):
            ax.text(x, y, f"{frame.iloc[y, x]:.2f}", ha="center", va="center", fontsize=8, color="#2A211A")
    return image


def build_score_heatmap_frame(df: pd.DataFrame) -> pd.DataFrame:
    work = df[df["variant"] != "No-maint baseline"].copy()
    work["Return"] = score_series(work["return_value"], signed_log=True)
    work["Mean HI"] = score_series(work["mean_hi"])
    work["Safety"] = score_series(work["safety_score"])
    work["Failure avoid."] = score_series(work["fail_cost"], higher_is_better=False)
    work["PM efficiency"] = score_series(work["pm_cost"], higher_is_better=False)
    work.index = work["variant"].map(short_label)
    return work[["Return", "Mean HI", "Safety", "Failure avoid.", "PM efficiency"]]


def plot_benchmark_score_heatmap(case1_df: pd.DataFrame, case2_df: pd.DataFrame, output_dir: Path) -> list[str]:
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), gridspec_kw={"wspace": 0.22})
    case1_frame = build_score_heatmap_frame(case1_df)
    case2_frame = build_score_heatmap_frame(case2_df)
    image = heatmap_panel(axes[0], case1_frame, "Case 1: within-case score heatmap")
    heatmap_panel(axes[1], case2_frame, "Case 2: within-case score heatmap")
    cbar = fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.84, pad=0.02)
    cbar.set_label("Within-case normalized score")
    fig.suptitle("Historical policy-family score surfaces", fontsize=16, fontweight="bold")
    note(axes[0], "Scores are normalized within each case. 1.00 means best among historical variants on that metric.")
    return save_figure(fig, output_dir / "fig_advanced_benchmark_score_heatmap")


def plot_governance_phase_dashboard(df: pd.DataFrame, output_dir: Path) -> list[str]:
    hist = df[df["status"] == "historical_notebook_output"].copy()
    hist["phase"] = pd.Categorical(hist["phase"], ["Profit", "Cost", "Safety", "Recovery"], ordered=True)
    hist = hist.sort_values(["case", "phase"])

    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.2], hspace=0.34, wspace=0.24)
    weight_cols = ["w_profit", "w_fail", "w_maint", "w_hi"]

    heatmaps: list[plt.Axes] = []
    last_image = None
    for idx, case_name in enumerate(["Case 1", "Case 2"]):
        ax = fig.add_subplot(gs[0, idx])
        pivot = hist[hist["case"] == case_name].set_index("phase")[weight_cols]
        last_image = ax.imshow(pivot.to_numpy(), cmap="GnBu", vmin=0.3, vmax=1.9, aspect="auto")
        ax.set_title(f"{case_name}: dynamic governance weights")
        ax.set_xticks(range(len(weight_cols)))
        ax.set_xticklabels(weight_cols, rotation=20, ha="right")
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index)
        for y in range(pivot.shape[0]):
            for x in range(pivot.shape[1]):
                ax.text(x, y, f"{pivot.iloc[y, x]:.2f}", ha="center", va="center", fontsize=8)
        heatmaps.append(ax)

    cbar = fig.colorbar(last_image, ax=heatmaps, shrink=0.92, pad=0.02)
    cbar.set_label("Governance weight")

    ax = fig.add_subplot(gs[1, :])
    phases = ["Profit", "Cost", "Safety", "Recovery"]
    x = np.arange(len(phases))
    width = 0.34

    case1 = hist[hist["case"] == "Case 1"].set_index("phase").loc[phases]
    case2 = hist[hist["case"] == "Case 2"].set_index("phase").loc[phases]

    ax.bar(x - width / 2, case1["mean_reward"], width=width, color="#3B82A0", label="Case 1 reward")
    ax.bar(x + width / 2, case2["mean_reward"], width=width, color="#C1653D", label="Case 2 reward")
    ax.set_yscale("symlog", linthresh=50)
    ax.set_ylabel("Mean reward (symlog)")
    ax.set_xticks(x)
    ax.set_xticklabels(phases)
    ax.set_title("Historical dynamic governance reward and maintenance response")

    ax2 = ax.twinx()
    ax2.plot(x, case1["maintenance_rate"], color="#0B4F6C", marker="o", linewidth=2.2, label="Case 1 maintenance rate")
    ax2.plot(x, case2["maintenance_rate"], color="#8D3E1F", marker="s", linewidth=2.2, label="Case 2 maintenance rate")
    ax2.set_ylabel("Maintenance rate")
    ax2.set_ylim(0.0, max(0.3, float(hist["maintenance_rate"].max()) + 0.05))

    handles = [
        Patch(facecolor="#3B82A0", label="Case 1 reward"),
        Patch(facecolor="#C1653D", label="Case 2 reward"),
        Line2D([0], [0], color="#0B4F6C", marker="o", label="Case 1 maintenance rate"),
        Line2D([0], [0], color="#8D3E1F", marker="s", label="Case 2 maintenance rate"),
    ]
    ax.legend(handles=handles, loc="upper right", frameon=True)
    note(ax, "Provenance: historical dynamic_multi_round notebook outputs only.")
    return save_figure(fig, output_dir / "fig_advanced_governance_phase_dashboard")


def summarize_proxy_rows(case_rows: pd.DataFrame, case_name: str) -> pd.DataFrame:
    if case_name == "case1":
        case_rows = case_rows.assign(
            disruption_load=case_rows["production_loss_cost"] + case_rows["failure_shutdown_cost"] + case_rows["logistics_coordination_cost"] + case_rows["spare_stockout_cost"],
            risk_load=case_rows["deferred_maintenance_risk_cost"] + case_rows["hi_risk_penalty"],
            maintenance_load=case_rows["preventive_maintenance_cost"] + case_rows["corrective_maintenance_cost"] + case_rows["shared_crew_cost"],
        )
    else:
        case_rows = case_rows.assign(
            disruption_load=case_rows["facility_occupation_cost"] + case_rows["facility_queue_delay_cost"] + case_rows["flight_delay_cost"] + case_rows["cancellation_or_mission_loss"] + case_rows["failure_cost"],
            risk_load=case_rows["deferred_maintenance_risk_cost"] + case_rows["hi_risk_penalty"],
            maintenance_load=case_rows["preventive_maintenance_cost"] + case_rows["corrective_maintenance_cost"],
        )
    grouped = (
        case_rows.groupby("scenario", as_index=False)[["net_system_value", "disruption_load", "risk_load", "maintenance_load"]]
        .mean()
        .sort_values("net_system_value", ascending=False)
    )
    grouped["bubble_size"] = normalize_size(grouped["maintenance_load"], 400, 1800)
    return grouped


def proxy_frontier_panel(ax: plt.Axes, grouped: pd.DataFrame, title: str) -> plt.Axes:
    norm = colors.Normalize(vmin=float(grouped["risk_load"].min()), vmax=float(grouped["risk_load"].max()))
    scatter = ax.scatter(
        grouped["disruption_load"],
        grouped["net_system_value"],
        s=grouped["bubble_size"],
        c=grouped["risk_load"],
        cmap="coolwarm",
        norm=norm,
        edgecolors="#222222",
        linewidths=1.1,
        alpha=0.92,
    )
    for _, row in grouped.iterrows():
        ax.annotate(
            str(row["scenario"]),
            (float(row["disruption_load"]), float(row["net_system_value"])),
            xytext=(7, 6),
            textcoords="offset points",
            fontsize=9,
        )
    ax.set_title(title)
    ax.set_xlabel("Mean disruption load")
    ax.set_ylabel("Mean net system value")
    ax.text(
        0.97,
        0.05,
        "Preferred directio<LOCAL_PATH>",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
        color="#555555",
        bbox={"facecolor": "#FFFDF8", "edgecolor": "#D8D1C7", "boxstyle": "round,pad=0.35"},
    )
    return scatter


def plot_proxy_scenario_frontier(case1_rows: pd.DataFrame, case2_rows: pd.DataFrame, output_dir: Path) -> list[str]:
    case1_grouped = summarize_proxy_rows(case1_rows, "case1")
    case2_grouped = summarize_proxy_rows(case2_rows, "case2")

    fig, axes = plt.subplots(1, 2, figsize=(14, 7), gridspec_kw={"wspace": 0.18})
    sc1 = proxy_frontier_panel(axes[0], case1_grouped, "Case 1 proxy scenario frontier")
    sc2 = proxy_frontier_panel(axes[1], case2_grouped, "Case 2 proxy scenario frontier")
    cbar1 = fig.colorbar(sc1, ax=axes[0], shrink=0.78, pad=0.02)
    cbar1.set_label("Mean risk load")
    cbar2 = fig.colorbar(sc2, ax=axes[1], shrink=0.78, pad=0.02)
    cbar2.set_label("Mean risk load")
    fig.suptitle("Auxiliary techno-economic proxy scenario frontiers", fontsize=16, fontweight="bold")
    note(axes[0], "Provenance: illustrative_proxy_test_not_main_result only. Use for sensitivity diagnostics, not main rollout claims.")
    return save_figure(fig, output_dir / "fig_advanced_proxy_scenario_frontier")


def plot_gap_dashboard(gap: dict[str, float], output_dir: Path) -> list[str]:
    fig = plt.figure(figsize=(14, 8.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.34, wspace=0.28)

    ax_counts = fig.add_subplot(gs[0, 0])
    count_labels = [
        "Blocked",
        "Delayed",
        "Capacity",
        "Spare",
        "Cooldown",
        "Budget",
    ]
    count_values = [
        gap["blocked_intervention_count"],
        gap["delayed_intervention_count"],
        gap["capacity_block_count"],
        gap["spare_block_count"],
        gap["cooldown_block_count"],
        gap["budget_block_count"],
    ]
    y = np.arange(len(count_labels))
    ax_counts.barh(y, count_values, color=["#9B2226", "#BB3E03", "#CA6702", "#EE9B00", "#0A9396", "#005F73"])
    ax_counts.set_yticks(y)
    ax_counts.set_yticklabels(count_labels)
    ax_counts.invert_yaxis()
    ax_counts.set_xlabel("Count")
    ax_counts.set_title("Implementation-gap block structure")
    for yi, value in zip(y, count_values):
        ax_counts.text(float(value) + 0.06, yi, f"{value:.0f}", va="center")

    ax_donut = fig.add_subplot(gs[0, 1])
    executable_rate = max(0.0, 1.0 - float(gap["gap_rate"]))
    ax_donut.pie(
        [float(gap["gap_rate"]), executable_rate],
        labels=["Gap rate", "Executable rate"],
        startangle=90,
        colors=["#A61E4D", "#2B9348"],
        wedgeprops={"width": 0.38, "edgecolor": "#FCFBF9"},
    )
    ax_donut.text(0, 0, f"{float(gap['gap_rate']):.1%}", ha="center", va="center", fontsize=20, fontweight="bold")
    ax_donut.set_title("Execution gap share")

    ax_lollipop = fig.add_subplot(gs[1, 0])
    metric_labels = [
        "HI risk\nfrom gap",
        "Economic\nloss",
        "Gap\nseverity",
    ]
    metric_values = [
        float(gap["accumulated_hi_risk_due_to_gap"]),
        float(gap["economic_loss_due_to_gap"]),
        float(gap["gap_severity_score"]),
    ]
    x = np.arange(len(metric_labels))
    ax_lollipop.vlines(x, 0, metric_values, color="#7F5539", linewidth=4, alpha=0.8)
    ax_lollipop.scatter(x, metric_values, s=[350, 330, 320], color=["#6A994E", "#BC4749", "#3A86FF"], edgecolors="#1A1A1A", zorder=3)
    ax_lollipop.set_xticks(x)
    ax_lollipop.set_xticklabels(metric_labels)
    ax_lollipop.set_ylabel("Proxy magnitude")
    ax_lollipop.set_title("Gap-induced risk and loss indicators")
    for xi, value in zip(x, metric_values):
        ax_lollipop.text(xi, value + 0.06, f"{value:.2f}", ha="center", va="bottom")

    ax_text = fig.add_subplot(gs[1, 1])
    ax_text.axis("off")
    ax_text.text(
        0.03,
        0.92,
        dedent(
            f"""
            Diagnostic summary

            blocked_intervention_count = {gap['blocked_intervention_count']}
            delayed_intervention_count = {gap['delayed_intervention_count']}
            gap_rate = {float(gap['gap_rate']):.3f}
            gap_severity_score = {float(gap['gap_severity_score']):.3f}

            Interpretation
            - Higher blocked and delayed counts indicate a wider
              gap between maintenance ambition and feasible action.
            - Economic loss and accumulated HI risk should be read as
              post-hoc proxy diagnostics.
            - This dashboard is illustrative only and must not be
              reported as a fresh real rollout result.
            """
        ).strip(),
        ha="left",
        va="top",
        fontsize=11,
        family="monospace",
        bbox={"facecolor": "#FFFDF8", "edgecolor": "#D8D1C7", "boxstyle": "round,pad=0.5"},
    )

    fig.suptitle("Implementation-gap diagnostic dashboard", fontsize=16, fontweight="bold")
    note(ax_lollipop, "Provenance: implementation_gap_example.json generated by the external proxy sensitivity layer.")
    return save_figure(fig, output_dir / "fig_advanced_implementation_gap_dashboard")


def write_manifest(output_dir: Path, generated: dict[str, list[str]]) -> Path:
    lines = [
        "# Advanced Result Figures Manifest",
        "",
        f"- Output directory: `{output_dir}`",
        "- All benchmark and governance figures are derived from historical notebook outputs already captured in the repository.",
        "- All proxy sensitivity and implementation-gap figures are illustrative post-hoc diagnostics and are explicitly not main rollout results.",
        "",
        "## Figures",
        "",
        "| Figure key | Files | Provenance |",
        "| --- | --- | --- |",
    ]
    provenance = {
        "case1_benchmark_bubble": "historical_notebook_output",
        "case2_benchmark_bubble": "historical_notebook_output",
        "benchmark_score_heatmap": "historical_notebook_output",
        "governance_phase_dashboard": "historical_notebook_output",
        "proxy_scenario_frontier": "illustrative_proxy_test_not_main_result",
        "implementation_gap_dashboard": "illustrative_proxy_test_not_main_result",
    }
    for key, files in generated.items():
        joined = "<br>".join(f"`{item}`" for item in files)
        lines.append(f"| {key} | {joined} | {provenance[key]} |")
    path = output_dir / "advanced_result_figures_manifest.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate advanced result figures from existing predictive-loop artifacts.")
    parser.add_argument("--output-dir", default=None, help="Optional output directory for figures")
    args = parser.parse_args()

    style_plots()

    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else OUTPUT_ROOT / now_timestamp() / "advanced_result_figures"
    )
    ensure_output_dir(output_dir)

    case1_df = read_csv(CASE1_BENCHMARK)
    case2_df = read_csv(CASE2_BENCHMARK)
    governance_df = read_csv(GOVERNANCE_TABLE)
    case1_proxy = read_csv(CASE1_PROXY)
    case2_proxy = read_csv(CASE2_PROXY)
    gap = read_gap_json(GAP_JSON)

    generated: dict[str, list[str]] = {}
    generated["case1_benchmark_bubble"] = plot_case_benchmark_bubble(case1_df, "Case 1", output_dir)
    generated["case2_benchmark_bubble"] = plot_case_benchmark_bubble(case2_df, "Case 2", output_dir)
    generated["benchmark_score_heatmap"] = plot_benchmark_score_heatmap(case1_df, case2_df, output_dir)
    generated["governance_phase_dashboard"] = plot_governance_phase_dashboard(governance_df, output_dir)
    generated["proxy_scenario_frontier"] = plot_proxy_scenario_frontier(case1_proxy, case2_proxy, output_dir)
    generated["implementation_gap_dashboard"] = plot_gap_dashboard(gap, output_dir)

    manifest = write_manifest(output_dir, generated)
    payload = {
        "output_dir": str(output_dir),
        "manifest": str(manifest),
        "generated": generated,
    }
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
