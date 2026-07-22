from __future__ import annotations

import itertools
import json
import traceback
from ast import literal_eval
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sympy as sp

import generate_advanced_result_figures as figs
import predictive_loop_core as core
import real_epsilon_nash_case1 as case1_mod
import real_epsilon_nash_case2 as case2_mod


CASE_SUPPORTS: dict[str, list[list[int]]] = {
    "case1": [[4, 8], [0, 1], [4, 7]],
    "case2": [[5, 6], [6, 8, 9], [4, 7]],
}


@dataclass(frozen=True)
class StageGame:
    case_name: str
    labels: list[str]
    actions: list[list[int]]
    payoffs: dict[tuple[int, ...], tuple[sp.Expr, ...]]
    source_csv: Path


def _root_for_case(case_name: str) -> Path:
    if case_name == "case1":
        return case1_mod.resolve_case1_root()
    if case_name == "case2":
        return case2_mod.resolve_case2_root()
    raise ValueError(f"Unsupported case name: {case_name}")


def _shared_hi_root() -> Path:
    ascii_junction = Path(r"<CASE2_ASCII_DIR>")
    if ascii_junction.exists() and (ascii_junction / "hi_repo_env234_group.pkl").exists():
        return ascii_junction
    return case1_mod.resolve_shared_hi_repo_root()


def _profiles_csv_for_case(case_name: str) -> Path:
    return core.CODE_DIR / f"exact_stage_nash_{case_name}_profiles.csv"


def load_stage_game(case_name: str) -> StageGame:
    path = _profiles_csv_for_case(case_name)
    if not path.exists():
        raise FileNotFoundError(
            f"Stage profile CSV not found for {case_name}: {path}. Run exact_stage_nash_audit.py first."
        )
    frame = pd.read_csv(path, dtype=str)
    labels = [str(frame.iloc[0][f"agent_{aid}_label"]) for aid in range(3)]
    actions: list[set[int]] = [set(), set(), set()]
    payoffs: dict[tuple[int, ...], tuple[sp.Expr, ...]] = {}
    for _, row in frame.iterrows():
        joint_action = tuple(int(x) for x in literal_eval(str(row["joint_action"])))
        for aid, action in enumerate(joint_action):
            actions[aid].add(int(action))
        payoffs[joint_action] = tuple(sp.Rational(str(row[f"agent_{aid}_reward"])) for aid in range(3))
    return StageGame(
        case_name=case_name,
        labels=labels,
        actions=[sorted(list(domain)) for domain in actions],
        payoffs=payoffs,
        source_csv=path,
    )

def _support_probabilities(
    support_actions: list[list[int]],
) -> tuple[list[dict[int, sp.Expr]], list[sp.Symbol]]:
    probs: list[dict[int, sp.Expr]] = []
    variables: list[sp.Symbol] = []
    for aid, actions in enumerate(support_actions):
        mapping: dict[int, sp.Expr] = {}
        if len(actions) == 1:
            mapping[int(actions[0])] = sp.Integer(1)
            probs.append(mapping)
            continue
        symbols = [sp.Symbol(f"p{aid}_{action}", real=True) for action in actions[:-1]]
        variables.extend(symbols)
        for action, symbol in zip(actions[:-1], symbols):
            mapping[int(action)] = symbol
        mapping[int(actions[-1])] = sp.Integer(1) - sum(symbols)
        probs.append(mapping)
    return probs, variables


def _expected_payoff(
    stage_game: StageGame,
    support_actions: list[list[int]],
    support_probs: list[dict[int, sp.Expr]],
    agent_id: int,
    action: int,
) -> sp.Expr:
    others = [aid for aid in range(3) if aid != agent_id]
    total = sp.Integer(0)
    domains = [support_actions[aid] for aid in others]
    for profile_others in itertools.product(*domains):
        joint_action = [0, 0, 0]
        joint_action[agent_id] = int(action)
        weight = sp.Integer(1)
        for other_id, other_action in zip(others, profile_others):
            joint_action[other_id] = int(other_action)
            weight *= support_probs[other_id][int(other_action)]
        total += stage_game.payoffs[tuple(joint_action)][agent_id] * weight
    return sp.expand(total)


def _solve_support_equilibrium(
    stage_game: StageGame,
    support_actions: list[list[int]],
) -> tuple[dict[sp.Symbol, sp.Expr], list[dict[str, Any]]]:
    support_probs, variables = _support_probabilities(support_actions)
    equations: list[sp.Expr] = []
    for aid, actions in enumerate(support_actions):
        base_action = int(actions[0])
        base_payoff = _expected_payoff(stage_game, support_actions, support_probs, aid, base_action)
        for action in actions[1:]:
            equations.append(
                sp.expand(base_payoff - _expected_payoff(stage_game, support_actions, support_probs, aid, int(action)))
            )

    candidates = sp.solve(equations, variables, dict=True)
    feasible: list[dict[str, Any]] = []
    for solution in candidates:
        probability_rows: list[dict[str, Any]] = []
        valid = True
        for aid, actions in enumerate(support_actions):
            for action in actions:
                expr = sp.simplify(support_probs[aid][int(action)].subs(solution))
                value = float(sp.N(expr, 80))
                probability_rows.append(
                    {
                        "agent_id": aid,
                        "label": stage_game.labels[aid],
                        "action": int(action),
                        "probability_expr": expr,
                        "probability_value": value,
                    }
                )
                if value < -1e-10 or value > 1.0 + 1e-10:
                    valid = False
        if valid:
            feasible.append({"solution": solution, "probabilities": probability_rows})
    if not feasible:
        raise ValueError(f"No feasible exact support solution found for {stage_game.case_name}.")
    if len(feasible) == 1:
        return feasible[0]["solution"], feasible[0]["probabilities"]
    feasible.sort(
        key=lambda item: max(
            abs(prob["probability_value"] - 0.5) for prob in item["probabilities"]
        )
    )
    return feasible[-1]["solution"], feasible[-1]["probabilities"]


def _full_probability_map(
    stage_game: StageGame,
    support_actions: list[list[int]],
    support_solution: dict[sp.Symbol, sp.Expr],
) -> list[dict[int, sp.Expr]]:
    support_probs, _variables = _support_probabilities(support_actions)
    full_probs: list[dict[int, sp.Expr]] = []
    for aid, domain in enumerate(stage_game.actions):
        mapping: dict[int, sp.Expr] = {}
        for action in domain:
            if action in support_probs[aid]:
                mapping[int(action)] = sp.simplify(support_probs[aid][action].subs(support_solution))
            else:
                mapping[int(action)] = sp.Integer(0)
        full_probs.append(mapping)
    return full_probs


def _evaluate_solution(
    stage_game: StageGame,
    support_actions: list[list[int]],
    support_solution: dict[sp.Symbol, sp.Expr],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    full_probs = _full_probability_map(stage_game, support_actions, support_solution)
    support_rows: list[dict[str, Any]] = []
    deviation_rows: list[dict[str, Any]] = []
    max_positive_gain = 0.0
    closest_off_support_gain = -np.inf
    equilibrium_payoffs: list[sp.Expr] = []

    for aid in range(3):
        eq_payoff = sp.Integer(0)
        for action in stage_game.actions[aid]:
            eq_payoff += full_probs[aid][action] * _expected_payoff(
                stage_game=stage_game,
                support_actions=support_actions,
                support_probs=full_probs,
                agent_id=aid,
                action=int(action),
            )
        equilibrium_payoffs.append(sp.simplify(eq_payoff))

    for aid in range(3):
        for action in stage_game.actions[aid]:
            expected = sp.simplify(
                _expected_payoff(
                    stage_game=stage_game,
                    support_actions=support_actions,
                    support_probs=full_probs,
                    agent_id=aid,
                    action=int(action),
                )
            )
            deviation_gain = sp.simplify(expected - equilibrium_payoffs[aid])
            deviation_value = float(sp.N(deviation_gain, 80))
            max_positive_gain = max(max_positive_gain, deviation_value)
            if action not in support_actions[aid]:
                closest_off_support_gain = max(closest_off_support_gain, deviation_value)
            deviation_rows.append(
                {
                    "agent_id": aid,
                    "label": stage_game.labels[aid],
                    "action": int(action),
                    "probability_expr": sp.simplify(full_probs[aid][action]),
                    "probability_value": float(sp.N(full_probs[aid][action], 40)),
                    "expected_payoff_expr": expected,
                    "expected_payoff_value": float(sp.N(expected, 40)),
                    "equilibrium_payoff_expr": equilibrium_payoffs[aid],
                    "equilibrium_payoff_value": float(sp.N(equilibrium_payoffs[aid], 40)),
                    "deviation_gain_expr": deviation_gain,
                    "deviation_gain_value": deviation_value,
                    "is_support_action": action in support_actions[aid],
                    "is_best_response": abs(deviation_value) <= 1e-10,
                }
            )
    for row in deviation_rows:
        if row["is_support_action"]:
            support_rows.append(
                {
                    "agent_id": row["agent_id"],
                    "label": row["label"],
                    "action": row["action"],
                    "probability_expr": row["probability_expr"],
                    "probability_value": row["probability_value"],
                }
            )
    summary = {
        "support_sizes": [len(actions) for actions in support_actions],
        "max_positive_deviation_gain": float(max_positive_gain),
        "closest_off_support_gain": float(closest_off_support_gain),
        "equilibrium_payoffs": [float(sp.N(expr, 40)) for expr in equilibrium_payoffs],
    }
    support_df = pd.DataFrame(support_rows).sort_values(["agent_id", "action"]).reset_index(drop=True)
    deviation_df = pd.DataFrame(deviation_rows).sort_values(["agent_id", "action"]).reset_index(drop=True)
    return support_df, deviation_df, summary


def solve_case_equilibrium(case_name: str) -> dict[str, Any]:
    stage_game = load_stage_game(case_name)
    support_actions = CASE_SUPPORTS[case_name]
    support_solution, _prob_rows = _solve_support_equilibrium(stage_game, support_actions)
    support_df, deviation_df, summary = _evaluate_solution(stage_game, support_actions, support_solution)
    summary["support_actions"] = support_actions
    summary["exact_probability_formulas"] = {
        f"agent_{int(row.agent_id)}_action_{int(row.action)}": sp.sstr(row.probability_expr)
        for row in support_df.itertuples(index=False)
    }
    return {
        "stage_game": stage_game,
        "support_df": support_df,
        "deviation_df": deviation_df,
        "summary": summary,
    }


def _plot_case_figure(
    case_name: str,
    support_df: pd.DataFrame,
    deviation_df: pd.DataFrame,
    output_path: Path,
) -> None:
    figs.style_plots()
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.8), gridspec_kw={"width_ratios": [1.0, 1.35]})

    support_view = support_df.copy()
    support_view["action_tag"] = support_view.apply(
        lambda row: f"{row['label']} | a={int(row['action'])}", axis=1
    )
    prob_colors = ["#7CB342", "#E0A458", "#C96B43"]
    bar_colors = [prob_colors[int(agent_id)] for agent_id in support_view["agent_id"]]
    axes[0].barh(support_view["action_tag"], support_view["probability_value"], color=bar_colors, edgecolor="#4A433A")
    axes[0].set_xlim(0.0, 1.0)
    axes[0].set_xlabel("Exact equilibrium probability")
    axes[0].set_title(f"{case_name.upper()}: exact mixed support")
    for idx, row in support_view.iterrows():
        axes[0].text(
            float(row["probability_value"]) + 0.015,
            idx,
            f"{float(row['probability_value']):.6f}",
            va="center",
            fontsize=9,
            color="#2D241D",
        )

    matrix = deviation_df.pivot(index="label", columns="action", values="deviation_gain_value").sort_index()
    heat_values = matrix.to_numpy(dtype=float)
    masked_values = np.ma.masked_invalid(heat_values)
    cmap = plt.cm.get_cmap("RdYlGn").copy()
    cmap.set_bad("#EEE8DF")
    image = axes[1].imshow(
        masked_values,
        cmap=cmap,
        vmin=float(np.nanmin(heat_values)),
        vmax=0.0,
        aspect="auto",
    )
    axes[1].set_title(f"{case_name.upper()}: deviation gain map (<= 0 at exact stage Nash)")
    axes[1].set_xticks(range(len(matrix.columns)))
    axes[1].set_xticklabels([f"a={int(col)}" for col in matrix.columns], rotation=30, ha="right")
    axes[1].set_yticks(range(len(matrix.index)))
    axes[1].set_yticklabels(matrix.index)
    for y in range(matrix.shape[0]):
        for x in range(matrix.shape[1]):
            cell_value = matrix.iloc[y, x]
            axes[1].text(
                x,
                y,
                "N/A" if pd.isna(cell_value) else f"{cell_value:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="#2A211A",
            )
    cbar = fig.colorbar(image, ax=axes[1], shrink=0.88, pad=0.02)
    cbar.set_label("Deviation gain = u_i(a_i, sigma_-i) - u_i(sigma)")

    fig.suptitle(
        f"{case_name.upper()}: exact mixed Nash certificate for the finite audited stage game",
        fontsize=15,
        fontweight="bold",
    )
    fig.text(
        0.02,
        0.02,
        "Boundary: exact for the enumerated one-step stage game only, not the full long-horizon stochastic game.",
        fontsize=9,
        color="#5B534C",
    )
    fig.savefig(output_path, dpi=260, bbox_inches="tight")
    plt.close(fig)


def _report_text(
    case_name: str,
    stage_game: StageGame,
    support_df: pd.DataFrame,
    deviation_df: pd.DataFrame,
    summary: dict[str, Any],
) -> str:
    support_numeric = support_df.copy()
    support_numeric["probability_approx"] = support_numeric["probability_value"].map(lambda value: f"{value:.12f}")
    support_numeric["probability_expr"] = support_numeric["probability_expr"].map(sp.sstr)
    support_numeric = support_numeric[
        ["agent_id", "label", "action", "probability_approx", "probability_expr"]
    ]

    best_sets = (
        deviation_df[deviation_df["is_best_response"]]
        .groupby(["agent_id", "label"], sort=True)["action"]
        .apply(lambda series: tuple(int(x) for x in series))
        .reset_index(name="best_response_actions")
    )
    best_sets["equilibrium_payoff"] = [
        f"{summary['equilibrium_payoffs'][int(agent_id)]:.12f}" for agent_id in best_sets["agent_id"]
    ]

    lines = [
        f"# EXACT_STAGE_MIXED_NASH_{case_name.upper()}",
        "",
        "## Scope",
        f"- Object solved: exact finite one-step stage game induced by the real simulator at the audited trigger state for `{case_name}`.",
        "- Equilibrium notion: exact mixed-strategy Nash equilibrium obtained from symbolic support indifference equations and verified against every original action in the full enumerated stage game.",
        "- Important boundary: this is not an exact Nash certificate for the original continuous-state, long-horizon stochastic game. It is exact for the finite stage game extracted from that simulator state.",
        "",
        "## Inputs",
        f"- Source simulator root: `{_root_for_case(case_name)}`",
        f"- Shared HI root: `{_shared_hi_root()}`",
        f"- Enumerated stage profile source: `{stage_game.source_csv}`",
        f"- Full action counts: `{ {aid: len(actions) for aid, actions in enumerate(stage_game.actions)} }`",
        f"- Solved support actions: `{summary['support_actions']}`",
        "",
        "## Exact Mixed Nash Certificate",
        f"- Support sizes: `{summary['support_sizes']}`",
        f"- Maximum profitable unilateral deviation gain over all original actions: `{summary['max_positive_deviation_gain']:.12e}`",
        f"- Closest off-support deviation gain: `{summary['closest_off_support_gain']:.12f}`",
        "",
        "### Support Probabilities",
        "",
        support_numeric.to_markdown(index=False),
        "",
        "### Best-Response Sets At The Exact Mixed Equilibrium",
        "",
        best_sets.to_markdown(index=False),
        "",
        "### Full-Action Deviation Audit",
        "",
        deviation_df.assign(
            probability_expr=deviation_df["probability_expr"].map(sp.sstr),
            expected_payoff_expr=deviation_df["expected_payoff_expr"].map(sp.sstr),
            equilibrium_payoff_expr=deviation_df["equilibrium_payoff_expr"].map(sp.sstr),
            deviation_gain_expr=deviation_df["deviation_gain_expr"].map(sp.sstr),
        )[
            [
                "agent_id",
                "label",
                "action",
                "probability_value",
                "expected_payoff_value",
                "equilibrium_payoff_value",
                "deviation_gain_value",
                "is_support_action",
                "is_best_response",
            ]
        ].to_markdown(index=False),
    ]
    return "\n".join(lines)


def _load_empirical_gap(case_name: str) -> float | None:
    path = core.CODE_DIR / f"real_epsilon_nash_{case_name}_results.csv"
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    return float(np.maximum(frame["utility_gain"], 0.0).max()) if not frame.empty else 0.0


def _combined_summary_text(case_payloads: dict[str, dict[str, Any]]) -> str:
    lines = [
        "# REAL_AND_EXACT_STAGE_NASH_SUMMARY",
        "",
        "## Boundary",
        "- `real epsilon-Nash` below refers to the full simulator best-response audit already run on the reconstructed benchmark environments.",
        "- `exact mixed Nash` below refers to the exact finite audited stage game only.",
        "- These are complementary objects and should not be conflated.",
        "",
        "## Case Summary",
        "",
        "| Case | Real epsilon-Nash gap | Exact stage support | Max stage deviation gain |",
        "| --- | ---: | --- | ---: |",
    ]
    for case_name, payload in case_payloads.items():
        empirical_gap = _load_empirical_gap(case_name)
        summary = payload["summary"]
        lines.append(
            f"| {case_name} | "
            f"{'N/A' if empirical_gap is None else f'{empirical_gap:.6f}'} | "
            f"`{summary['support_actions']}` | "
            f"{summary['max_positive_deviation_gain']:.12e} |"
        )
    return "\n".join(lines)


def _write_case_outputs(case_name: str, payload: dict[str, Any]) -> dict[str, Any]:
    timestamp = core.now_timestamp()
    run_dir = core.ensure_dir(core.OUTPUT_ROOT / timestamp / f"exact_stage_mixed_nash_{case_name}")
    support_df: pd.DataFrame = payload["support_df"].copy()
    deviation_df: pd.DataFrame = payload["deviation_df"].copy()
    summary: dict[str, Any] = payload["summary"]
    stage_game: StageGame = payload["stage_game"]

    support_csv = core.CODE_DIR / f"exact_stage_mixed_nash_{case_name}_support.csv"
    deviation_csv = core.CODE_DIR / f"exact_stage_mixed_nash_{case_name}_deviations.csv"
    report_path = core.CODE_DIR / f"EXACT_STAGE_MIXED_NASH_{case_name.upper()}_REPORT.md"
    fig_path = core.CODE_DIR / f"fig_exact_stage_mixed_nash_{case_name}.png"
    json_path = core.CODE_DIR / f"exact_stage_mixed_nash_{case_name}.json"

    run_support = run_dir / support_csv.name
    run_deviation = run_dir / deviation_csv.name
    run_report = run_dir / report_path.name
    run_fig = run_dir / fig_path.name
    run_json = run_dir / json_path.name

    support_save = support_df.copy()
    support_save["probability_expr"] = support_save["probability_expr"].map(sp.sstr)
    deviation_save = deviation_df.copy()
    for column in [
        "probability_expr",
        "expected_payoff_expr",
        "equilibrium_payoff_expr",
        "deviation_gain_expr",
    ]:
        deviation_save[column] = deviation_save[column].map(sp.sstr)

    support_save.to_csv(support_csv, index=False, encoding="utf-8-sig")
    support_save.to_csv(run_support, index=False, encoding="utf-8-sig")
    deviation_save.to_csv(deviation_csv, index=False, encoding="utf-8-sig")
    deviation_save.to_csv(run_deviation, index=False, encoding="utf-8-sig")

    report_text = _report_text(case_name, stage_game, support_df, deviation_df, summary)
    core.write_text(report_path, report_text)
    core.write_text(run_report, report_text)

    _plot_case_figure(case_name, support_df, deviation_df, fig_path)
    _plot_case_figure(case_name, support_df, deviation_df, run_fig)

    json_payload = {
        "case_name": case_name,
        "source_root": str(_root_for_case(case_name)),
        "shared_hi_root": str(_shared_hi_root()),
        "source_csv": str(stage_game.source_csv),
        "support_actions": summary["support_actions"],
        "support_sizes": summary["support_sizes"],
        "equilibrium_payoffs": summary["equilibrium_payoffs"],
        "max_positive_deviation_gain": summary["max_positive_deviation_gain"],
        "closest_off_support_gain": summary["closest_off_support_gain"],
        "exact_probability_formulas": summary["exact_probability_formulas"],
    }
    core.write_json(json_path, json_payload)
    core.write_json(run_json, json_payload)
    return {
        "run_dir": str(run_dir),
        "support_csv": str(support_csv),
        "deviation_csv": str(deviation_csv),
        "report": str(report_path),
        "figure": str(fig_path),
        "json": str(json_path),
        "support_actions": summary["support_actions"],
        "max_positive_deviation_gain": summary["max_positive_deviation_gain"],
    }


def run_exact_mixed_stage_nash_audit() -> dict[str, Any]:
    case_payloads = {
        "case1": solve_case_equilibrium("case1"),
        "case2": solve_case_equilibrium("case2"),
    }
    outputs = {case_name: _write_case_outputs(case_name, payload) for case_name, payload in case_payloads.items()}
    summary_path = core.CODE_DIR / "REAL_AND_EXACT_STAGE_NASH_SUMMARY.md"
    summary_text = _combined_summary_text(case_payloads)
    core.write_text(summary_path, summary_text)
    outputs["summary_report"] = str(summary_path)
    return outputs


def main() -> int:
    try:
        payload = run_exact_mixed_stage_nash_audit()
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        print("EXACT_MIXED_STAGE_NASH_AUDIT_FAILED")
        print(type(exc).__name__, str(exc))
        print(traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
