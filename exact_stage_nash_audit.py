from __future__ import annotations

import itertools
import json
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import predictive_loop_core as core
import real_epsilon_nash_case1 as case1_mod
import real_epsilon_nash_case2 as case2_mod


def _enumerate_profiles(valid_actions: dict[int, list[int]]) -> list[tuple[int, ...]]:
    ordered_agents = sorted(valid_actions)
    domains = [list(valid_actions[aid]) for aid in ordered_agents]
    return [tuple(int(a) for a in profile) for profile in itertools.product(*domains)]


def _find_exact_pure_nash(rows: list[dict[str, Any]], n_agents: int) -> list[dict[str, Any]]:
    by_profile = {tuple(int(x) for x in row["joint_action"]): row for row in rows}
    equilibria: list[dict[str, Any]] = []
    for profile, row in by_profile.items():
        is_eq = True
        for aid in range(n_agents):
            base_payoff = float(row[f"agent_{aid}_reward"])
            best_payoff = base_payoff
            others = list(profile)
            for alt in row[f"agent_{aid}_valid_actions"]:
                alt_profile = list(others)
                alt_profile[aid] = int(alt)
                alt_row = by_profile.get(tuple(alt_profile))
                if alt_row is None:
                    continue
                best_payoff = max(best_payoff, float(alt_row[f"agent_{aid}_reward"]))
            if best_payoff > base_payoff + 1e-9:
                is_eq = False
                break
        if is_eq:
            equilibria.append(row)
    return equilibria


def _stage_rows_from_env(env_factory, local_label_prefix: str) -> tuple[list[dict[str, Any]], dict[int, list[int]]]:
    env_factory.reset()
    valid = env_factory.valid_actions_dict()
    profiles = _enumerate_profiles(valid)
    rows: list[dict[str, Any]] = []
    for profile in profiles:
        env_factory.reset()
        _next_obs, _next_state, global_reward, _done, info = env_factory.step(profile)
        row: dict[str, Any] = {
            "joint_action": tuple(int(a) for a in profile),
            "global_reward": float(global_reward),
            "crew_violation": int(info.get("crew_violation", 0)),
            "plan_shortfall": float(info.get("plan_shortfall", 0.0)),
            "risk_variance": float(info.get("risk_variance", 0.0)),
            "total_gross_profit": float(info.get("total_gross_profit", 0.0)),
            "total_pm_cost": float(info.get("total_pm_cost", 0.0)),
            "total_fail_cost": float(info.get("total_fail_cost", 0.0)),
            "total_stockout_cost": float(info.get("total_stockout_cost", 0.0)),
        }
        for aid, plant_id in env_factory._env.agent_id_to_plant_id.items():
            plant_info = info["plant_infos"][plant_id]
            row[f"agent_{aid}_label"] = f"{local_label_prefix}_{plant_id}"
            row[f"agent_{aid}_reward"] = float(info["plant_rewards"][plant_id])
            row[f"agent_{aid}_gross_profit"] = float(plant_info.get("gross_profit", plant_info.get("profit", 0.0)))
            row[f"agent_{aid}_pm_cost"] = float(plant_info.get("pm_cost", 0.0))
            row[f"agent_{aid}_fail_cost"] = float(plant_info.get("fail_cost", 0.0))
            row[f"agent_{aid}_hi_penalty"] = float(plant_info.get("hi_penalty", 0.0))
            row[f"agent_{aid}_valid_actions"] = tuple(int(a) for a in valid[aid])
        rows.append(row)
    return rows, valid


def _summary_lines(
    case_name: str,
    root_path: Path,
    shared_hi_repo_root: Path | None,
    split_name: str,
    valid: dict[int, list[int]],
    rows_df: pd.DataFrame,
    equilibria_df: pd.DataFrame,
) -> str:
    best_global = rows_df.sort_values("global_reward", ascending=False).iloc[0]
    lines = [
        f"# EXACT_STAGE_NASH_{case_name.upper().replace(' ', '_')}",
        "",
        "## Scope",
        f"- Game object: exact finite one-step stage game induced by the real simulator at the audited trigger state for {case_name}.",
        "- Equilibrium notion: exact pure-strategy Nash equilibrium under exhaustive profile enumeration.",
        "- Important boundary: this is exact for the enumerated stage game only. It is not an exact Nash equilibrium certificate for the full continuous-state, long-horizon stochastic game.",
        "",
        "## Inputs",
        f"- Root path: `{root_path}`",
        f"- Shared HI repo root: `{shared_hi_repo_root}`" if shared_hi_repo_root is not None else "- Shared HI repo root: `None`",
        f"- HI split used: `{split_name}`",
        f"- Valid action counts: `{ {int(k): len(v) for k, v in valid.items()} }`",
        f"- Enumerated profiles: `{len(rows_df)}`",
        "",
        "## Exact Pure Nash Result",
        f"- Number of exact pure Nash equilibria: `{len(equilibria_df)}`",
    ]
    if not equilibria_df.empty:
        for idx, row in equilibria_df.iterrows():
            lines.append(
                f"- Equilibrium {idx + 1}: action={tuple(int(x) for x in row['joint_action'])}, global_reward={float(row['global_reward']):.6f}"
            )
    else:
        lines.append("- No exact pure-strategy Nash equilibrium was found in the enumerated stage game.")
    lines.extend(
        [
            "",
            "## Welfare-Maximizing Stage Profile",
            f"- Action: `{tuple(int(x) for x in best_global['joint_action'])}`",
            f"- Global reward: `{float(best_global['global_reward']):.6f}`",
            "",
            "## Equilibrium Table",
            "",
            equilibria_df.to_markdown(index=False) if not equilibria_df.empty else "_No pure equilibrium rows._",
        ]
    )
    return "\n".join(lines)


def _case1_env():
    timestamp = core.now_timestamp()
    run_dir = core.ensure_dir(core.OUTPUT_ROOT / timestamp / "exact_stage_nash_case1_tmp")
    runtime = case2_mod.load_case2_runtime(case1_mod.resolve_case1_root(), run_dir / "figures")
    payload = case2_mod.load_case2_payload(case1_mod.resolve_shared_hi_repo_root())
    hi_repo = payload["hi_repo"]
    split_name, hi_triplet = case2_mod.first_nonempty_triplet(hi_repo)
    env_cfg = case1_mod.default_case1_env_cfg()
    process_model = runtime["load_process_model"](str(case1_mod.resolve_case1_root() / "process_model_best_group"))
    env = case2_mod.FixedTripletCTDEEnv(
        runtime=runtime,
        env_cfg=env_cfg,
        process_model=process_model,
        hi_triplet=hi_triplet,
        business_profile="aggressive",
        base_seed=3031,
    )
    return env, split_name


def _case2_env():
    timestamp = core.now_timestamp()
    run_dir = core.ensure_dir(core.OUTPUT_ROOT / timestamp / "exact_stage_nash_case2_tmp")
    runtime = case2_mod.load_case2_runtime(case2_mod.resolve_case2_root(), run_dir / "figures")
    payload = case2_mod.load_case2_payload(case1_mod.resolve_shared_hi_repo_root())
    hi_repo = payload["hi_repo"]
    split_name, hi_triplet = case2_mod.first_nonempty_triplet(hi_repo)
    env_cfg = case2_mod.default_env_cfg()
    process_model = runtime["load_process_model"](str(case2_mod.resolve_case2_root() / "process_model_best_group"))
    env = case2_mod.FixedTripletCTDEEnv(
        runtime=runtime,
        env_cfg=env_cfg,
        process_model=process_model,
        hi_triplet=hi_triplet,
        business_profile="aggressive",
        base_seed=3032,
    )
    return env, split_name


def _write_case_outputs(
    case_name: str,
    rows: list[dict[str, Any]],
    equilibria: list[dict[str, Any]],
    split_name: str,
    valid: dict[int, list[int]],
    root_path: Path,
    shared_hi_repo_root: Path | None,
) -> dict[str, Any]:
    timestamp = core.now_timestamp()
    slug = case_name.lower().replace(" ", "_")
    run_dir = core.ensure_dir(core.OUTPUT_ROOT / timestamp / f"exact_stage_nash_{slug}")
    rows_df = pd.DataFrame(rows)
    eq_df = pd.DataFrame(equilibria)
    csv_path = core.CODE_DIR / f"exact_stage_nash_{slug}_profiles.csv"
    eq_path = core.CODE_DIR / f"exact_stage_nash_{slug}_equilibria.csv"
    report_path = core.CODE_DIR / f"EXACT_STAGE_NASH_{slug.upper()}_REPORT.md"
    run_csv = run_dir / f"exact_stage_nash_{slug}_profiles.csv"
    run_eq = run_dir / f"exact_stage_nash_{slug}_equilibria.csv"
    run_report = run_dir / f"EXACT_STAGE_NASH_{slug.upper()}_REPORT.md"
    rows_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    rows_df.to_csv(run_csv, index=False, encoding="utf-8-sig")
    eq_df.to_csv(eq_path, index=False, encoding="utf-8-sig")
    eq_df.to_csv(run_eq, index=False, encoding="utf-8-sig")
    report_text = _summary_lines(
        case_name=case_name,
        root_path=root_path,
        shared_hi_repo_root=shared_hi_repo_root,
        split_name=split_name,
        valid=valid,
        rows_df=rows_df,
        equilibria_df=eq_df,
    )
    core.write_text(report_path, report_text)
    core.write_text(run_report, report_text)
    return {
        "run_dir": str(run_dir),
        "profiles_csv": str(csv_path),
        "equilibria_csv": str(eq_path),
        "report": str(report_path),
        "num_profiles": int(len(rows_df)),
        "num_pure_equilibria": int(len(eq_df)),
    }


def run_exact_stage_nash_audit() -> dict[str, Any]:
    case1_env, case1_split = _case1_env()
    case1_rows, case1_valid = _stage_rows_from_env(case1_env, "Plant")
    case1_eq = _find_exact_pure_nash(case1_rows, n_agents=len(case1_valid))
    case1_out = _write_case_outputs(
        case_name="case1",
        rows=case1_rows,
        equilibria=case1_eq,
        split_name=case1_split,
        valid=case1_valid,
        root_path=case1_mod.resolve_case1_root(),
        shared_hi_repo_root=case1_mod.resolve_shared_hi_repo_root(),
    )

    case2_env, case2_split = _case2_env()
    case2_rows, case2_valid = _stage_rows_from_env(case2_env, "Aircraft")
    case2_eq = _find_exact_pure_nash(case2_rows, n_agents=len(case2_valid))
    case2_out = _write_case_outputs(
        case_name="case2",
        rows=case2_rows,
        equilibria=case2_eq,
        split_name=case2_split,
        valid=case2_valid,
        root_path=case2_mod.resolve_case2_root(),
        shared_hi_repo_root=case1_mod.resolve_shared_hi_repo_root(),
    )
    return {"case1": case1_out, "case2": case2_out}


def main() -> int:
    try:
        payload = run_exact_stage_nash_audit()
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        print("EXACT_STAGE_NASH_AUDIT_FAILED")
        print(type(exc).__name__, str(exc))
        print(traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
