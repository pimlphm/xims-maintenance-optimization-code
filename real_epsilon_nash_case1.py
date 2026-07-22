from __future__ import annotations

import json
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import predictive_loop_core as core
import real_epsilon_nash_case2 as common


CASE1_FALLBACK_ROOTS = [
    Path(r"<TEP_CASE_DIR>"),
]

SHARED_HI_REPO_ROOTS = [
    Path(r"<CASE2_ASCII_DIR>"),
    Path(r"<NGAFID_DATA_DIR>"),
    Path(r"<NGAFID_DATA_DIR>"),
]


def resolve_case1_root() -> Path:
    config = core.load_config()
    runtime_path = (
        config.get("runtime_paths", {}).get("case1_source")
        if isinstance(config.get("runtime_paths"), dict)
        else None
    )
    candidates: list[Path] = []
    if runtime_path:
        candidates.append(Path(str(runtime_path)))
    candidates.extend(CASE1_FALLBACK_ROOTS)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Could not resolve a usable Case 1 root directory.")


def resolve_shared_hi_repo_root() -> Path:
    config = core.load_config()
    runtime_path = (
        config.get("runtime_paths", {}).get("case2_source")
        if isinstance(config.get("runtime_paths"), dict)
        else None
    )
    candidates: list[Path] = []
    if runtime_path:
        candidates.append(Path(str(runtime_path)))
    candidates.extend(SHARED_HI_REPO_ROOTS)
    for candidate in candidates:
        if candidate.exists() and (candidate / "hi_repo_env234_group.pkl").exists():
            return candidate
    raise FileNotFoundError("Could not resolve a usable shared HI repository root.")


def default_case1_env_cfg() -> dict[str, Any]:
    cfg = common.default_env_cfg()
    cfg.update(
        {
            "request_threshold": 0.75,
            "max_steps": 160,
            "business_profile": "aggressive",
        }
    )
    return cfg


def run_real_epsilon_nash_case1(
    base_train_episodes: int = 12,
    br_train_episodes: int = 18,
    eval_episodes: int = 6,
    business_profile: str = "aggressive",
) -> dict[str, Any]:
    timestamp = core.now_timestamp()
    run_dir = core.ensure_dir(core.OUTPUT_ROOT / timestamp / "real_epsilon_nash_case1")
    figures_dir = core.ensure_dir(run_dir / "figures")
    case1_root = resolve_case1_root()
    shared_hi_repo_root = resolve_shared_hi_repo_root()
    runtime = common.load_case2_runtime(case1_root, figures_dir)
    payload = common.load_case2_payload(shared_hi_repo_root)
    hi_repo = payload["hi_repo"]
    split_name, hi_triplet = common.first_nonempty_triplet(hi_repo)

    env_cfg = default_case1_env_cfg()
    env_cfg["business_profile"] = business_profile

    process_model = runtime["load_process_model"](str(case1_root / "process_model_best_group"))
    train_env = common.FixedTripletCTDEEnv(
        runtime=runtime,
        env_cfg=env_cfg,
        process_model=process_model,
        hi_triplet=hi_triplet,
        business_profile=business_profile,
        base_seed=2027,
    )
    base_policy, mixer = common.build_qmix_policy(runtime, train_env)
    runtime["verbose"] = 1
    base_stats = runtime["train_ctde_with_rhymerl"](
        env=train_env,
        policy=base_policy,
        mixer=mixer,
        num_episodes=int(base_train_episodes),
        max_steps_per_episode=train_env.max_steps,
        buffer_capacity=80_000,
        batch_size=128,
        min_buffer_size=256,
        lr=5e-4,
        gamma=0.99,
        eps_start=1.0,
        eps_end=0.12,
        eps_decay_steps=12_000,
        target_update_interval=500,
        seed=2027,
        save_best_path=None,
        use_action_mask=True,
        n_steps=3,
    )
    base_prefix = run_dir / "qmix_base_policy"
    common.save_qmix_policy(base_policy, mixer, base_prefix)

    (
        base_mean_utility,
        base_mean_reward,
        base_fail_cost,
        base_pm_cost,
        base_global_reward,
    ) = common.evaluate_joint_policy(
        train_env,
        base_policy,
        n_episodes=int(eval_episodes),
        epsilon=0.0,
    )

    rows: list[dict[str, Any]] = []
    for agent_id in range(len(train_env.plant_ids)):
        br_prefix = run_dir / f"best_response_agent_{agent_id}"
        br_agent = common.train_best_response_agent(
            runtime=runtime,
            env_cfg=env_cfg,
            process_model=process_model,
            hi_triplet=hi_triplet,
            base_policy=base_policy,
            target_agent_id=agent_id,
            episodes=int(br_train_episodes),
            seed=4040 + agent_id,
            save_prefix=br_prefix,
        )
        mixed_policy = common.MixedJointPolicy(
            base_policy=base_policy,
            br_agent=br_agent,
            target_agent_id=agent_id,
        )
        (
            br_mean_utility,
            br_mean_reward,
            br_fail_cost,
            br_pm_cost,
            br_global_reward,
        ) = common.evaluate_joint_policy(
            train_env,
            mixed_policy,
            n_episodes=int(eval_episodes),
            epsilon=0.0,
        )
        rows.append(
            {
                "agent_id": agent_id,
                "label": f"Plant_{train_env.plant_ids[agent_id]}",
                "base_mean_utility": base_mean_utility[agent_id],
                "br_mean_utility": br_mean_utility[agent_id],
                "utility_gain": br_mean_utility[agent_id] - base_mean_utility[agent_id],
                "base_mean_reward": base_mean_reward[agent_id],
                "br_mean_reward": br_mean_reward[agent_id],
                "base_mean_fail_cost": base_fail_cost[agent_id],
                "br_mean_fail_cost": br_fail_cost[agent_id],
                "base_mean_pm_cost": base_pm_cost[agent_id],
                "br_mean_pm_cost": br_pm_cost[agent_id],
                "base_global_reward_mean": base_global_reward,
                "br_global_reward_mean": br_global_reward,
            }
        )

    results_df = pd.DataFrame(rows).sort_values("agent_id").reset_index(drop=True)
    epsilon_nash = (
        float(np.maximum(results_df["utility_gain"], 0.0).max()) if not results_df.empty else 0.0
    )
    tolerance = (
        0.05 * float(np.median(np.abs(results_df["base_mean_utility"])))
        if not results_df.empty
        else 0.0
    )
    stability_rate = (
        float(np.mean(results_df["utility_gain"] <= tolerance)) if not results_df.empty else 1.0
    )
    most_unstable = (
        results_df.sort_values("utility_gain", ascending=False).iloc[0] if not results_df.empty else None
    )

    csv_path = core.CODE_DIR / "real_epsilon_nash_case1_results.csv"
    report_path = core.CODE_DIR / "REAL_EPSILON_NASH_CASE1_REPORT.md"
    fig_path = core.CODE_DIR / "fig_real_epsilon_nash_case1.png"
    run_csv = run_dir / "real_epsilon_nash_case1_results.csv"
    run_report = run_dir / "REAL_EPSILON_NASH_CASE1_REPORT.md"
    run_fig = run_dir / "fig_real_epsilon_nash_case1.png"

    results_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    results_df.to_csv(run_csv, index=False, encoding="utf-8-sig")
    common.plot_real_epsilon_nash(results_df, fig_path)
    common.plot_real_epsilon_nash(results_df, run_fig)

    report_lines = [
        "# REAL_EPSILON_NASH_CASE1_REPORT",
        "",
        "## Scope",
        "- Case evaluated: Case 1 multi-plant CTDE game reconstructed from the notebook runtime, the Case 1 process model, and the shared HI repository used by the notebook benchmark pipeline.",
        "- Optimization type: constrained single-agent best-response training against a frozen QMIX base policy.",
        "- Feasibility discipline: all deviations are selected through the same valid-action mask used by the environment.",
        "- Important boundary: this is a real trained best-response epsilon-Nash audit, but it is still empirical because the best response is approximated with function approximation and finite training episodes.",
        "- Interpretation boundary: the original notebook's reported Case 1 primary benchmark is single-agent DQN. This audit upgrades Case 1 into the notebook's available multi-plant CTDE game so a genuine Nash-style deviation test becomes well-defined.",
        "",
        "## Run Setup",
        f"- Case 1 root: `{case1_root}`",
        f"- Shared HI repo root: `{shared_hi_repo_root}`",
        f"- HI split used: `{split_name}`",
        f"- Business profile: `{business_profile}`",
        f"- Base QMIX training episodes: {int(base_train_episodes)}",
        f"- Best-response training episodes per agent: {int(br_train_episodes)}",
        f"- Evaluation episodes per policy: {int(eval_episodes)}",
        "",
        "## Epsilon-Nash Result",
        f"- Empirical epsilon_Nash: {epsilon_nash:.3f}",
        f"- Stability tolerance: {tolerance:.3f}",
        f"- Nash stability rate: {stability_rate:.3f}",
    ]
    if most_unstable is not None:
        report_lines.extend(
            [
                f"- Most unstable agent: `{most_unstable['label']}`",
                f"- Largest trained best-response gain: {float(most_unstable['utility_gain']):.3f}",
                "",
            ]
        )
    report_lines.extend(
        [
            "## Agent Results",
            "",
            results_df.to_markdown(index=False),
            "",
            "## Interpretation",
            "- If an agent's best-response gain is near zero, the frozen joint policy is locally stable for that plant under the current feasibility shield and ledger utility.",
            "- If the gain is materially positive, that plant retains an incentive to deviate after genuine unilateral optimization.",
            "- This is a true multi-agent Case 1 deviation audit, stronger than the earlier proxy stepwise no-maint comparison.",
        ]
    )
    core.write_text(report_path, "\n".join(report_lines))
    core.write_text(run_report, "\n".join(report_lines))

    return {
        "run_dir": str(run_dir),
        "case1_root": str(case1_root),
        "shared_hi_repo_root": str(shared_hi_repo_root),
        "hi_split": split_name,
        "base_qmix_best_return": float(base_stats.get("best_return", np.nan)),
        "epsilon_nash": epsilon_nash,
        "tolerance": tolerance,
        "stability_rate": stability_rate,
        "canonical_csv": str(csv_path),
        "canonical_report": str(report_path),
        "canonical_figure": str(fig_path),
        "run_csv": str(run_csv),
        "run_report": str(run_report),
        "run_figure": str(run_fig),
    }


def main() -> int:
    try:
        payload = run_real_epsilon_nash_case1()
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        print("REAL_EPSILON_NASH_CASE1_FAILED")
        print(type(exc).__name__, str(exc))
        print(traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
