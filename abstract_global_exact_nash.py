from __future__ import annotations

import contextlib
import io
import itertools
import json
import traceback
import warnings
from dataclasses import dataclass
from fractions import Fraction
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
import real_epsilon_nash_case2 as common


warnings.filterwarnings("ignore", category=FutureWarning)


STATE_ORDER = ["stable", "due", "pressure", "critical"]
STATE_DESCRIPTIONS = {
    "stable": "No active request flags and no operational pressure.",
    "due": "Maintenance request zone is active, but backlog/budget pressure is still moderate.",
    "pressure": "Operational stress is active via backlog accumulation or maintenance budget tightening.",
    "critical": "Failure-near or down-state regime with immediate reliability danger.",
}
MACRO_ACTION_LABELS = {
    0: "wait",
    1: "service",
}
MACRO_ACTION_DESCRIPTIONS = {
    0: "Ground to raw action 0 (no maintenance).",
    1: "Ground to the strongest currently valid maintenance action on the weakest component.",
}


@dataclass(frozen=True)
class ShockRegime:
    name: str
    probability: Fraction
    z_value: float


SHOCK_REGIMES = [
    ShockRegime(name="low", probability=Fraction(1, 4), z_value=-1.0),
    ShockRegime(name="mid", probability=Fraction(1, 2), z_value=0.0),
    ShockRegime(name="high", probability=Fraction(1, 4), z_value=1.0),
]


@dataclass(frozen=True)
class TransitionSample:
    shock_name: str
    probability: Fraction
    next_state: str
    rewards: tuple[float, float, float]
    raw_actions: tuple[int, int, int]
    metrics_before: dict[str, float]
    metrics_after: dict[str, float]


@dataclass
class CaseRuntime:
    case_name: str
    root_path: Path
    shared_hi_root: Path
    runtime: dict[str, Any]
    process_model: Any
    env_cfg: dict[str, Any]
    hi_triplet: tuple[np.ndarray, np.ndarray, np.ndarray]
    business_profile: str
    base_seed: int

    def build_env(self) -> common.FixedTripletCTDEEnv:
        with contextlib.redirect_stdout(io.StringIO()):
            env = common.FixedTripletCTDEEnv(
                runtime=self.runtime,
                env_cfg=self.env_cfg,
                process_model=self.process_model,
                hi_triplet=self.hi_triplet,
                business_profile=self.business_profile,
                base_seed=self.base_seed,
            )
        return env


_CASE_RUNTIME_CACHE: dict[str, CaseRuntime] = {}


class RegimeRNG:
    """
    Deterministic finite-support shock injector.

    The real environment calls `rng.normal(mean, std)` for:
    - local customer demand
    - each component's degradation noise

    We replace the continuous normal draw with a three-point regime:
    mean + z * std, z in {-1, 0, +1}, with rational probabilities.
    """

    def __init__(self, z_value: float) -> None:
        self.z_value = float(z_value)

    def normal(self, mean: float = 0.0, std: float = 1.0, size=None):
        mean_arr = np.asarray(mean, dtype=np.float64)
        std_arr = np.asarray(std, dtype=np.float64)
        value = mean_arr + self.z_value * std_arr
        if size is not None:
            return np.full(size, value, dtype=np.float32)
        return float(np.asarray(value).reshape(()))


def _ascii_case2_root() -> Path | None:
    candidate = Path(r"<CASE2_ASCII_DIR>")
    if candidate.exists() and (candidate / "process_model_best_group.weights.h5").exists():
        return candidate
    return None


def _resolve_case2_root_prefer_ascii() -> Path:
    ascii_root = _ascii_case2_root()
    if ascii_root is not None:
        return ascii_root
    return common.resolve_case2_root()


def _resolve_shared_hi_root_prefer_ascii() -> Path:
    ascii_root = _ascii_case2_root()
    if ascii_root is not None and (ascii_root / "hi_repo_env234_group.pkl").exists():
        return ascii_root
    return case1_mod.resolve_shared_hi_repo_root()


def _load_case_runtime(case_name: str) -> CaseRuntime:
    if case_name in _CASE_RUNTIME_CACHE:
        return _CASE_RUNTIME_CACHE[case_name]

    shared_hi_root = _resolve_shared_hi_root_prefer_ascii()
    business_profile = "aggressive"
    if case_name == "case1":
        root_path = case1_mod.resolve_case1_root()
        env_cfg = case1_mod.default_case1_env_cfg()
        base_seed = 9601
    elif case_name == "case2":
        root_path = _resolve_case2_root_prefer_ascii()
        env_cfg = common.default_env_cfg()
        base_seed = 9602
    else:
        raise ValueError(f"Unsupported case name: {case_name}")

    figures_dir = core.ensure_dir(core.OUTPUT_ROOT / "tmp_abstract_exact" / case_name / "figures")
    with contextlib.redirect_stdout(io.StringIO()):
        runtime = common.load_case2_runtime(root_path, figures_dir)
        payload = common.load_case2_payload(shared_hi_root)
        _split_name, hi_triplet = common.first_nonempty_triplet(payload["hi_repo"])
        process_model = runtime["load_process_model"](str(root_path / "process_model_best_group"))

    case_runtime = CaseRuntime(
        case_name=case_name,
        root_path=root_path,
        shared_hi_root=shared_hi_root,
        runtime=runtime,
        process_model=process_model,
        env_cfg=env_cfg,
        hi_triplet=hi_triplet,
        business_profile=business_profile,
        base_seed=base_seed,
    )
    _CASE_RUNTIME_CACHE[case_name] = case_runtime
    return case_runtime


def state_metrics(env: common.FixedTripletCTDEEnv) -> dict[str, float]:
    base = env._env
    min_hi = min(float(np.min(base.plants[pid].health)) for pid in env.plant_ids)
    mean_hi = float(np.mean([float(np.mean(base.plants[pid].health)) for pid in env.plant_ids]))
    request_count = float(sum(int(np.sum(base.plants[pid].request_flags)) for pid in env.plant_ids))
    backlog_total = float(sum(float(base.plants[pid].backlog) for pid in env.plant_ids))
    budget_ratio = float(
        max(
            float(base.plants[pid].maint_times_used) / max(1.0, float(base.plants[pid].max_maint_times))
            for pid in env.plant_ids
        )
    )
    any_fail = float(
        any(
            bool(np.any(base.plants[pid].failed)) or bool(np.any(base.plants[pid].down_remaining > 0))
            for pid in env.plant_ids
        )
    )
    return {
        "min_hi": min_hi,
        "mean_hi": mean_hi,
        "request_count": request_count,
        "backlog_total": backlog_total,
        "budget_ratio": budget_ratio,
        "any_fail": any_fail,
    }


def classify_state(metrics: dict[str, float], env: common.FixedTripletCTDEEnv) -> str:
    plant0 = env._env.plants[env.plant_ids[0]]
    failure_threshold = float(plant0.failure_threshold)
    request_threshold = float(plant0.request_threshold)
    critical_hi = failure_threshold + 0.08
    backlog_threshold = sum(float(env._env.plants[pid].demand_mean) for pid in env.plant_ids) * 0.12

    if bool(metrics["any_fail"]) or float(metrics["min_hi"]) <= critical_hi:
        return "critical"
    if float(metrics["backlog_total"]) > backlog_threshold or float(metrics["budget_ratio"]) >= 0.60:
        return "pressure"
    if float(metrics["request_count"]) > 0.0 or float(metrics["min_hi"]) <= request_threshold:
        return "due"
    return "stable"


def _decode_raw_action(plant, raw_action: int) -> tuple[int | None, int | None]:
    if raw_action == 0:
        return None, None
    idx = int(raw_action) - 1
    comp = idx // len(plant.maint_levels)
    level_idx = idx % len(plant.maint_levels)
    return int(comp), int(level_idx)


def ground_macro_action(plant, macro_action: int) -> int:
    valid_actions = [int(a) for a in plant.valid_actions()]
    if macro_action == 0 or not valid_actions:
        return 0

    candidate_actions = [int(a) for a in valid_actions if int(a) != 0]
    if not candidate_actions:
        return 0

    scored: list[tuple[float, int, int]] = []
    for raw_action in candidate_actions:
        comp, level_idx = _decode_raw_action(plant, raw_action)
        assert comp is not None and level_idx is not None
        scored.append((float(plant.health[comp]), -int(level_idx), int(raw_action)))
    scored.sort()
    return int(scored[0][2])


def _trace_state(case_runtime: CaseRuntime, trace: list[tuple[tuple[int, int, int], str]]) -> common.FixedTripletCTDEEnv:
    env = case_runtime.build_env()
    for macro_joint_action, shock_name in trace:
        shock = next(item for item in SHOCK_REGIMES if item.name == shock_name)
        _apply_one_real_step(env, macro_joint_action, shock)
    return env


def _apply_one_real_step(
    env: common.FixedTripletCTDEEnv,
    macro_joint_action: tuple[int, int, int],
    shock: ShockRegime,
) -> tuple[tuple[int, int, int], dict[str, Any]]:
    base = env._env
    raw_joint_actions: list[int] = []
    old_rngs: dict[int, Any] = {}

    for agent_id, plant_id in base.agent_id_to_plant_id.items():
        plant = base.plants[plant_id]
        old_rngs[plant_id] = plant.rng
        plant.rng = RegimeRNG(shock.z_value)
        raw_joint_actions.append(ground_macro_action(plant, int(macro_joint_action[agent_id])))

    try:
        _next_obs, _next_state, _global_reward, _done, info = env.step(tuple(raw_joint_actions))
    finally:
        for plant_id, old_rng in old_rngs.items():
            base.plants[plant_id].rng = old_rng
    return tuple(int(a) for a in raw_joint_actions), info


def rationalize_float(value: float, digits: int = 6) -> sp.Rational:
    return sp.Rational(f"{float(value):.{int(digits)}f}")


def _reachable_state_order(states: list[str]) -> list[str]:
    rank = {name: idx for idx, name in enumerate(STATE_ORDER)}
    return sorted(states, key=lambda item: rank[item])


def _strategy_label(strategy: tuple[int, ...], states: list[str]) -> str:
    parts = [f"{state}:{MACRO_ACTION_LABELS[int(action)]}" for state, action in zip(states, strategy)]
    return " | ".join(parts)


def _discover_abstract_game(case_runtime: CaseRuntime) -> dict[str, Any]:
    init_env = case_runtime.build_env()
    initial_metrics = state_metrics(init_env)
    initial_state = classify_state(initial_metrics, init_env)

    traces: dict[str, list[tuple[tuple[int, int, int], str]]] = {initial_state: []}
    metrics_by_state: dict[str, dict[str, float]] = {initial_state: initial_metrics}
    queue = [initial_state]
    macro_joint_actions = list(itertools.product([0, 1], repeat=3))
    transition_samples: dict[tuple[str, tuple[int, int, int]], list[TransitionSample]] = {}

    while queue:
        state_name = queue.pop(0)
        trace = traces[state_name]
        for macro_joint_action in macro_joint_actions:
            samples: list[TransitionSample] = []
            for shock in SHOCK_REGIMES:
                concrete_env = _trace_state(case_runtime, trace)
                metrics_before = state_metrics(concrete_env)
                raw_joint_actions, info = _apply_one_real_step(concrete_env, macro_joint_action, shock)
                metrics_after = state_metrics(concrete_env)
                next_state = classify_state(metrics_after, concrete_env)
                rewards = tuple(
                    float(info["plant_rewards"][plant_id]) for plant_id in concrete_env.plant_ids
                )
                samples.append(
                    TransitionSample(
                        shock_name=shock.name,
                        probability=shock.probability,
                        next_state=next_state,
                        rewards=rewards,
                        raw_actions=raw_joint_actions,
                        metrics_before=metrics_before,
                        metrics_after=metrics_after,
                    )
                )
                if next_state not in traces:
                    traces[next_state] = trace + [(tuple(int(a) for a in macro_joint_action), shock.name)]
                    metrics_by_state[next_state] = metrics_after
                    queue.append(next_state)
            transition_samples[(state_name, tuple(int(a) for a in macro_joint_action))] = samples

    states = _reachable_state_order(list(traces.keys()))
    return {
        "initial_state": initial_state,
        "states": states,
        "traces": traces,
        "metrics_by_state": metrics_by_state,
        "transition_samples": transition_samples,
        "macro_joint_actions": macro_joint_actions,
    }


def _build_rational_kernel(case_runtime: CaseRuntime, discovered: dict[str, Any]) -> dict[str, Any]:
    states: list[str] = discovered["states"]
    state_to_index = {state: idx for idx, state in enumerate(states)}
    transition_samples: dict[tuple[str, tuple[int, int, int]], list[TransitionSample]] = discovered["transition_samples"]
    macro_joint_actions: list[tuple[int, int, int]] = discovered["macro_joint_actions"]

    expected_transitions: dict[tuple[str, tuple[int, int, int]], dict[str, Fraction]] = {}
    expected_rewards: dict[tuple[str, tuple[int, int, int]], tuple[sp.Rational, sp.Rational, sp.Rational]] = {}

    for state_name in states:
        for macro_joint_action in macro_joint_actions:
            transition_prob: dict[str, Fraction] = {state: Fraction(0, 1) for state in states}
            reward_acc = [sp.Rational(0), sp.Rational(0), sp.Rational(0)]
            for sample in transition_samples[(state_name, macro_joint_action)]:
                transition_prob[sample.next_state] += sample.probability
                for agent_id in range(3):
                    reward_acc[agent_id] += sp.Rational(sample.probability.numerator, sample.probability.denominator) * rationalize_float(
                        sample.rewards[agent_id]
                    )
            expected_transitions[(state_name, macro_joint_action)] = transition_prob
            expected_rewards[(state_name, macro_joint_action)] = tuple(sp.simplify(item) for item in reward_acc)

    return {
        "states": states,
        "state_to_index": state_to_index,
        "expected_transitions": expected_transitions,
        "expected_rewards": expected_rewards,
    }


def enumerate_stationary_strategies(states: list[str]) -> list[tuple[int, ...]]:
    return [tuple(int(a) for a in strategy) for strategy in itertools.product([0, 1], repeat=len(states))]


def _policy_profile_values(
    states: list[str],
    initial_state: str,
    profile: tuple[int, int, int],
    strategies: list[tuple[int, ...]],
    kernel: dict[str, Any],
    discount: Fraction,
) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
    state_to_index: dict[str, int] = kernel["state_to_index"]
    expected_transitions = kernel["expected_transitions"]
    expected_rewards = kernel["expected_rewards"]
    initial_index = state_to_index[initial_state]

    transition_matrix = [[sp.Rational(0) for _ in states] for _ in states]
    reward_vectors = [[sp.Rational(0) for _ in states] for _ in range(3)]

    for state_name in states:
        state_idx = state_to_index[state_name]
        macro_joint_action = tuple(
            int(strategies[profile[player_id]][state_idx]) for player_id in range(3)
        )
        transition_prob = expected_transitions[(state_name, macro_joint_action)]
        reward_triplet = expected_rewards[(state_name, macro_joint_action)]
        for next_state, probability in transition_prob.items():
            transition_matrix[state_idx][state_to_index[next_state]] = sp.Rational(
                probability.numerator,
                probability.denominator,
            )
        for agent_id in range(3):
            reward_vectors[agent_id][state_idx] = reward_triplet[agent_id]

    beta = sp.Rational(discount.numerator, discount.denominator)
    matrix_p = sp.Matrix(transition_matrix)
    identity = sp.eye(len(states))
    values: list[sp.Expr] = []
    for agent_id in range(3):
        reward_vec = sp.Matrix(reward_vectors[agent_id])
        value_vec = (identity - beta * matrix_p).LUsolve(reward_vec)
        values.append(sp.simplify(value_vec[initial_index]))
    return tuple(values)  # type: ignore[return-value]


def find_exact_pure_stationary_nash(
    states: list[str],
    initial_state: str,
    kernel: dict[str, Any],
    discount: Fraction = Fraction(99, 100),
) -> dict[str, Any]:
    strategies = enumerate_stationary_strategies(states)
    profile_values: dict[tuple[int, int, int], tuple[sp.Expr, sp.Expr, sp.Expr]] = {}

    for profile in itertools.product(range(len(strategies)), repeat=3):
        profile_values[tuple(int(x) for x in profile)] = _policy_profile_values(
            states=states,
            initial_state=initial_state,
            profile=tuple(int(x) for x in profile),
            strategies=strategies,
            kernel=kernel,
            discount=discount,
        )

    equilibria: list[dict[str, Any]] = []
    for profile, utilities in profile_values.items():
        is_equilibrium = True
        unilateral_gains = [sp.Rational(0), sp.Rational(0), sp.Rational(0)]
        for agent_id in range(3):
            baseline = utilities[agent_id]
            best_utility = baseline
            for alt_strategy_idx in range(len(strategies)):
                alt_profile = list(profile)
                alt_profile[agent_id] = int(alt_strategy_idx)
                alt_value = profile_values[tuple(alt_profile)][agent_id]
                if float(sp.N(alt_value - best_utility, 30)) > 1e-9:
                    best_utility = alt_value
            unilateral_gains[agent_id] = sp.simplify(best_utility - baseline)
            if float(sp.N(unilateral_gains[agent_id], 30)) > 1e-9:
                is_equilibrium = False
                break
        if is_equilibrium:
            equilibria.append(
                {
                    "profile": profile,
                    "utilities": utilities,
                    "strategies": [strategies[int(idx)] for idx in profile],
                    "unilateral_gains": tuple(unilateral_gains),
                }
            )

    return {
        "strategies": strategies,
        "profile_values": profile_values,
        "equilibria": equilibria,
    }


def _state_rows(case_name: str, discovered: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for state_name in discovered["states"]:
        metrics = discovered["metrics_by_state"][state_name]
        rows.append(
            {
                "case_name": case_name,
                "state_name": state_name,
                "state_description": STATE_DESCRIPTIONS[state_name],
                "trace_length": len(discovered["traces"][state_name]),
                "min_hi": metrics["min_hi"],
                "mean_hi": metrics["mean_hi"],
                "request_count": metrics["request_count"],
                "backlog_total": metrics["backlog_total"],
                "budget_ratio": metrics["budget_ratio"],
                "any_fail": metrics["any_fail"],
            }
        )
    return pd.DataFrame(rows)


def _transition_rows(case_name: str, discovered: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (state_name, macro_joint_action), samples in discovered["transition_samples"].items():
        for sample in samples:
            rows.append(
                {
                    "case_name": case_name,
                    "state_name": state_name,
                    "macro_joint_action": tuple(int(a) for a in macro_joint_action),
                    "macro_joint_action_label": " | ".join(
                        f"A{aid}:{MACRO_ACTION_LABELS[int(action)]}"
                        for aid, action in enumerate(macro_joint_action)
                    ),
                    "shock_name": sample.shock_name,
                    "shock_probability": float(sample.probability),
                    "raw_joint_action": tuple(int(a) for a in sample.raw_actions),
                    "next_state": sample.next_state,
                    "agent_0_reward": sample.rewards[0],
                    "agent_1_reward": sample.rewards[1],
                    "agent_2_reward": sample.rewards[2],
                    "before_min_hi": sample.metrics_before["min_hi"],
                    "after_min_hi": sample.metrics_after["min_hi"],
                    "before_backlog_total": sample.metrics_before["backlog_total"],
                    "after_backlog_total": sample.metrics_after["backlog_total"],
                }
            )
    return pd.DataFrame(rows)


def _expected_kernel_rows(case_name: str, discovered: dict[str, Any], kernel: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (state_name, macro_joint_action), transition_prob in kernel["expected_transitions"].items():
        reward_triplet = kernel["expected_rewards"][(state_name, macro_joint_action)]
        for next_state, probability in transition_prob.items():
            if probability == 0:
                continue
            rows.append(
                {
                    "case_name": case_name,
                    "state_name": state_name,
                    "macro_joint_action": tuple(int(a) for a in macro_joint_action),
                    "macro_joint_action_label": " | ".join(
                        f"A{aid}:{MACRO_ACTION_LABELS[int(action)]}"
                        for aid, action in enumerate(macro_joint_action)
                    ),
                    "next_state": next_state,
                    "transition_probability": f"{probability.numerator}/{probability.denominator}",
                    "transition_probability_value": float(probability),
                    "expected_agent_0_reward": float(sp.N(reward_triplet[0], 20)),
                    "expected_agent_1_reward": float(sp.N(reward_triplet[1], 20)),
                    "expected_agent_2_reward": float(sp.N(reward_triplet[2], 20)),
                    "expected_agent_0_reward_expr": sp.sstr(reward_triplet[0]),
                    "expected_agent_1_reward_expr": sp.sstr(reward_triplet[1]),
                    "expected_agent_2_reward_expr": sp.sstr(reward_triplet[2]),
                }
            )
    return pd.DataFrame(rows)


def _equilibrium_rows(
    case_name: str,
    states: list[str],
    equilibrium_result: dict[str, Any],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for eq_index, equilibrium in enumerate(equilibrium_result["equilibria"], start=1):
        row: dict[str, Any] = {
            "case_name": case_name,
            "equilibrium_id": eq_index,
            "profile": tuple(int(x) for x in equilibrium["profile"]),
            "agent_0_utility_expr": sp.sstr(equilibrium["utilities"][0]),
            "agent_1_utility_expr": sp.sstr(equilibrium["utilities"][1]),
            "agent_2_utility_expr": sp.sstr(equilibrium["utilities"][2]),
            "agent_0_utility_value": float(sp.N(equilibrium["utilities"][0], 20)),
            "agent_1_utility_value": float(sp.N(equilibrium["utilities"][1], 20)),
            "agent_2_utility_value": float(sp.N(equilibrium["utilities"][2], 20)),
            "agent_0_gain_expr": sp.sstr(equilibrium["unilateral_gains"][0]),
            "agent_1_gain_expr": sp.sstr(equilibrium["unilateral_gains"][1]),
            "agent_2_gain_expr": sp.sstr(equilibrium["unilateral_gains"][2]),
        }
        for agent_id, strategy in enumerate(equilibrium["strategies"]):
            row[f"agent_{agent_id}_strategy_label"] = _strategy_label(strategy, states)
            for state_name, action in zip(states, strategy):
                row[f"agent_{agent_id}_{state_name}"] = MACRO_ACTION_LABELS[int(action)]
        rows.append(row)
    return pd.DataFrame(rows)


def _choose_primary_equilibrium(equilibrium_result: dict[str, Any]) -> dict[str, Any]:
    equilibria = list(equilibrium_result["equilibria"])
    if not equilibria:
        raise ValueError("No exact pure stationary equilibrium found in the abstract game.")
    equilibria.sort(
        key=lambda item: sum(float(sp.N(utility, 20)) for utility in item["utilities"]),
        reverse=True,
    )
    return equilibria[0]


def _policy_matrix(primary_equilibrium: dict[str, Any], states: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for agent_id, strategy in enumerate(primary_equilibrium["strategies"]):
        row = {"agent": f"Agent {agent_id}"}
        for state_name, action in zip(states, strategy):
            row[state_name] = int(action)
        rows.append(row)
    return pd.DataFrame(rows).set_index("agent")


def _equilibrium_transition_matrix(
    states: list[str],
    primary_equilibrium: dict[str, Any],
    kernel: dict[str, Any],
) -> pd.DataFrame:
    rows: list[list[float]] = []
    for state_name in states:
        state_idx = states.index(state_name)
        macro_joint_action = tuple(
            int(primary_equilibrium["strategies"][agent_id][state_idx]) for agent_id in range(3)
        )
        row = []
        transition_prob = kernel["expected_transitions"][(state_name, macro_joint_action)]
        for next_state in states:
            row.append(float(transition_prob[next_state]))
        rows.append(row)
    return pd.DataFrame(rows, index=states, columns=states)


def _plot_case_figure(
    case_name: str,
    states: list[str],
    primary_equilibrium: dict[str, Any],
    kernel: dict[str, Any],
    output_path: Path,
) -> None:
    figs.style_plots()
    fig, axes = plt.subplots(1, 3, figsize=(17, 6.4), gridspec_kw={"width_ratios": [1.1, 1.2, 0.9]})

    policy_frame = _policy_matrix(primary_equilibrium, states)
    policy_values = policy_frame.to_numpy(dtype=float)
    policy_image = axes[0].imshow(policy_values, cmap="YlGn", vmin=0.0, vmax=1.0, aspect="auto")
    axes[0].set_title(f"{case_name.upper()}: pure stationary policy map")
    axes[0].set_xticks(range(len(states)))
    axes[0].set_xticklabels(states, rotation=25, ha="right")
    axes[0].set_yticks(range(len(policy_frame.index)))
    axes[0].set_yticklabels(policy_frame.index)
    for y in range(policy_frame.shape[0]):
        for x in range(policy_frame.shape[1]):
            action_value = int(policy_frame.iloc[y, x])
            axes[0].text(
                x,
                y,
                MACRO_ACTION_LABELS[action_value],
                ha="center",
                va="center",
                fontsize=9,
                color="#203018",
            )
    cbar_policy = fig.colorbar(policy_image, ax=axes[0], shrink=0.80, pad=0.02)
    cbar_policy.set_label("0 = wait, 1 = service")

    transition_frame = _equilibrium_transition_matrix(states, primary_equilibrium, kernel)
    transition_image = axes[1].imshow(transition_frame.to_numpy(), cmap="YlOrBr", vmin=0.0, vmax=1.0, aspect="auto")
    axes[1].set_title(f"{case_name.upper()}: exact transition kernel at equilibrium")
    axes[1].set_xticks(range(len(states)))
    axes[1].set_xticklabels(states, rotation=25, ha="right")
    axes[1].set_yticks(range(len(states)))
    axes[1].set_yticklabels(states)
    for y in range(transition_frame.shape[0]):
        for x in range(transition_frame.shape[1]):
            axes[1].text(
                x,
                y,
                f"{transition_frame.iloc[y, x]:.2f}",
                ha="center",
                va="center",
                fontsize=9,
                color="#2A211A",
            )
    cbar_transition = fig.colorbar(transition_image, ax=axes[1], shrink=0.80, pad=0.02)
    cbar_transition.set_label("Probability")

    utility_values = [float(sp.N(item, 20)) for item in primary_equilibrium["utilities"]]
    utility_labels = [f"Agent {agent_id}" for agent_id in range(3)]
    axes[2].bar(utility_labels, utility_values, color=["#7CB342", "#E0A458", "#C96B43"], edgecolor="#4A433A")
    axes[2].set_title(f"{case_name.upper()}: exact discounted values")
    axes[2].set_ylabel("Value from initial abstract state")
    for idx, value in enumerate(utility_values):
        axes[2].text(idx, value, f"{value:.2f}", ha="center", va="bottom", fontsize=9, color="#2D241D")

    fig.suptitle(
        f"{case_name.upper()}: global exact Nash on the finite abstract stochastic game",
        fontsize=15,
        fontweight="bold",
    )
    fig.text(
        0.02,
        0.02,
        "Boundary: exact for the abstract finite discounted stochastic game derived from the real simulator, not for the original continuous game.",
        fontsize=9,
        color="#5B534C",
    )
    fig.savefig(output_path, dpi=260, bbox_inches="tight")
    plt.close(fig)


def _build_methodology_text() -> str:
    return "\n".join(
        [
            "# ABSTRACT_GLOBAL_EXACT_NASH_METHODOLOGY",
            "",
            "## Object",
            "- Starting point: the real Case 1 / Case 2 multi-plant CTDE environments reconstructed from the notebook runtime and the provided data roots.",
            "- Target object: a finite-state, finite-action, finite-support discounted stochastic game on which a global exact Nash equilibrium can be certified.",
            "",
            "## Abstraction Layers",
            "1. State abstraction.",
            "   Each concrete simulator state is projected into one of four macro states: `stable`, `due`, `pressure`, `critical`.",
            "   The classifier uses only real environment variables already present in the runtime: minimum HI, request flags, backlog total, maintenance-budget usage, and failure/down indicators.",
            "2. Action abstraction.",
            "   Each agent has two macro actions: `wait` and `service`.",
            "   `wait` grounds to raw action `0`.",
            "   `service` grounds to the strongest currently valid maintenance action on the weakest component according to the real environment's valid-action mask and raw action decoder.",
            "3. Shock abstraction.",
            "   The continuous normal draws are replaced by a three-point finite support: `low`, `mid`, `high` with exact probabilities `1/4`, `1/2`, `1/4`.",
            "   The same regime parameter shifts both local customer demand and degradation-noise draws as `mean + z * std`, preserving the original code's scale parameters while making the support finite.",
            "4. Prototype-state construction.",
            "   Each reachable abstract state is represented by a concrete replay trace from the audited initial state.",
            "   Transition queries are answered by replaying the trace in a fresh real environment instance, then applying one grounded macro action and one finite shock.",
            "",
            "## Exact Global Solver",
            "- Discount factor: `beta = 99/100`.",
            "- The abstract game is a finite discounted stochastic game with rational transition probabilities and rationalized one-step rewards.",
            "- We enumerate every pure stationary policy for every player.",
            "- For each stationary policy profile, we solve the exact discounted value system `(I - beta P_sigma) V_i = r_i_sigma` with symbolic rational linear algebra.",
            "- A profile is certified as an exact pure stationary Nash equilibrium iff no unilateral deviation to any other pure stationary policy improves that player's exact discounted value.",
            "",
            "## Boundary",
            "- The resulting Nash equilibrium is global and exact for the abstract stochastic game defined above.",
            "- It is not a certificate for the original continuous-state stochastic game before abstraction.",
        ]
    )


def _report_text(
    case_runtime: CaseRuntime,
    discovered: dict[str, Any],
    kernel: dict[str, Any],
    equilibrium_result: dict[str, Any],
    primary_equilibrium: dict[str, Any],
) -> str:
    states_df = _state_rows(case_runtime.case_name, discovered)
    equilibria_df = _equilibrium_rows(case_runtime.case_name, discovered["states"], equilibrium_result)
    expected_kernel_df = _expected_kernel_rows(case_runtime.case_name, discovered, kernel)

    lines = [
        f"# ABSTRACT_GLOBAL_EXACT_NASH_{case_runtime.case_name.upper()}",
        "",
        "## Scope",
        "- Solved object: finite-state, finite-action, finite-support discounted stochastic game abstracted from the real simulator.",
        "- Equilibrium notion: exact pure stationary Nash equilibrium on the abstract game.",
        "- Exactness boundary: exact for this abstract game only; not exact for the original continuous game.",
        "",
        "## Real Roots",
        f"- Case root: `{case_runtime.root_path}`",
        f"- Shared HI root: `{case_runtime.shared_hi_root}`",
        "",
        "## Abstract Game Definition",
        f"- Reachable abstract states from the audited initial state: `{discovered['states']}`",
        f"- Initial abstract state: `{discovered['initial_state']}`",
        f"- Macro actions per agent: `{MACRO_ACTION_LABELS}`",
        f"- Shock support: `{[(shock.name, f'{shock.probability.numerator}/{shock.probability.denominator}') for shock in SHOCK_REGIMES]}`",
        f"- Discount factor: `99/100`",
        "",
        "### Reachable States",
        "",
        states_df.to_markdown(index=False),
        "",
        "### Exact Pure Stationary Nash Result",
        f"- Number of exact pure stationary equilibria found: `{len(equilibrium_result['equilibria'])}`",
        f"- Selected primary equilibrium (welfare-max among exact pure equilibria): `{tuple(int(x) for x in primary_equilibrium['profile'])}`",
        f"- Exact utilities from the initial abstract state: `{tuple(sp.sstr(item) for item in primary_equilibrium['utilities'])}`",
        "",
        "### Equilibrium Policy Table",
        "",
        equilibria_df.to_markdown(index=False),
        "",
        "### Expected Kernel Rows",
        "",
        expected_kernel_df.to_markdown(index=False),
    ]
    return "\n".join(lines)


def _write_case_outputs(
    case_runtime: CaseRuntime,
    discovered: dict[str, Any],
    kernel: dict[str, Any],
    equilibrium_result: dict[str, Any],
) -> dict[str, Any]:
    timestamp = core.now_timestamp()
    case_name = case_runtime.case_name
    run_dir = core.ensure_dir(core.OUTPUT_ROOT / timestamp / f"abstract_global_exact_nash_{case_name}")

    states_df = _state_rows(case_name, discovered)
    transitions_df = _transition_rows(case_name, discovered)
    expected_kernel_df = _expected_kernel_rows(case_name, discovered, kernel)
    equilibria_df = _equilibrium_rows(case_name, discovered["states"], equilibrium_result)
    primary_equilibrium = _choose_primary_equilibrium(equilibrium_result)

    states_csv = core.CODE_DIR / f"abstract_global_exact_nash_{case_name}_states.csv"
    transitions_csv = core.CODE_DIR / f"abstract_global_exact_nash_{case_name}_transitions.csv"
    kernel_csv = core.CODE_DIR / f"abstract_global_exact_nash_{case_name}_kernel.csv"
    equilibrium_csv = core.CODE_DIR / f"abstract_global_exact_nash_{case_name}_equilibria.csv"
    report_path = core.CODE_DIR / f"ABSTRACT_GLOBAL_EXACT_NASH_{case_name.upper()}_REPORT.md"
    fig_path = core.CODE_DIR / f"fig_abstract_global_exact_nash_{case_name}.png"
    json_path = core.CODE_DIR / f"abstract_global_exact_nash_{case_name}.json"

    run_states = run_dir / states_csv.name
    run_transitions = run_dir / transitions_csv.name
    run_kernel = run_dir / kernel_csv.name
    run_equilibrium = run_dir / equilibrium_csv.name
    run_report = run_dir / report_path.name
    run_fig = run_dir / fig_path.name
    run_json = run_dir / json_path.name

    states_df.to_csv(states_csv, index=False, encoding="utf-8-sig")
    states_df.to_csv(run_states, index=False, encoding="utf-8-sig")
    transitions_df.to_csv(transitions_csv, index=False, encoding="utf-8-sig")
    transitions_df.to_csv(run_transitions, index=False, encoding="utf-8-sig")
    expected_kernel_df.to_csv(kernel_csv, index=False, encoding="utf-8-sig")
    expected_kernel_df.to_csv(run_kernel, index=False, encoding="utf-8-sig")
    equilibria_df.to_csv(equilibrium_csv, index=False, encoding="utf-8-sig")
    equilibria_df.to_csv(run_equilibrium, index=False, encoding="utf-8-sig")

    report_text = _report_text(case_runtime, discovered, kernel, equilibrium_result, primary_equilibrium)
    core.write_text(report_path, report_text)
    core.write_text(run_report, report_text)

    _plot_case_figure(case_name, discovered["states"], primary_equilibrium, kernel, fig_path)
    _plot_case_figure(case_name, discovered["states"], primary_equilibrium, kernel, run_fig)

    json_payload = {
        "case_name": case_name,
        "root_path": str(case_runtime.root_path),
        "shared_hi_root": str(case_runtime.shared_hi_root),
        "initial_state": discovered["initial_state"],
        "reachable_states": discovered["states"],
        "shock_support": [
            {
                "name": shock.name,
                "probability": f"{shock.probability.numerator}/{shock.probability.denominator}",
                "z_value": shock.z_value,
            }
            for shock in SHOCK_REGIMES
        ],
        "macro_actions": MACRO_ACTION_LABELS,
        "num_exact_pure_stationary_equilibria": len(equilibrium_result["equilibria"]),
        "primary_equilibrium_profile": tuple(int(x) for x in primary_equilibrium["profile"]),
        "primary_equilibrium_strategies": [
            {state_name: MACRO_ACTION_LABELS[int(action)] for state_name, action in zip(discovered["states"], strategy)}
            for strategy in primary_equilibrium["strategies"]
        ],
        "primary_equilibrium_utilities_expr": [sp.sstr(item) for item in primary_equilibrium["utilities"]],
        "primary_equilibrium_utilities_value": [float(sp.N(item, 20)) for item in primary_equilibrium["utilities"]],
    }
    core.write_json(json_path, json_payload)
    core.write_json(run_json, json_payload)

    return {
        "run_dir": str(run_dir),
        "states_csv": str(states_csv),
        "transitions_csv": str(transitions_csv),
        "kernel_csv": str(kernel_csv),
        "equilibrium_csv": str(equilibrium_csv),
        "report": str(report_path),
        "figure": str(fig_path),
        "json": str(json_path),
        "num_reachable_states": int(len(discovered["states"])),
        "num_exact_pure_stationary_equilibria": int(len(equilibrium_result["equilibria"])),
        "primary_equilibrium_profile": tuple(int(x) for x in primary_equilibrium["profile"]),
    }


def run_abstract_global_exact_nash() -> dict[str, Any]:
    methodology_path = core.CODE_DIR / "ABSTRACT_GLOBAL_EXACT_NASH_METHODOLOGY.md"
    core.write_text(methodology_path, _build_methodology_text())

    outputs: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []
    for case_name in ["case1", "case2"]:
        case_runtime = _load_case_runtime(case_name)
        discovered = _discover_abstract_game(case_runtime)
        kernel = _build_rational_kernel(case_runtime, discovered)
        equilibrium_result = find_exact_pure_stationary_nash(
            states=discovered["states"],
            initial_state=discovered["initial_state"],
            kernel=kernel,
        )
        case_output = _write_case_outputs(case_runtime, discovered, kernel, equilibrium_result)
        outputs[case_name] = case_output
        summary_rows.append(
            {
                "case_name": case_name,
                "reachable_states": tuple(discovered["states"]),
                "initial_state": discovered["initial_state"],
                "num_equilibria": case_output["num_exact_pure_stationary_equilibria"],
                "primary_profile": case_output["primary_equilibrium_profile"],
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_path = core.CODE_DIR / "ABSTRACT_GLOBAL_EXACT_NASH_SUMMARY.md"
    summary_lines = [
        "# ABSTRACT_GLOBAL_EXACT_NASH_SUMMARY",
        "",
        "## Boundary",
        "- This summary reports global exact Nash results for the abstract finite discounted stochastic games only.",
        "- The abstract games are derived from the real simulators by finite state, macro action, and finite shock support abstraction.",
        "",
        "## Cases",
        "",
        summary_df.to_markdown(index=False),
        "",
        f"- Methodology: `{methodology_path}`",
    ]
    core.write_text(summary_path, "\n".join(summary_lines))
    outputs["summary_report"] = str(summary_path)
    outputs["methodology"] = str(methodology_path)
    return outputs


def main() -> int:
    try:
        payload = run_abstract_global_exact_nash()
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        print("ABSTRACT_GLOBAL_EXACT_NASH_FAILED")
        print(type(exc).__name__, str(exc))
        print(traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
