from __future__ import annotations

import json
import os
import pickle
import random
import sys
import traceback
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

import predictive_loop_core as core


CASE2_FALLBACK_ROOTS = [
    Path(r"<NGAFID_DATA_DIR>"),
    Path(r"<NGAFID_DATA_DIR>"),
    Path(r"<CASE2_ASCII_DIR>"),
]


@dataclass
class AgentEvaluation:
    agent_id: int
    label: str
    base_mean_utility: float
    br_mean_utility: float
    utility_gain: float
    base_mean_reward: float
    br_mean_reward: float
    base_mean_fail_cost: float
    br_mean_fail_cost: float
    base_mean_pm_cost: float
    br_mean_pm_cost: float


def resolve_case2_root() -> Path:
    config = core.load_config()
    runtime_path = (
        config.get("runtime_paths", {}).get("case2_source")
        if isinstance(config.get("runtime_paths"), dict)
        else None
    )
    candidates: list[Path] = []
    if runtime_path:
        candidates.append(Path(str(runtime_path)))
    candidates.extend(CASE2_FALLBACK_ROOTS)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Could not resolve a usable Case 2 root directory.")


def _register_classes_for_pickle(runtime: dict[str, Any]) -> None:
    main_mod = sys.modules["__main__"]
    for key, value in list(runtime.items()):
        if isinstance(value, type):
            setattr(main_mod, key, value)


def load_case2_runtime(base_dir: Path, figures_dir: Path) -> dict[str, Any]:
    nb = core.load_notebook()
    module_name = "real_epsilon_nash_case2_notebook_runtime"
    runtime_module = types.ModuleType(module_name)
    sys.modules[module_name] = runtime_module
    runtime: dict[str, Any] = runtime_module.__dict__
    runtime.update({
        "__name__": module_name,
        "__file__": f"<{module_name}>",
        "BASE": str(base_dir),
        "FIGURES_DIR": str(figures_dir),
        "verbose": 1,
    })
    for cell_idx in [15, 16]:
        source = core.notebook_cell_source(nb["cells"][cell_idx])
        exec(compile(source, f"{module_name}_cell_{cell_idx}", "exec"), runtime, runtime)
    _register_classes_for_pickle(runtime)
    return runtime


def load_case2_payload(base_dir: Path) -> dict[str, Any]:
    with (base_dir / "hi_repo_env234_group.pkl").open("rb") as handle:
        payload = pickle.load(handle)
    if not isinstance(payload, dict) or "hi_repo" not in payload:
        raise ValueError("Unexpected Case 2 HI repository payload structure.")
    return payload


def first_nonempty_triplet(hi_repo: dict[int, Any], env_ids: tuple[int, int, int] = (2, 3, 4)) -> tuple[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    split_order = ["train", "val", "test"]
    for split_name in split_order:
        trajs: list[np.ndarray] = []
        ok = True
        for env_id in env_ids:
            env_payload = hi_repo.get(env_id, {})
            split_payload = env_payload.get(split_name, {})
            hi_list = split_payload.get("hi", []) if isinstance(split_payload, dict) else []
            if not hi_list:
                ok = False
                break
            trajs.append(np.asarray(hi_list[0], dtype=np.float32))
        if ok:
            return split_name, (trajs[0], trajs[1], trajs[2])
    raise ValueError("No common non-empty split across env_ids=2/3/4 in hi_repo.")


def default_env_cfg() -> dict[str, Any]:
    return {
        "n_channels": 45,
        "failure_threshold": 0.15,
        "request_threshold": 0.75,
        "capacity_per_step": 100.0,
        "buffer_capacity": 800.0,
        "buffer_init": 400.0,
        "price_per_unit": 70.0,
        "variable_cost_per_unit": 10.0,
        "demand_mean": 80.0,
        "demand_std": 10.0,
        "ship_capacity": 150.0,
        "holding_cost_per_unit": 2.0,
        "backlog_penalty_per_unit": 150.0,
        "ship_cost_per_unit": 0.1,
        "fg_init": 200.0,
        "initial_spares": [5, 5, 5],
        "reorder_point": [2, 2, 2],
        "reorder_qty": [5, 5, 5],
        "lead_time": 7,
        "stockout_extra_downtime": 3,
        "stockout_extra_cost": 500.0,
        "spare_holding_cost_per_unit": 0.5,
        "max_maint_times": 15,
        "maint_extra_penalty": 20.0,
        "max_steps": 120,
        "business_profile": "aggressive",
    }


class FixedTripletCTDEEnv:
    """
    Wrap the notebook multi-agent environment so every episode starts from the same
    exported HI triplet while still exposing the native CTDE API used by QMIX training.
    """

    def __init__(
        self,
        runtime: dict[str, Any],
        env_cfg: dict[str, Any],
        process_model: Any,
        hi_triplet: tuple[np.ndarray, np.ndarray, np.ndarray],
        env_ids: tuple[int, int, int] = (2, 3, 4),
        business_profile: str = "aggressive",
        base_seed: int = 2026,
    ) -> None:
        self.runtime = runtime
        self.env_cfg = dict(env_cfg)
        self.process_model = process_model
        self.hi_triplet = hi_triplet
        self.env_ids = env_ids
        self.business_profile = business_profile
        self.base_seed = int(base_seed)
        self.reset_count = 0
        self.generator = runtime["MultiPlantScenarioGenerator"](
            env_cfg=self.env_cfg,
            process_model=self.process_model,
            env_ids=self.env_ids,
            business_profile=self.business_profile,
        )
        self._env = None
        obs_dict, global_state = self.reset()
        self.obs_dim = int(np.asarray(obs_dict[0]).shape[0])
        self.state_dim = int(np.asarray(global_state).shape[0])
        self.n_actions = int(self._env.n_actions)
        self.action_dim = self.n_actions
        self.max_steps = int(self._env.max_steps)
        self.plant_ids = tuple(self._env.plant_ids)
        self.n_channels = int(self._env.plants[self.plant_ids[0]].n_channels)

    def reset(self) -> tuple[dict[int, np.ndarray], np.ndarray]:
        seed = self.base_seed + self.reset_count
        self.reset_count += 1
        env = self.generator._make_env(seed=seed)
        self.generator._init_from_hi_triplet(env, self.hi_triplet, trigger_steps=None)
        self._env = env
        obs_dict = env.get_obs_dict()
        state = env._get_global_state(obs_dict)
        return obs_dict, state

    def valid_actions_dict(self) -> dict[int, list[int]]:
        return self._env.valid_actions_dict()

    def step(self, joint_actions: tuple[int, ...]) -> tuple[dict[int, np.ndarray], np.ndarray, float, bool, dict[str, Any]]:
        return self._env.step(joint_actions)


def local_utility_from_plant_info(
    plant_info: dict[str, Any],
    vf_weights: dict[str, float] | None = None,
    reward_scale: float = 1.0,
) -> float:
    weights = vf_weights or {
        "w_profit": 1.0,
        "w_logistics": 1.0,
        "w_maint": 1.0,
        "w_fail": 1.0,
        "w_stockout": 1.0,
        "w_hi": 1.0,
    }
    reward = (
        weights["w_profit"] * float(plant_info.get("gross_profit", plant_info.get("profit", 0.0)))
        - weights["w_logistics"] * float(plant_info.get("logistics_cost", 0.0))
        - weights["w_maint"] * float(plant_info.get("pm_cost", 0.0))
        - weights["w_fail"] * float(plant_info.get("fail_cost", 0.0))
        - weights["w_stockout"] * float(plant_info.get("stockout_cost", 0.0))
        - weights["w_hi"] * float(plant_info.get("hi_penalty", 0.0) + plant_info.get("risk_penalty", 0.0))
        - float(plant_info.get("early_budget_penalty", 0.0))
    )
    return float(reward / (float(reward_scale) + 1e-6))


def build_qmix_policy(runtime: dict[str, Any], env: FixedTripletCTDEEnv, hidden_dim: int = 128, mixing_embed_dim: int = 32) -> tuple[Any, Any]:
    agent_q = runtime["AgentQNetwork"](
        obs_dim=env.obs_dim,
        action_dim=env.action_dim,
        hidden_dim=int(hidden_dim),
        use_agent_id=False,
        n_agents=len(env.plant_ids),
    )
    agent_q(tf.zeros((1, env.obs_dim)))
    mixer = runtime["QMIXMixer"](
        n_agents=len(env.plant_ids),
        state_dim=env.state_dim,
        mixing_embed_dim=int(mixing_embed_dim),
    )
    mixer(tf.zeros((1, len(env.plant_ids))), tf.zeros((1, env.state_dim)))
    policy = runtime["CTDEPolicy"](
        agent_q_net=agent_q,
        mixer=mixer,
        n_agents=len(env.plant_ids),
        action_dim=env.action_dim,
    )
    return policy, mixer


def save_qmix_policy(policy: Any, mixer: Any, prefix: Path) -> None:
    policy.agent_q_net.save_weights(str(prefix) + "_agent_q.weights.h5")
    mixer.save_weights(str(prefix) + "_mixer.weights.h5")


def evaluate_joint_policy(
    env_factory: FixedTripletCTDEEnv,
    policy: Any,
    n_episodes: int,
    epsilon: float = 0.0,
) -> tuple[dict[int, float], dict[int, float], dict[int, float], dict[int, float], float]:
    utility_totals: dict[int, list[float]] = {aid: [] for aid in range(len(env_factory.plant_ids))}
    reward_totals: dict[int, list[float]] = {aid: [] for aid in range(len(env_factory.plant_ids))}
    fail_cost_totals: dict[int, list[float]] = {aid: [] for aid in range(len(env_factory.plant_ids))}
    pm_cost_totals: dict[int, list[float]] = {aid: [] for aid in range(len(env_factory.plant_ids))}
    global_rewards: list[float] = []

    for _ in range(n_episodes):
        obs_dict, _state = env_factory.reset()
        done = False
        ep_local_utility = {aid: 0.0 for aid in utility_totals}
        ep_local_reward = {aid: 0.0 for aid in reward_totals}
        ep_fail_cost = {aid: 0.0 for aid in fail_cost_totals}
        ep_pm_cost = {aid: 0.0 for aid in pm_cost_totals}
        ep_global = 0.0

        while not done:
            valid_dict = env_factory.valid_actions_dict()
            joint_action = policy.act_joint(obs_dict, epsilon=epsilon, valid_actions_dict=valid_dict)
            next_obs, _next_state, reward_global, done, info = env_factory.step(joint_action)
            for aid, plant_id in env_factory._env.agent_id_to_plant_id.items():
                plant_info = info["plant_infos"][plant_id]
                plant = env_factory._env.plants[plant_id]
                local_reward = float(info["plant_rewards"][plant_id])
                ep_local_reward[aid] += local_reward
                ep_local_utility[aid] += local_utility_from_plant_info(
                    plant_info,
                    vf_weights=dict(getattr(plant, "vf_weights", {})),
                    reward_scale=float(getattr(plant, "reward_scale", 1.0)),
                )
                ep_fail_cost[aid] += float(plant_info.get("fail_cost", 0.0))
                ep_pm_cost[aid] += float(plant_info.get("pm_cost", 0.0))
            ep_global += float(reward_global)
            obs_dict = next_obs

        global_rewards.append(ep_global)
        for aid in utility_totals:
            utility_totals[aid].append(ep_local_utility[aid])
            reward_totals[aid].append(ep_local_reward[aid])
            fail_cost_totals[aid].append(ep_fail_cost[aid])
            pm_cost_totals[aid].append(ep_pm_cost[aid])

    mean_utility = {aid: float(np.mean(vals)) for aid, vals in utility_totals.items()}
    mean_reward = {aid: float(np.mean(vals)) for aid, vals in reward_totals.items()}
    mean_fail_cost = {aid: float(np.mean(vals)) for aid, vals in fail_cost_totals.items()}
    mean_pm_cost = {aid: float(np.mean(vals)) for aid, vals in pm_cost_totals.items()}
    return mean_utility, mean_reward, mean_fail_cost, mean_pm_cost, float(np.mean(global_rewards))


class FixedOthersBestResponseEnv:
    """
    Single-agent wrapper: target agent acts, all other agents follow a frozen joint policy.
    The reward is the target agent's own ledger utility, making best-response optimization
    a real unilateral deviation problem rather than a no-maint proxy.
    """

    def __init__(
        self,
        runtime: dict[str, Any],
        env_cfg: dict[str, Any],
        process_model: Any,
        hi_triplet: tuple[np.ndarray, np.ndarray, np.ndarray],
        base_policy: Any,
        target_agent_id: int,
        env_ids: tuple[int, int, int] = (2, 3, 4),
        business_profile: str = "aggressive",
        base_seed: int = 5000,
    ) -> None:
        self.runtime = runtime
        self.env_cfg = dict(env_cfg)
        self.process_model = process_model
        self.hi_triplet = hi_triplet
        self.base_policy = base_policy
        self.target_agent_id = int(target_agent_id)
        self.env_ids = env_ids
        self.business_profile = business_profile
        self.base_seed = int(base_seed)
        self.reset_count = 0
        self.generator = runtime["MultiPlantScenarioGenerator"](
            env_cfg=self.env_cfg,
            process_model=self.process_model,
            env_ids=self.env_ids,
            business_profile=self.business_profile,
        )
        self._env = None
        self._obs_dict: dict[int, np.ndarray] | None = None
        self._state: np.ndarray | None = None
        first_obs = self.reset()
        self.obs_dim = int(np.asarray(first_obs).shape[0])
        self.n_actions = int(self._env.n_actions)
        self.action_dim = self.n_actions
        self.max_steps = int(self._env.max_steps)
        target_plant_id = self._env.agent_id_to_plant_id[self.target_agent_id]
        target_plant = self._env.plants[target_plant_id]
        self.n_channels = int(target_plant.n_channels)
        self.request_threshold = float(target_plant.request_threshold)
        self.reward_scale = float(target_plant.reward_scale)
        self.vf_weights = dict(target_plant.vf_weights)

    def reset(self) -> np.ndarray:
        seed = self.base_seed + self.reset_count
        self.reset_count += 1
        env = self.generator._make_env(seed=seed)
        self.generator._init_from_hi_triplet(env, self.hi_triplet, trigger_steps=None)
        self._env = env
        self._obs_dict = env.get_obs_dict()
        self._state = env._get_global_state(self._obs_dict)
        return np.asarray(self._obs_dict[self.target_agent_id], dtype=np.float32)

    def valid_actions(self) -> list[int]:
        if self._env is None:
            raise RuntimeError("Environment not initialized.")
        valid_dict = self._env.valid_actions_dict()
        return list(valid_dict[self.target_agent_id])

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        if self._env is None or self._obs_dict is None:
            raise RuntimeError("Environment not initialized.")
        valid_dict = self._env.valid_actions_dict()
        joint_action = list(
            self.base_policy.act_joint(self._obs_dict, epsilon=0.0, valid_actions_dict=valid_dict)
        )
        joint_action[self.target_agent_id] = int(action)
        next_obs, next_state, _reward_global, done, info = self._env.step(tuple(joint_action))
        plant_id = self._env.agent_id_to_plant_id[self.target_agent_id]
        plant_info = info["plant_infos"][plant_id]
        local_reward = float(info["plant_rewards"][plant_id])
        self._obs_dict = next_obs
        self._state = next_state
        info = dict(info)
        info.update({
            "gross_profit": float(plant_info.get("gross_profit", plant_info.get("profit", 0.0))),
            "logistics_cost": float(plant_info.get("logistics_cost", 0.0)),
            "profit": float(plant_info.get("profit", plant_info.get("gross_profit", 0.0))),
            "pm_cost": float(plant_info.get("pm_cost", 0.0)),
            "fail_cost": float(plant_info.get("fail_cost", 0.0)),
            "stockout_cost": float(plant_info.get("stockout_cost", 0.0)),
            "hi_penalty": float(plant_info.get("hi_penalty", 0.0)),
            "risk_penalty": float(plant_info.get("risk_penalty", 0.0)),
            "backlog_cost": float(plant_info.get("backlog_cost", 0.0)),
            "early_budget_penalty": float(plant_info.get("early_budget_penalty", 0.0)),
            "production": float(plant_info.get("production", 0.0)),
        })
        info["joint_action"] = tuple(int(a) for a in joint_action)
        info["local_utility_reward"] = local_reward
        return np.asarray(next_obs[self.target_agent_id], dtype=np.float32), float(local_reward), bool(done), info


class MixedJointPolicy:
    def __init__(self, base_policy: Any, br_agent: Any, target_agent_id: int) -> None:
        self.base_policy = base_policy
        self.br_agent = br_agent
        self.target_agent_id = int(target_agent_id)
        self.n_agents = getattr(base_policy, "n_agents", None)

    def act_joint(
        self,
        obs_dict: dict[int, np.ndarray],
        epsilon: float = 0.0,
        valid_actions_dict: dict[int, list[int]] | None = None,
    ) -> tuple[int, ...]:
        joint_action = list(
            self.base_policy.act_joint(obs_dict, epsilon=epsilon, valid_actions_dict=valid_actions_dict)
        )
        valid_actions = None if valid_actions_dict is None else valid_actions_dict.get(self.target_agent_id)
        joint_action[self.target_agent_id] = int(
            self.br_agent.act(obs_dict[self.target_agent_id], epsilon=epsilon, valid_actions=valid_actions)
        )
        return tuple(int(a) for a in joint_action)


def train_best_response_agent(
    runtime: dict[str, Any],
    env_cfg: dict[str, Any],
    process_model: Any,
    hi_triplet: tuple[np.ndarray, np.ndarray, np.ndarray],
    base_policy: Any,
    target_agent_id: int,
    episodes: int,
    seed: int,
    save_prefix: Path,
) -> Any:
    br_env = FixedOthersBestResponseEnv(
        runtime=runtime,
        env_cfg=env_cfg,
        process_model=process_model,
        hi_triplet=hi_triplet,
        base_policy=base_policy,
        target_agent_id=target_agent_id,
        base_seed=seed * 100,
    )
    agent = runtime["DQNAgent"](
        obs_dim=br_env.obs_dim,
        action_dim=br_env.action_dim,
        hidden_dim=128,
        lr=5e-4,
        gamma=0.99,
    )
    runtime["verbose"] = 1
    runtime["train_dqn_with_rhymerl"](
        env=br_env,
        agent=agent,
        num_episodes=int(episodes),
        max_steps_per_episode=br_env.max_steps,
        buffer_capacity=50_000,
        batch_size=128,
        min_buffer_size=256,
        train_updates_per_step=1,
        update_interval=4,
        eps_start=1.0,
        eps_end=0.10,
        eps_decay_steps=10_000,
        target_update_interval=500,
        seed=int(seed),
        save_best_path=str(save_prefix),
        log_step_rewards=False,
        log_episode_actions=False,
        use_action_mask=True,
        hi_repo=None,
        hi_repo_init_prob=0.0,
        n_steps=3,
        track_high_risk_stats=True,
    )
    agent.load(str(save_prefix))
    return agent


def _configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Cambria", "DejaVu Serif"],
            "font.size": 11,
            "axes.titlesize": 15,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
        }
    )


def _normalize_scores(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(arr)
    if not finite.any():
        return np.zeros_like(arr)
    lo = float(arr[finite].min())
    hi = float(arr[finite].max())
    if abs(hi - lo) < 1e-12:
        return np.ones_like(arr) if hi > 0 else np.zeros_like(arr)
    out = np.zeros_like(arr)
    out[finite] = (arr[finite] - lo) / (hi - lo)
    return out


def _annotate_bars(ax: Any, bars: Any, fmt: str = "{:.0f}", fontsize: int = 8) -> None:
    for bar in bars:
        height = float(bar.get_height())
        va = "bottom" if height >= 0 else "top"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            fmt.format(height),
            ha="center",
            va=va,
            fontsize=fontsize,
        )


def plot_real_epsilon_nash(results_df: pd.DataFrame, output_path: Path) -> None:
    _configure_plot_style()
    output_path = Path(output_path)
    tolerance = 0.05 * float(np.median(np.abs(results_df["base_mean_utility"]))) if not results_df.empty else 0.0
    epsilon_nash = float(np.maximum(results_df["utility_gain"], 0.0).max()) if not results_df.empty else 0.0
    stable_mask = results_df["utility_gain"] <= tolerance if not results_df.empty else pd.Series(dtype=bool)
    x = np.arange(len(results_df))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]})
    ax = axes[0]
    ax_gain = axes[1]

    bars1 = ax.bar(
        x - width / 2,
        results_df["base_mean_utility"],
        width=width,
        color="#94a3b8",
        edgecolor="#475569",
        linewidth=0.8,
        label="Base utility",
    )
    bars2 = ax.bar(
        x + width / 2,
        results_df["br_mean_utility"],
        width=width,
        color="#2a9d8f",
        edgecolor="#0f766e",
        linewidth=0.8,
        label="Best-response utility",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(results_df["label"])
    ax.set_ylabel("Mean local utility")
    ax.set_title("Case 2: local utility before and after unilateral retraining")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    _annotate_bars(ax, bars1, fmt="{:.0f}")
    _annotate_bars(ax, bars2, fmt="{:.0f}")
    ax.legend(loc="upper left", frameon=False)

    gain_colors = ["#c2410c" if g > tolerance else "#2563eb" for g in results_df["utility_gain"]]
    gain_bars = ax_gain.bar(
        x,
        results_df["utility_gain"],
        color=gain_colors,
        edgecolor="#1f2937",
        linewidth=0.8,
    )
    ax_gain.axhline(0.0, color="#111827", linewidth=1.0)
    ax_gain.axhline(tolerance, color="#7c3aed", linewidth=1.6, linestyle="--", label="Tolerance")
    ax_gain.axhline(epsilon_nash, color="#b91c1c", linewidth=1.6, linestyle=":", label="Empirical epsilon")
    ax_gain.fill_between(
        [-0.6, len(results_df) - 0.4],
        0.0,
        tolerance,
        color="#dbeafe",
        alpha=0.6,
        label="Stable band",
    )
    ax_gain.set_xticks(x)
    ax_gain.set_xticklabels(results_df["label"])
    ax_gain.set_ylabel("Best-response gain")
    ax_gain.set_title("Deviation gains against the frozen joint policy")
    ax_gain.grid(axis="y", linestyle="--", alpha=0.3)
    ax_gain.spines["top"].set_visible(False)
    ax_gain.spines["right"].set_visible(False)
    _annotate_bars(ax_gain, gain_bars, fmt="{:.0f}")
    ax_gain.legend(loc="upper left", frameon=False)

    fig.suptitle("Case 2: trained best-response epsilon-Nash audit", fontsize=16, y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=240, bbox_inches="tight")
    plt.close(fig)

    fig_costs, axes_costs = plt.subplots(1, 2, figsize=(14.2, 5.4))
    ax_pm = axes_costs[0]
    ax_global = axes_costs[1]
    pm_base = ax_pm.bar(
        x - width / 2,
        results_df["base_mean_pm_cost"],
        width=width,
        color="#f4a261",
        edgecolor="#9a3412",
        linewidth=0.8,
        label="Base PM cost",
    )
    pm_br = ax_pm.bar(
        x + width / 2,
        results_df["br_mean_pm_cost"],
        width=width,
        color="#e76f51",
        edgecolor="#7c2d12",
        linewidth=0.8,
        label="Best-response PM cost",
    )
    ax_pm.set_xticks(x)
    ax_pm.set_xticklabels(results_df["label"])
    ax_pm.set_ylabel("Mean PM cost")
    ax_pm.set_title("Maintenance cost response to unilateral retraining")
    ax_pm.grid(axis="y", linestyle="--", alpha=0.3)
    ax_pm.spines["top"].set_visible(False)
    ax_pm.spines["right"].set_visible(False)
    _annotate_bars(ax_pm, pm_base, fmt="{:.0f}")
    _annotate_bars(ax_pm, pm_br, fmt="{:.0f}")
    ax_pm.legend(loc="upper left", frameon=False)

    global_base = ax_global.bar(
        x - width / 2,
        results_df["base_global_reward_mean"],
        width=width,
        color="#cbd5e1",
        edgecolor="#64748b",
        linewidth=0.8,
        label="Base joint reward",
    )
    global_br = ax_global.bar(
        x + width / 2,
        results_df["br_global_reward_mean"],
        width=width,
        color="#2a9d8f",
        edgecolor="#0f766e",
        linewidth=0.8,
        label="Mixed-policy joint reward",
    )
    ax_global.set_xticks(x)
    ax_global.set_xticklabels(results_df["label"])
    ax_global.set_ylabel("Mean global reward")
    ax_global.set_title("System-level effect of each unilateral deviation")
    ax_global.grid(axis="y", linestyle="--", alpha=0.3)
    ax_global.spines["top"].set_visible(False)
    ax_global.spines["right"].set_visible(False)
    _annotate_bars(ax_global, global_base, fmt="{:.0f}")
    _annotate_bars(ax_global, global_br, fmt="{:.0f}")
    for idx, row in results_df.iterrows():
        delta = float(row["br_global_reward_mean"] - row["base_global_reward_mean"])
        ax_global.text(x[idx], max(float(row["base_global_reward_mean"]), float(row["br_global_reward_mean"])), f"Delta {delta:.0f}", ha="center", va="bottom", fontsize=8, color="#0f172a")
    ax_global.legend(loc="upper left", frameon=False)

    fig_costs.tight_layout()
    fig_costs.savefig(output_path.with_name(f"{output_path.stem}_costs{output_path.suffix}"), dpi=240, bbox_inches="tight")
    plt.close(fig_costs)

    heatmap_values = np.column_stack(
        [
            _normalize_scores(results_df["utility_gain"].to_numpy(dtype=float)),
            _normalize_scores(results_df["br_mean_utility"].to_numpy(dtype=float)),
            _normalize_scores(-(results_df["br_mean_pm_cost"] - results_df["base_mean_pm_cost"]).to_numpy(dtype=float)),
            _normalize_scores((results_df["br_global_reward_mean"] - results_df["base_global_reward_mean"]).to_numpy(dtype=float)),
            stable_mask.astype(float).to_numpy(dtype=float),
        ]
    )
    heatmap_labels = [
        "BR gain",
        "BR utility",
        "PM efficiency",
        "Global impact",
        "Stable",
    ]
    annotation_text = np.column_stack(
        [
            [f"{v:.0f}" for v in results_df["utility_gain"]],
            [f"{v:.0f}" for v in results_df["br_mean_utility"]],
            [f"{(b - a):.0f}" for a, b in zip(results_df["base_mean_pm_cost"], results_df["br_mean_pm_cost"])],
            [f"{(b - a):.0f}" for a, b in zip(results_df["base_global_reward_mean"], results_df["br_global_reward_mean"])],
            ["Yes" if bool(v) else "No" for v in stable_mask],
        ]
    )
    fig_matrix, ax_matrix = plt.subplots(figsize=(10.8, 4.8))
    im = ax_matrix.imshow(heatmap_values, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax_matrix.set_xticks(np.arange(len(heatmap_labels)))
    ax_matrix.set_xticklabels(heatmap_labels)
    ax_matrix.set_yticks(np.arange(len(results_df)))
    ax_matrix.set_yticklabels(results_df["label"])
    ax_matrix.set_title("Case 2 epsilon-Nash comparison matrix")
    for row_idx in range(heatmap_values.shape[0]):
        for col_idx in range(heatmap_values.shape[1]):
            val = float(heatmap_values[row_idx, col_idx])
            color = "#f8fafc" if val > 0.55 else "#0f172a"
            ax_matrix.text(col_idx, row_idx, annotation_text[row_idx, col_idx], ha="center", va="center", fontsize=10, color=color)
    cbar = fig_matrix.colorbar(im, ax=ax_matrix, fraction=0.046, pad=0.04)
    cbar.set_label("Normalized score (higher is better)")
    fig_matrix.tight_layout()
    fig_matrix.savefig(output_path.with_name(f"{output_path.stem}_matrix{output_path.suffix}"), dpi=240, bbox_inches="tight")
    plt.close(fig_matrix)


def run_real_epsilon_nash_case2(
    base_train_episodes: int = 12,
    br_train_episodes: int = 18,
    eval_episodes: int = 6,
    business_profile: str = "aggressive",
) -> dict[str, Any]:
    timestamp = core.now_timestamp()
    run_dir = core.ensure_dir(core.OUTPUT_ROOT / timestamp / "real_epsilon_nash_case2")
    figures_dir = core.ensure_dir(run_dir / "figures")
    case2_root = resolve_case2_root()
    runtime = load_case2_runtime(case2_root, figures_dir)
    payload = load_case2_payload(case2_root)
    hi_repo = payload["hi_repo"]
    split_name, hi_triplet = first_nonempty_triplet(hi_repo)
    env_cfg = default_env_cfg()
    env_cfg["business_profile"] = business_profile

    process_model = runtime["load_process_model"](str(case2_root / "process_model_best_group"))
    train_env = FixedTripletCTDEEnv(
        runtime=runtime,
        env_cfg=env_cfg,
        process_model=process_model,
        hi_triplet=hi_triplet,
        business_profile=business_profile,
        base_seed=2026,
    )
    base_policy, mixer = build_qmix_policy(runtime, train_env)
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
        seed=2026,
        save_best_path=None,
        use_action_mask=True,
        n_steps=3,
    )
    base_prefix = run_dir / "qmix_base_policy"
    save_qmix_policy(base_policy, mixer, base_prefix)

    base_mean_utility, base_mean_reward, base_fail_cost, base_pm_cost, base_global_reward = evaluate_joint_policy(
        train_env, base_policy, n_episodes=int(eval_episodes), epsilon=0.0
    )

    rows: list[dict[str, Any]] = []
    for agent_id in range(len(train_env.plant_ids)):
        br_prefix = run_dir / f"best_response_agent_{agent_id}"
        br_agent = train_best_response_agent(
            runtime=runtime,
            env_cfg=env_cfg,
            process_model=process_model,
            hi_triplet=hi_triplet,
            base_policy=base_policy,
            target_agent_id=agent_id,
            episodes=int(br_train_episodes),
            seed=3030 + agent_id,
            save_prefix=br_prefix,
        )
        mixed_policy = MixedJointPolicy(base_policy=base_policy, br_agent=br_agent, target_agent_id=agent_id)
        br_mean_utility, br_mean_reward, br_fail_cost, br_pm_cost, br_global_reward = evaluate_joint_policy(
            train_env, mixed_policy, n_episodes=int(eval_episodes), epsilon=0.0
        )
        rows.append(
            {
                "agent_id": agent_id,
                "label": f"Aircraft_{train_env.plant_ids[agent_id]}",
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
    epsilon_nash = float(np.maximum(results_df["utility_gain"], 0.0).max()) if not results_df.empty else 0.0
    tolerance = 0.05 * float(np.median(np.abs(results_df["base_mean_utility"]))) if not results_df.empty else 0.0
    stability_rate = float(np.mean(results_df["utility_gain"] <= tolerance)) if not results_df.empty else 1.0
    most_unstable = results_df.sort_values("utility_gain", ascending=False).iloc[0] if not results_df.empty else None

    csv_path = core.CODE_DIR / "real_epsilon_nash_case2_results.csv"
    report_path = core.CODE_DIR / "REAL_EPSILON_NASH_CASE2_REPORT.md"
    fig_path = core.CODE_DIR / "fig_real_epsilon_nash_case2.png"
    run_csv = run_dir / "real_epsilon_nash_case2_results.csv"
    run_report = run_dir / "REAL_EPSILON_NASH_CASE2_REPORT.md"
    run_fig = run_dir / "fig_real_epsilon_nash_case2.png"

    results_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    results_df.to_csv(run_csv, index=False, encoding="utf-8-sig")
    plot_real_epsilon_nash(results_df, fig_path)
    plot_real_epsilon_nash(results_df, run_fig)

    report_lines = [
        "# REAL_EPSILON_NASH_CASE2_REPORT",
        "",
        "## Scope",
        "- Case evaluated: Case 2 multi-agent fleet environment reconstructed from the notebook runtime and real HI repository.",
        "- Optimization type: constrained single-agent best-response training against a frozen QMIX base policy.",
        "- Feasibility discipline: all deviations are selected through the same valid-action mask used by the environment.",
        "- Important boundary: this is a real trained best-response epsilon-Nash audit, but it is still empirical because the best response is approximated with function approximation and finite training episodes.",
        "",
        "## Run Setup",
        f"- Case 2 root: `{case2_root}`",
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
            "- If an agent's best-response gain is near zero, the frozen joint policy is locally stable for that agent under the current feasibility shield and ledger utility.",
            "- If the gain is materially positive, that agent retains an incentive to deviate after genuine unilateral optimization.",
            "- This is stronger than the earlier no-maintenance proxy because the deviating agent is now optimized through repeated learning in the real environment rather than evaluated on a single exported counterfactual.",
        ]
    )
    report_text = "\n".join(report_lines)
    report_path.write_text(report_text, encoding="utf-8")
    run_report.write_text(report_text, encoding="utf-8")

    return {
        "run_dir": str(run_dir),
        "case2_root": str(case2_root),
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
        payload = run_real_epsilon_nash_case2()
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        print("REAL_EPSILON_NASH_CASE2_FAILED")
        print(type(exc).__name__, str(exc))
        print(traceback.format_exc())
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
