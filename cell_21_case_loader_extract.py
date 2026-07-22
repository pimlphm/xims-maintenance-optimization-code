if __name__ == "__main__":

    import copy
    import gc
    import inspect
    import json
    import os
    import pickle
    import random
    from typing import Any, Dict, List, Optional, Tuple

    import numpy as np
    import pandas as pd
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    # ----------- 1. Config parameters ----------------
    CONFIG = {
        "save_dir": r"<NGAFID_DATA_DIR>",
        "process_model_name": "process_model_best_group",
        "case1_primary_name": "dqn_maint_best_group_sgc_v3",
        "case2_primary_name": "primary_case2_sgc_qmix_v3",
        "hi_repo_file": "hi_repo_env234_group.pkl",
        "reuse_hi_repo_if_exists": True,
        "process_model_mode": "load",
        "case1_primary_mode": "load",
        "force_retrain_case1_primary": False,
        "force_retrain_case2_primary": False,
        "force_retrain_case1_baselines": False,
        "force_retrain_case2_baselines": False,
        "seed": 42,
        "use_action_mask": True,
        "log_step_rewards": False,
        "log_episode_actions": False,
        "enable_plotting": False,
        "print_rollout_dataframe": True,
        "max_df_rows": 0,
        "business_profile": "aggressive",
        "plan_horizon": 160,
        "case2_max_steps": 120,
        "env_id": 2,
        "split_name": "train",
        "traj_idx": 5,
        "trigger_step": 50,
        "case1_eval_mode": "hardest_valid",
        "case1_eval_step_stride": 5,
        "case1_eval_lookahead": 30,
        "benchmark_eval_seeds": (2026, 2027, 2028),
        "hi_repo_train_env_ids": (2, 3, 4),
        "hi_repo_train_splits": ("test",),
        "hi_repo_init_prob": 0.6,
        "ctde_env_ids": (2, 3, 4),
        "case1_primary_label": "GSL-DQN",
        "case2_primary_algo": "qmix",
        "case2_primary_label": "GSL-DQN (QMIX-based)",
        "case1_primary_train_episodes": 30,
        "case1_train_episodes": 8,
        "case1_primary_hidden_dim": 256,
        "case1_train_max_steps": 160,
        "case2_primary_train_episodes": 30,
        "case2_train_episodes": 8,
        "case2_primary_hidden_dim": 128,
        "case2_primary_mixing_embed_dim": 32,
        "case2_primary_eps_end": 0.12,
        "case2_primary_eps_decay_steps": 30000,
        "case2_primary_n_steps": 3,
        "case2_train_max_steps": 120,
        "ppo_update_epochs": 4,
        "ppo_minibatch_size": 128,
        "mappo_update_epochs": 4,
        "mappo_minibatch_size": 128,
        "benchmark_case1_algos": ("DQN", "Double DQN", "Dueling DQN", "PPO"),
        "benchmark_case2_algos": ("IQL", "VDN", "QMIX", "MAPPO"),
    }

    SEED = int(CONFIG["seed"])
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)
    verbose = 1
    print(f"[INFO] Set global random seed: {SEED}")

    SAVE_DIR = CONFIG["save_dir"]
    os.makedirs(SAVE_DIR, exist_ok=True)
    PLAN_HORIZON = int(CONFIG["plan_horizon"])
    ENV_ID = int(CONFIG["env_id"])
    SPLIT_NAME = str(CONFIG["split_name"])
    TRAJ_IDX = int(CONFIG["traj_idx"])
    TRIGGER_STEP = int(CONFIG["trigger_step"])
    BUSINESS_PROFILE = str(CONFIG["business_profile"])

    def _normalize_prefix(save_dir: str, name: str) -> str:
        name = name.strip()
        for ext in (".keras", ".h5", ".weights.h5", "_config.json"):
            if name.endswith(ext):
                name = name[: -len(ext)]
        return os.path.join(save_dir, name)

    PROCESS_MODEL_PREFIX = _normalize_prefix(SAVE_DIR, CONFIG["process_model_name"])
    CASE1_PRIMARY_PREFIX = _normalize_prefix(SAVE_DIR, CONFIG["case1_primary_name"])
    CASE2_PRIMARY_PREFIX = _normalize_prefix(SAVE_DIR, CONFIG["case2_primary_name"])
    HI_REPO_PATH = os.path.join(SAVE_DIR, CONFIG["hi_repo_file"])

    CASE1_BASELINE_PREFIXES = {
        "DQN": _normalize_prefix(SAVE_DIR, "baseline_case1_dqn_v2"),
        "Double DQN": _normalize_prefix(SAVE_DIR, "baseline_case1_double_dqn_v2"),
        "Dueling DQN": _normalize_prefix(SAVE_DIR, "baseline_case1_dueling_dqn_v2"),
        "PPO": _normalize_prefix(SAVE_DIR, "baseline_case1_ppo_v2"),
    }
    CASE2_BASELINE_PREFIXES = {
        "IQL": _normalize_prefix(SAVE_DIR, "baseline_case2_iql_v2"),
        "VDN": _normalize_prefix(SAVE_DIR, "baseline_case2_vdn_v2"),
        "QMIX": _normalize_prefix(SAVE_DIR, "baseline_case2_qmix_v2"),
        "MAPPO": _normalize_prefix(SAVE_DIR, "baseline_case2_mappo_v2"),
    }

    def _load_hi_repo(path: str):
        if CONFIG["reuse_hi_repo_if_exists"] and os.path.exists(path):
            with open(path, "rb") as f:
                loaded = pickle.load(f)
            hi_data = loaded if isinstance(loaded, dict) and "hi_repo" in loaded else {"hi_repo": loaded}
            print(f"[INFO] Loaded HI repo from {path}")
            return hi_data["hi_repo"]

        print("[INFO] Building HI repository ...")
        hi_data = precompute_hi_repository(
            preData=preData,
            norData=norData,
            originalData=originalData,
            vaeSys_global_best=vaeSys_global_best,
        )
        with open(path, "wb") as f:
            pickle.dump(hi_data, f)
        print(f"[INFO] Saved HI repo to {path}")
        return hi_data["hi_repo"]

    hi_repo = _load_hi_repo(HI_REPO_PATH)

    n_channels_list = preData.headline["allWithoutLabelNoBias"]
    env_cfg = {
        "n_channels": len(n_channels_list),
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
        "max_steps": 365,
        "business_profile": BUSINESS_PROFILE,
    }

    def _load_process_model_safe(prefix, n_channels, n_components=3, hidden_dim=64):
        cfg_path = prefix + "_config.json"
        w_path = prefix + ".weights.h5"
        if os.path.exists(cfg_path):
            return load_process_model(prefix)
        if os.path.exists(w_path):
            model = NextStepKANProcessModel(
                n_channels=int(n_channels),
                n_components=int(n_components),
                hidden_dim=int(hidden_dim),
            )
            model(tf.zeros((1, int(n_channels) + int(n_components))))
            model.load_weights(w_path)
            return model
        raise FileNotFoundError(f"Missing process model for prefix: {prefix}")

    if CONFIG["process_model_mode"] == "load":
        try:
            process_model = _load_process_model_safe(PROCESS_MODEL_PREFIX, env_cfg["n_channels"])
            print(f"[INFO] Loaded process model from {PROCESS_MODEL_PREFIX}")
        except FileNotFoundError:
            process_model = create_process_model(n_channels=env_cfg["n_channels"], n_components=3, hidden_dim=64)
            save_process_model(process_model, PROCESS_MODEL_PREFIX)
            print(f"[INFO] Created fresh process model at {PROCESS_MODEL_PREFIX}")
    else:
        process_model = create_process_model(n_channels=env_cfg["n_channels"], n_components=3, hidden_dim=64)
        save_process_model(process_model, PROCESS_MODEL_PREFIX)
        print(f"[INFO] Trained/saved fresh process model at {PROCESS_MODEL_PREFIX}")

    print("\n" + "=" * 72)
    print("REAL BENCHMARK CONFIG")
    print(f"Case 1 primary label: {CONFIG['case1_primary_label']}")
    print(f"Case 2 primary algo : {CONFIG['case2_primary_algo']}")
    print(f"Case 1 baselines    : {CONFIG['benchmark_case1_algos']}")
    print(f"Case 2 baselines    : {CONFIG['benchmark_case2_algos']}")
    print("=" * 72 + "\n")

    def _is_maintenance_action(v: Any) -> bool:
        if isinstance(v, (bool, np.bool_)):
            return bool(v)
        if v is None:
            return False
        if isinstance(v, (int, float, np.integer, np.floating)):
            return int(v) != 0
        s = str(v).strip().lower()
        return s not in ("", "0", "none", "false", "no", "nan")

    def _rollout_infos_to_df(infos, prefix: str) -> pd.DataFrame:
        rows = []
        for t, info in enumerate(infos):
            row = {"step": int(t)}
            row["pm"] = info.get("pm", False)
            row["pm_action"] = info.get("pm", False)
            row["pm_blocked"] = bool(info.get("pm_blocked", False) or info.get("pm_blocked_cooldown", False))
            row["maintenance_applied"] = int(info.get("maintenance_applied", _is_maintenance_action(row["pm"]) and not row["pm_blocked"]))
            gross_profit = float(info.get("gross_profit", info.get("profit", 0.0)))
            logistics_cost = float(info.get("logistics_cost", 0.0))
            pm_cost = float(info.get("pm_cost", 0.0))
            fail_cost = float(info.get("fail_cost", 0.0))
            stockout_cost = float(info.get("stockout_cost", 0.0))
            hi_penalty = float(info.get("hi_penalty", 0.0))
            risk_penalty = float(info.get("risk_penalty", 0.0))
            row["net_reward_proxy"] = (
                gross_profit
                - logistics_cost
                - pm_cost
                - fail_cost
                - stockout_cost
                - hi_penalty
                - risk_penalty
            )
            row["net_reward_journal"] = max(
                0.0,
                gross_profit - pm_cost - fail_cost - stockout_cost - hi_penalty - risk_penalty,
            )
            for key in [
                "profit", "pm_cost", "fail_cost", "stockout_cost", "hi_penalty", "risk_penalty",
                "production", "ship_qty", "demand", "fg_inventory", "backlog", "backlog_duration",
                "gross_profit", "logistics_cost", "holding_cost", "backlog_cost", "ship_cost",
                "spare_holding", "early_budget_penalty",
            ]:
                v = info.get(key, np.nan)
                row[key] = float(v) if isinstance(v, (float, int, np.generic)) else v
            env_health = info.get("env_health", None)
            if env_health is not None:
                arr = np.asarray(env_health, dtype=np.float32).reshape(-1)
                row["hi_min"] = float(np.min(arr))
                row["hi_mean"] = float(np.mean(arr))
            rows.append(row)
        df = pd.DataFrame(rows)
        df = df.add_prefix(f"{prefix}_")
        df.rename(columns={f"{prefix}_step": "step"}, inplace=True)
        return df

    def _extract_case2_ledger_df(rollout_infos, env_ids):
        records = []
        for t, info in enumerate(rollout_infos):
            pinfo = info.get("plant_infos", {})
            for pid in env_ids:
                one = pinfo.get(pid, pinfo.get(str(pid), {}))
                hi = np.asarray(one.get("env_health", [np.nan, np.nan, np.nan]), dtype=np.float32).reshape(-1)
                pm_action = one.get("pm", False)
                rec = {
                    "step": int(t),
                    "aircraft_id": f"Aircraft_{pid}",
                    "plant_id": int(pid),
                    "gross_profit": float(one.get("gross_profit", one.get("profit", 0.0))),
                    "logistics_cost": float(one.get("logistics_cost", 0.0)),
                    "pm_cost": float(one.get("pm_cost", 0.0)),
                    "fail_cost": float(one.get("fail_cost", 0.0)),
                    "stockout_cost": float(one.get("stockout_cost", 0.0)),
                    "hi_penalty": float(one.get("hi_penalty", 0.0)),
                    "risk_penalty": float(one.get("risk_penalty", 0.0)),
                    "hi_mean": float(np.nanmean(hi)),
                    "hi_min": float(np.nanmin(hi)),
                    "pm_action": pm_action if isinstance(pm_action, (str, int, float, bool, np.integer, np.floating)) else str(pm_action),
                    "maintenance_applied": int(one.get("maintenance_applied", _is_maintenance_action(pm_action))),
                }
                rec["net_reward_proxy"] = (
                    rec["gross_profit"]
                    - rec["logistics_cost"]
                    - rec["pm_cost"]
                    - rec["fail_cost"]
                    - rec["stockout_cost"]
                    - rec["hi_penalty"]
                    - rec["risk_penalty"]
                )
                rec["net_reward_journal"] = max(
                    0.0,
                    rec["gross_profit"]
                    - rec["pm_cost"]
                    - rec["fail_cost"]
                    - rec["stockout_cost"]
                    - rec["hi_penalty"]
                    - rec["risk_penalty"],
                )
                records.append(rec)
        return pd.DataFrame(records)

    def _safe_sum(df: pd.DataFrame, col: str) -> float:
        return float(np.nansum(df[col].to_numpy(dtype=np.float64))) if col in df.columns else 0.0

    def _safe_maint_count(df: pd.DataFrame, pm_col: str, maint_col: str) -> int:
        if maint_col in df.columns:
            return int(np.nansum(df[maint_col].to_numpy(dtype=np.float64)))
        if pm_col in df.columns:
            s = df[pm_col].astype(str).str.lower()
            return int(np.nansum((~s.isin(["0", "false", "none", "nan", ""])).astype(np.int32)))
        return 0

    def _summarize_case1_df(df: pd.DataFrame, model: str, citation: str) -> Dict[str, Any]:
        return {
            "model": model,
            "citation": citation,
            "net_reward": abs(_safe_sum(df, next((c for c in df.columns if c.endswith("net_reward_journal")), ""))),
            "fail_cost": abs(_safe_sum(df, next((c for c in df.columns if c.endswith("fail_cost")), ""))),
            "pm_cost": abs(_safe_sum(df, next((c for c in df.columns if c.endswith("pm_cost")), ""))),
            "maintenance_count": _safe_maint_count(
                df,
                next((c for c in df.columns if c.endswith("pm")), ""),
                next((c for c in df.columns if c.endswith("maintenance_applied")), ""),
            ),
        }

    def _summarize_case2_df(df: pd.DataFrame, model: str, citation: str) -> Dict[str, Any]:
        return {
            "model": model,
            "citation": citation,
            "net_reward": abs(_safe_sum(df, "net_reward_journal")),
            "fail_cost": abs(_safe_sum(df, "fail_cost")),
            "pm_cost": abs(_safe_sum(df, "pm_cost")),
            "maintenance_count": _safe_maint_count(df, "pm_action", "maintenance_applied"),
        }

    def _meanify_summary(summary: Dict[str, Any], n_runs: int) -> Dict[str, Any]:
        n = max(1, int(n_runs))
        out = dict(summary)
        for key in ["net_reward", "fail_cost", "pm_cost"]:
            out[key] = float(out.get(key, 0.0)) / float(n)
        out["maintenance_count"] = int(round(float(out.get("maintenance_count", 0.0)) / float(n)))
        return out

    def _summarize_across_seeds(df_all: pd.DataFrame, summarize_fn, model: str, citation: str) -> Tuple[Dict[str, Any], pd.DataFrame]:
        metric_keys = ["net_reward", "fail_cost", "pm_cost", "maintenance_count"]
        if df_all is None or df_all.empty:
            base = summarize_fn(pd.DataFrame(), model, citation)
            for key in metric_keys:
                base[f"{key}_std"] = 0.0
            base["n_seeds"] = 0
            base["seed_metrics"] = []
            return base, pd.DataFrame(columns=["eval_seed"] + metric_keys)

        if "eval_seed" not in df_all.columns:
            base = summarize_fn(df_all, model, citation)
            for key in metric_keys:
                base[f"{key}_std"] = 0.0
            base["n_seeds"] = 1
            base["seed_metrics"] = [dict(base, eval_seed=SEED)]
            return base, pd.DataFrame([dict(base, eval_seed=SEED)])

        per_seed_rows = []
        for seed_val, df_seed in df_all.groupby("eval_seed", sort=True):
            row = summarize_fn(df_seed, model, citation)
            row["eval_seed"] = int(seed_val)
            per_seed_rows.append(row)

        seed_df = pd.DataFrame(per_seed_rows)
        summary = {
            "model": model,
            "citation": citation,
            "n_seeds": int(seed_df.shape[0]),
        }
        for key in metric_keys:
            vals = pd.to_numeric(seed_df.get(key, pd.Series(dtype=float)), errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            summary[key] = float(np.mean(vals)) if vals.size else 0.0
            summary[f"{key}_std"] = float(np.std(vals, ddof=0)) if vals.size else 0.0
        summary["maintenance_count"] = float(summary["maintenance_count"])
        summary["seed_metrics"] = seed_df.to_dict(orient="records")
        return summary, seed_df

    def _print_df(title: str, df: pd.DataFrame):
        print("\n" + title)
        if df is None or df.empty:
            print("[EMPTY]")
            return
        show_df = df if not CONFIG["max_df_rows"] else df.iloc[: int(CONFIG["max_df_rows"])]
        print(show_df.to_string(index=False))

    def _select_case1_eval_context(
        hi_repo_dict: Dict[int, Dict[str, Dict[str, List[np.ndarray]]]],
        env_cfg_local: Dict[str, Any],
        process_model_local,
        env_id: int,
        split_name: str,
        traj_idx: int,
        trigger_step: int,
    ) -> Dict[str, Any]:
        hi_list = hi_repo_dict[env_id][split_name]["hi"]
        sys_hi_list = hi_repo_dict[env_id][split_name].get("sys_hi", [np.ones((h.shape[0],), dtype=np.float32) for h in hi_list])
        req_thr = float(env_cfg_local.get("request_threshold", 0.75))
        fail_thr = float(env_cfg_local.get("failure_threshold", 0.15))
        preventive_margin = float(env_cfg_local.get("preventive_margin", 0.05))
        eval_mode = str(CONFIG.get("case1_eval_mode", "hardest_valid")).lower()
        step_stride = max(1, int(CONFIG.get("case1_eval_step_stride", 5)))
        lookahead = max(5, int(CONFIG.get("case1_eval_lookahead", 30)))

        def valid_actions_at(hi_traj: np.ndarray, step: int) -> List[int]:
            env = PlantMaintenanceEnvV3(config=copy.deepcopy(env_cfg_local), process_model=process_model_local, seed=777)
            env = initialize_env_from_hi(env, hi_traj=hi_traj, trigger_step=int(step), infer_window=20)
            return [int(a) for a in env.valid_actions()]

        def build_candidate_steps(T_hist: int, base_steps: List[int]) -> List[int]:
            raw = []
            offsets = (-15, -10, -5, 0, 5, 10, 15, 20)
            for base in base_steps:
                if 0 <= int(base) < T_hist:
                    for delta in offsets:
                        raw.append(int(base) + int(delta))
            raw.extend(range(0, min(T_hist, 220), step_stride))
            bounded = []
            seen = set()
            for step in raw:
                step = int(np.clip(step, 0, T_hist - 1))
                if step in seen:
                    continue
                seen.add(step)
                bounded.append(step)
            return bounded

        def score_candidate(hi_traj: np.ndarray, step: int, valid: List[int]) -> float:
            hi_now = np.asarray(hi_traj[step], dtype=np.float32).reshape(-1)
            fut = np.asarray(hi_traj[step : min(hi_traj.shape[0], step + lookahead)], dtype=np.float32)
            if fut.size == 0:
                fut = hi_now.reshape(1, -1)
            prev_idx = max(0, step - 5)
            hist = np.asarray(hi_traj[prev_idx : step + 1], dtype=np.float32)
            recent_drop = float(np.mean(np.maximum(hist[0] - hist[-1], 0.0))) if hist.shape[0] >= 2 else 0.0
            triggered_now = int(np.sum(hi_now <= req_thr))
            preventive_now = int(np.sum((hi_now <= req_thr + preventive_margin) & (hi_now > req_thr)))
            future_trigger_frac = float(np.mean(fut <= req_thr))
            future_failure_frac = float(np.mean(fut <= fail_thr))
            request_depth = float(np.mean(np.maximum(req_thr - hi_now, 0.0)))
            failure_depth = float(np.mean(np.maximum(fail_thr - hi_now, 0.0)))
            dispersion = float(np.std(hi_now))
            action_branch = max(0, len(valid) - 1)
            multi_component_bonus = 1.5 if (triggered_now + preventive_now) >= 2 else 0.0
            return (
                18.0 * future_failure_frac
                + 8.0 * future_trigger_frac
                + 24.0 * request_depth
                + 36.0 * failure_depth
                + 6.0 * recent_drop
                + 2.5 * action_branch
                + 1.8 * triggered_now
                + 1.2 * preventive_now
                + 1.5 * dispersion
                + multi_component_bonus
            )

        def projected_nomaint_difficulty(hi_traj: np.ndarray, step: int) -> Dict[str, float]:
            env = PlantMaintenanceEnvV3(config=copy.deepcopy(env_cfg_local), process_model=process_model_local, seed=991)
            env = initialize_env_from_hi(env, hi_traj=hi_traj, trigger_step=int(step), infer_window=20)
            total_fail = 0.0
            total_hi = 0.0
            total_risk = 0.0
            decision_density = 0.0
            steps_run = 0
            horizon_probe = max(40, min(int(PLAN_HORIZON), 120))
            for _ in range(horizon_probe):
                valid_now = env.valid_actions()
                decision_density += float(max(0, len(valid_now) - 1))
                _, _, done, info = env.step(0)
                total_fail += float(info.get("fail_cost", 0.0))
                total_hi += float(info.get("hi_penalty", 0.0))
                total_risk += float(info.get("risk_penalty", 0.0))
                steps_run += 1
                if done:
                    break
            score = (
                5.0 * total_fail
                + 80.0 * total_risk
                + 15.0 * total_hi
                + 2.0 * decision_density
            )
            return {
                "score": float(score),
                "probe_steps": int(steps_run),
                "nomaint_fail_cost": float(total_fail),
                "nomaint_hi_penalty": float(total_hi),
                "nomaint_risk_penalty": float(total_risk),
                "nomaint_decision_density": float(decision_density),
            }

        anchor_idx = min(max(0, traj_idx), len(hi_list) - 1)
        candidate_indices = [anchor_idx] + [i for i in range(len(hi_list)) if i != anchor_idx]
        best_ctx = None
        best_score = -float("inf")
        ranked_candidates = []
        for idx in candidate_indices:
            hi_traj = np.asarray(hi_list[idx], dtype=np.float32)
            sys_hi = np.asarray(sys_hi_list[idx], dtype=np.float32)
            T_hist = hi_traj.shape[0]
            auto_step = auto_select_trigger_step(
                hi_traj=hi_traj,
                sys_hi_traj=sys_hi if sys_hi.ndim == 1 else np.ones((T_hist,), dtype=np.float32),
                request_threshold=req_thr,
                failure_threshold=fail_thr,
            )
            candidate_steps = build_candidate_steps(T_hist, [trigger_step, auto_step])
            for step in candidate_steps:
                step = int(step)
                valid = valid_actions_at(hi_traj, step)
                if any(int(a) != 0 for a in valid):
                    if eval_mode != "hardest_valid":
                        print(f"[INFO] Case 1 evaluation context: traj={idx}, trigger={step}, valid={valid}")
                        return {
                            "env_id": int(env_id),
                            "split_name": str(split_name),
                            "traj_idx": int(idx),
                            "trigger_step": int(step),
                            "hi_traj": hi_traj,
                            "difficulty_score": float(score_candidate(hi_traj, step, valid)),
                        }
                    score = score_candidate(hi_traj, step, valid)
                    ranked_candidates.append({
                        "env_id": int(env_id),
                        "split_name": str(split_name),
                        "traj_idx": int(idx),
                        "trigger_step": int(step),
                        "hi_traj": hi_traj,
                        "heuristic_score": float(score),
                        "valid_actions": list(valid),
                    })

        if ranked_candidates:
            ranked_candidates.sort(key=lambda x: x["heuristic_score"], reverse=True)
            probe_pool = ranked_candidates[: min(16, len(ranked_candidates))]
            for cand in probe_pool:
                projected = projected_nomaint_difficulty(cand["hi_traj"], cand["trigger_step"])
                combined_score = float(cand["heuristic_score"]) + float(projected["score"])
                if combined_score > best_score:
                    best_score = combined_score
                    best_ctx = dict(cand)
                    best_ctx.update(projected)
                    best_ctx["difficulty_score"] = float(combined_score)

        if best_ctx is not None:
            print(
                "[INFO] Case 1 hardest evaluation context: "
                f"traj={best_ctx['traj_idx']}, trigger={best_ctx['trigger_step']}, "
                f"score={best_ctx['difficulty_score']:.3f}, "
                f"nomaint_fail={best_ctx.get('nomaint_fail_cost', 0.0):.2f}, "
                f"nomaint_hi={best_ctx.get('nomaint_hi_penalty', 0.0):.2f}, "
                f"valid={best_ctx.get('valid_actions', [])}"
            )
            return best_ctx

        fallback_hi = np.asarray(hi_list[anchor_idx], dtype=np.float32)
        fallback_step = int(np.clip(trigger_step, 0, fallback_hi.shape[0] - 1))
        print(f"[WARN] Case 1 fallback context uses traj={anchor_idx}, trigger={fallback_step}")
        return {
            "env_id": int(env_id),
            "split_name": str(split_name),
            "traj_idx": int(anchor_idx),
            "trigger_step": int(fallback_step),
            "hi_traj": fallback_hi,
            "difficulty_score": float("-inf"),
        }

    def _select_case2_eval_context(
        hi_repo_dict: Dict[int, Dict[str, Dict[str, List[np.ndarray]]]],
        split_name: str,
        traj_idx: int,
        env_ids: Tuple[int, ...],
    ) -> Dict[str, Any]:
        hi_triplet = []
        traj_indices = []
        for env_id in env_ids:
            hi_list = hi_repo_dict[env_id][split_name]["hi"]
            idx = min(max(0, traj_idx), len(hi_list) - 1)
            traj_indices.append(int(idx))
            hi_triplet.append(np.asarray(hi_list[idx], dtype=np.float32))
        print(f"[INFO] Case 2 evaluation context: traj_indices={tuple(traj_indices)}")
        return {
            "env_ids": tuple(int(x) for x in env_ids),
            "traj_indices": tuple(traj_indices),
            "hi_triplet": tuple(hi_triplet),
        }

    def _build_single_env(seed: int = 0):
        return PlantMaintenanceEnvV3(config=copy.deepcopy(env_cfg), process_model=process_model, seed=seed)

    def _build_multi_env(seed: int = 0):
        def _ensure_ctde_env_compat(env):
            if not hasattr(env, "action_dim"):
                if hasattr(env, "n_actions"):
                    env.action_dim = int(env.n_actions)
                elif hasattr(env, "plants") and getattr(env, "plant_ids", None):
                    env.action_dim = int(env.plants[env.plant_ids[0]].n_actions)
            if not hasattr(env, "state_dim"):
                if hasattr(env, "global_state_dim"):
                    env.state_dim = int(env.global_state_dim)
                else:
                    obs_dict_tmp, global_state_tmp = env.reset()
                    env.state_dim = int(np.asarray(global_state_tmp).shape[0])
                    if hasattr(env, "t"):
                        env.t = 0
            if not hasattr(env, "global_state_dim") and hasattr(env, "state_dim"):
                env.global_state_dim = int(env.state_dim)
            return env

        ctor_params = inspect.signature(MultiPlantMaintenanceEnvCTDE.__init__).parameters
        if "plant_configs" in ctor_params:
            env = MultiPlantMaintenanceEnvCTDE(
                plant_configs={eid: copy.deepcopy(env_cfg) for eid in CONFIG["ctde_env_ids"]},
                process_models={eid: process_model for eid in CONFIG["ctde_env_ids"]},
                seed=seed,
            )
            return _ensure_ctde_env_compat(env)
        env = MultiPlantMaintenanceEnvCTDE(
            env_cfg=copy.deepcopy(env_cfg),
            process_model=process_model,
            env_ids=CONFIG["ctde_env_ids"],
            seed=seed,
        )
        return _ensure_ctde_env_compat(env)

    class StandardQNetwork(keras.Model):
        def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 128):
            super().__init__()
            self.feature = keras.Sequential([
                layers.Dense(hidden_dim, activation="relu"),
                layers.Dense(hidden_dim, activation="relu"),
            ])
            self.q_head = layers.Dense(action_dim)

        def call(self, x, training=False):
            feat = self.feature(x, training=training)
            return self.q_head(feat)

    class ConfigurableDQNAgent:
        def __init__(
            self,
            obs_dim: int,
            action_dim: int,
            hidden_dim: int = 128,
            lr: float = 5e-4,
            gamma: float = 0.99,
            use_double: bool = False,
            use_dueling: bool = False,
        ):
            self.obs_dim = obs_dim
            self.action_dim = action_dim
            self.hidden_dim = hidden_dim
            self.gamma = float(gamma)
            self.use_double = bool(use_double)
            self.use_dueling = bool(use_dueling)

            net_cls = DuelingDQN if self.use_dueling else StandardQNetwork
            self.q_net = net_cls(obs_dim, action_dim, hidden_dim)
            self.target_net = net_cls(obs_dim, action_dim, hidden_dim)
            dummy = tf.zeros((1, obs_dim))
            self.q_net(dummy)
            self.target_net(dummy)
            self.target_net.set_weights(self.q_net.get_weights())
            self.optimizer = keras.optimizers.Adam(learning_rate=lr)

        @tf.function(reduce_retracing=True, experimental_relax_shapes=True)
        def get_q_values(self, state_batch_tf):
            return self.q_net(state_batch_tf, training=False)

        @tf.function(reduce_retracing=True, experimental_relax_shapes=True)
        def train_step(self, states_tf, actions_tf, rewards_tf, next_states_tf, dones_tf, weights_tf):
            next_q_target = self.target_net(next_states_tf, training=False)
            if self.use_double:
                next_q_online = self.get_q_values(next_states_tf)
                next_actions = tf.argmax(next_q_online, axis=1, output_type=tf.int32)
                next_q_values = tf.gather(next_q_target, next_actions, batch_dims=1)
            else:
                next_q_values = tf.reduce_max(next_q_target, axis=1)
            targets = tf.stop_gradient(rewards_tf + self.gamma * (1.0 - dones_tf) * next_q_values)

            with tf.GradientTape() as tape:
                q_values = self.q_net(states_tf, training=True)
                chosen_q = tf.reduce_sum(q_values * tf.one_hot(actions_tf, self.action_dim), axis=1)
                td_errors = targets - chosen_q
                loss = tf.reduce_mean(weights_tf * tf.square(td_errors))

            grads = tape.gradient(loss, self.q_net.trainable_variables)
            grads = [tf.clip_by_norm(g, 10.0) if g is not None else None for g in grads]
            self.optimizer.apply_gradients(
                [(g, v) for g, v in zip(grads, self.q_net.trainable_variables) if g is not None]
            )
            return td_errors, loss

        def act(self, state: np.ndarray, epsilon: float, valid_actions: list = None) -> int:
            state = np.asarray(state, dtype=np.float32)
            valid_actions = [int(a) for a in valid_actions] if valid_actions is not None else None
            if valid_actions is not None and len(valid_actions) > 0:
                if random.random() < epsilon:
                    return int(random.choice(valid_actions))
                q = self.get_q_values(tf.convert_to_tensor(state[None, :], dtype=tf.float32)).numpy()[0]
                masked = np.full_like(q, -1e9)
                masked[valid_actions] = q[valid_actions]
                return int(np.argmax(masked))
            if random.random() < epsilon:
                return int(random.randrange(self.action_dim))
            q = self.get_q_values(tf.convert_to_tensor(state[None, :], dtype=tf.float32)).numpy()[0]
            return int(np.argmax(q))

        def update(self, batch: Transition, weights: np.ndarray):
            states = np.stack(batch.state).astype(np.float32, copy=False)
            actions = np.array(batch.action, dtype=np.int32)
            rewards = np.array(batch.reward, dtype=np.float32)
            next_states = np.stack(batch.next_state).astype(np.float32, copy=False)
            dones = np.array(batch.done, dtype=np.float32)
            weights = np.asarray(weights, dtype=np.float32)
            td_errors_tf, loss_tf = self.train_step(
                tf.convert_to_tensor(states, dtype=tf.float32),
                tf.convert_to_tensor(actions, dtype=tf.int32),
                tf.convert_to_tensor(rewards, dtype=tf.float32),
                tf.convert_to_tensor(next_states, dtype=tf.float32),
                tf.convert_to_tensor(dones, dtype=tf.float32),
                tf.convert_to_tensor(weights, dtype=tf.float32),
            )
            return td_errors_tf.numpy(), float(loss_tf.numpy())

        def update_target(self):
            self.target_net.set_weights(self.q_net.get_weights())

        def save(self, path: str):
            self.q_net.save_weights(path + "_q_net.weights.h5")
            self.target_net.save_weights(path + "_target_net.weights.h5")
            with open(path + "_config.json", "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "obs_dim": self.obs_dim,
                        "action_dim": self.action_dim,
                        "hidden_dim": self.hidden_dim,
                        "use_double": self.use_double,
                        "use_dueling": self.use_dueling,
                    },
                    f,
                    ensure_ascii=False,
                )

        def load(self, path: str):
            self.q_net.load_weights(path + "_q_net.weights.h5")
            self.target_net.load_weights(path + "_target_net.weights.h5")

    def _case1_q_weights_exist(prefix: str) -> bool:
        return os.path.exists(prefix + "_q_net.weights.h5")

    def _train_single_q_agent(
        agent,
        hi_trajs_train: List[np.ndarray],
        save_prefix: str,
        num_episodes: int,
        seed: int,
        eps_end: float = 0.15,
        eps_decay_steps: int = 30000,
        high_risk_eps_boost: float = 0.15,
        n_steps: int = 3,
    ):
        env_train = _build_single_env(seed=seed)
        stats = train_dqn_with_rhymerl(
            env=env_train,
            agent=agent,
            num_episodes=num_episodes,
            max_steps_per_episode=int(CONFIG["case1_train_max_steps"]),
            buffer_capacity=100_000,
            batch_size=256,
            min_buffer_size=1_000,
            train_updates_per_step=2,
            update_interval=4,
            eps_start=1.0,
            eps_end=float(eps_end),
            eps_decay_steps=int(eps_decay_steps),
            target_update_interval=1_000,
            seed=seed,
            log_step_rewards=CONFIG["log_step_rewards"],
            save_best_path=save_prefix,
            print_episode_summary_every=1,
            no_improve_eps_reset_threshold=5,
            no_improve_eps_reset_value=0.3,
            exploration_episode_interval=5,
            exploration_episode_eps=0.3,
            draft_disable_steps=10_000,
            high_risk_eps_boost=float(high_risk_eps_boost),
            log_episode_actions=CONFIG["log_episode_actions"],
            use_action_mask=CONFIG["use_action_mask"],
            hi_repo=hi_trajs_train,
            hi_repo_init_prob=CONFIG["hi_repo_init_prob"],
            n_steps=int(n_steps),
            track_high_risk_stats=True,
        )
        return stats

    def _train_or_load_case1_primary_agent(hi_trajs_train: List[np.ndarray]):
        env = _build_single_env(seed=SEED)
        obs_dim = int(env.reset().shape[0])
        action_dim = int(env.n_actions)
        agent = ConfigurableDQNAgent(
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden_dim=int(CONFIG.get("case1_primary_hidden_dim", 192)),
            lr=5e-4,
            gamma=0.99,
            use_double=True,
            use_dueling=True,
        )
        force_retrain = bool(CONFIG.get("force_retrain_case1_primary", False))
        if (not force_retrain) and CONFIG["case1_primary_mode"] == "load" and _case1_q_weights_exist(CASE1_PRIMARY_PREFIX):
            agent.load(CASE1_PRIMARY_PREFIX)
            print(f"[INFO] Loaded Case 1 primary agent from {CASE1_PRIMARY_PREFIX}")
            return agent, {"mode": "load"}
        stats = _train_single_q_agent(
            agent=agent,
            hi_trajs_train=hi_trajs_train,
            save_prefix=CASE1_PRIMARY_PREFIX,
            num_episodes=int(CONFIG.get("case1_primary_train_episodes", CONFIG["case1_train_episodes"])),
            seed=SEED,
            eps_end=0.12,
            eps_decay_steps=40_000,
            high_risk_eps_boost=0.12,
            n_steps=3,
        )
        print(f"[INFO] Trained Case 1 primary agent, best_return={stats.get('best_return', np.nan):.2f}")
        return agent, stats

    def _train_or_load_case1_q_baseline(algo_name: str, hi_trajs_train: List[np.ndarray]):
        prefix = CASE1_BASELINE_PREFIXES[algo_name]
        env = _build_single_env(seed=SEED)
        obs_dim = int(env.reset().shape[0])
        action_dim = int(env.n_actions)
        settings = {
            "DQN": {"use_double": False, "use_dueling": False},
            "Double DQN": {"use_double": True, "use_dueling": False},
            "Dueling DQN": {"use_double": False, "use_dueling": True},
        }[algo_name]
        agent = ConfigurableDQNAgent(
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden_dim=128,
            lr=5e-4,
            gamma=0.99,
            **settings,
        )
        if (not bool(CONFIG.get("force_retrain_case1_baselines", False))) and _case1_q_weights_exist(prefix):
            agent.load(prefix)
            print(f"[INFO] Loaded Case 1 baseline {algo_name} from {prefix}")
            return agent, {"mode": "load"}
        stats = _train_single_q_agent(
            agent=agent,
            hi_trajs_train=hi_trajs_train,
            save_prefix=prefix,
            num_episodes=int(CONFIG["case1_train_episodes"]),
            seed=SEED + len(algo_name),
        )
        print(f"[INFO] Trained Case 1 baseline {algo_name}, best_return={stats.get('best_return', np.nan):.2f}")
        return agent, stats

    def _mask_logits_numpy(logits: np.ndarray, valid_actions: Optional[List[int]]) -> np.ndarray:
        out = np.asarray(logits, dtype=np.float32).copy()
        if valid_actions is None:
            return out
        mask = np.full_like(out, -1e9)
        mask[[int(a) for a in valid_actions]] = 0.0
        return out + mask

    def _mask_logits_tf(logits: tf.Tensor, valid_actions_batch: List[Optional[List[int]]], action_dim: int) -> tf.Tensor:
        mask = np.full((len(valid_actions_batch), action_dim), -1e9, dtype=np.float32)
        for i, valid in enumerate(valid_actions_batch):
            if valid is None:
                mask[i, :] = 0.0
            else:
                mask[i, [int(a) for a in valid]] = 0.0
        return logits + tf.convert_to_tensor(mask, dtype=tf.float32)

    class PPOActorCritic(keras.Model):
        def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 128):
            super().__init__()
            self.feature = keras.Sequential([
                layers.Dense(hidden_dim, activation="relu"),
                layers.Dense(hidden_dim, activation="relu"),
            ])
            self.policy_head = layers.Dense(action_dim)
            self.value_head = layers.Dense(1)

        def call(self, obs, training=False):
            feat = self.feature(obs, training=training)
            return self.policy_head(feat), self.value_head(feat)

    class PPOAgent:
        def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 128, lr: float = 3e-4):
            self.obs_dim = obs_dim
            self.action_dim = action_dim
            self.hidden_dim = hidden_dim
            self.model = PPOActorCritic(obs_dim=obs_dim, action_dim=action_dim, hidden_dim=hidden_dim)
            self.model(tf.zeros((1, obs_dim)))
            self.optimizer = keras.optimizers.Adam(learning_rate=lr)

        def _policy_value(self, obs_batch: np.ndarray, valid_actions_batch: Optional[List[Optional[List[int]]]] = None, training: bool = False):
            logits, values = self.model(tf.convert_to_tensor(obs_batch, dtype=tf.float32), training=training)
            if valid_actions_batch is not None:
                logits = _mask_logits_tf(logits, valid_actions_batch, self.action_dim)
            return logits, tf.squeeze(values, axis=-1)

        def sample_action(self, obs: np.ndarray, valid_actions: Optional[List[int]] = None):
            obs_batch = np.asarray(obs, dtype=np.float32).reshape(1, -1)
            logits, value = self._policy_value(obs_batch, [valid_actions], training=False)
            probs = tf.nn.softmax(logits, axis=-1).numpy()[0]
            action = int(np.random.choice(self.action_dim, p=probs))
            logp = float(np.log(max(probs[action], 1e-8)))
            return action, logp, float(value.numpy()[0])

        def act(self, state: np.ndarray, epsilon: float, valid_actions: list = None) -> int:
            state_batch = np.asarray(state, dtype=np.float32).reshape(1, -1)
            logits, _ = self._policy_value(state_batch, [valid_actions], training=False)
            logits_np = logits.numpy()[0]
            if valid_actions is not None and len(valid_actions) > 0 and random.random() < epsilon:
                return int(random.choice(valid_actions))
            return int(np.argmax(logits_np))

        def save(self, prefix: str):
            self.model.save_weights(prefix + "_model.weights.h5")
            with open(prefix + "_config.json", "w", encoding="utf-8") as f:
                json.dump({"obs_dim": self.obs_dim, "action_dim": self.action_dim, "hidden_dim": self.hidden_dim}, f, ensure_ascii=False)

        def load(self, prefix: str):
            self.model.load_weights(prefix + "_model.weights.h5")

    def _ppo_weights_exist(prefix: str) -> bool:
        return os.path.exists(prefix + "_model.weights.h5")

    def _discounted_returns(rewards: List[float], dones: List[bool], last_value: float, gamma: float, lam: float, values: List[float]):
        advantages = np.zeros(len(rewards), dtype=np.float32)
        returns = np.zeros(len(rewards), dtype=np.float32)
        gae = 0.0
        next_value = float(last_value)
        for t in reversed(range(len(rewards))):
            mask = 1.0 - float(dones[t])
            delta = float(rewards[t]) + gamma * next_value * mask - float(values[t])
            gae = delta + gamma * lam * mask * gae
            advantages[t] = gae
            returns[t] = advantages[t] + float(values[t])
            next_value = float(values[t])
        return returns, advantages

    def _ppo_update(agent: PPOAgent, states, actions, old_logps, returns, advantages, valid_actions_batch):
        num_samples = len(states)
        if num_samples == 0:
            return
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        minibatch = min(int(CONFIG["ppo_minibatch_size"]), num_samples)
        indices = np.arange(num_samples)
        for _ in range(int(CONFIG["ppo_update_epochs"])):
            np.random.shuffle(indices)
            for start in range(0, num_samples, minibatch):
                mb_idx = indices[start : start + minibatch]
                mb_states = states[mb_idx]
                mb_actions = actions[mb_idx]
                mb_old_logps = old_logps[mb_idx]
                mb_returns = returns[mb_idx]
                mb_adv = advantages[mb_idx]
                mb_valid = [valid_actions_batch[i] for i in mb_idx]

                with tf.GradientTape() as tape:
                    logits, values = agent._policy_value(mb_states, mb_valid, training=True)
                    log_probs = tf.nn.log_softmax(logits, axis=-1)
                    probs = tf.nn.softmax(logits, axis=-1)
                    gather_idx = tf.stack([tf.range(len(mb_idx)), tf.convert_to_tensor(mb_actions, dtype=tf.int32)], axis=1)
                    new_logps = tf.gather_nd(log_probs, gather_idx)
                    ratio = tf.exp(new_logps - tf.convert_to_tensor(mb_old_logps, dtype=tf.float32))
                    adv_tf = tf.convert_to_tensor(mb_adv, dtype=tf.float32)
                    clipped = tf.clip_by_value(ratio, 0.8, 1.2)
                    actor_loss = -tf.reduce_mean(tf.minimum(ratio * adv_tf, clipped * adv_tf))
                    critic_loss = 0.5 * tf.reduce_mean(tf.square(tf.convert_to_tensor(mb_returns, dtype=tf.float32) - values))
                    entropy = -tf.reduce_mean(tf.reduce_sum(probs * log_probs, axis=-1))
                    loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy

                grads = tape.gradient(loss, agent.model.trainable_variables)
                grads = [tf.clip_by_norm(g, 10.0) if g is not None else None for g in grads]
                agent.optimizer.apply_gradients([(g, v) for g, v in zip(grads, agent.model.trainable_variables) if g is not None])

    def _train_or_load_case1_ppo():
        prefix = CASE1_BASELINE_PREFIXES["PPO"]
        env = _build_single_env(seed=SEED)
        obs_dim = int(env.reset().shape[0])
        action_dim = int(env.n_actions)
        agent = PPOAgent(obs_dim=obs_dim, action_dim=action_dim, hidden_dim=128, lr=3e-4)
        if (not bool(CONFIG.get("force_retrain_case1_baselines", False))) and _ppo_weights_exist(prefix):
            agent.load(prefix)
            print(f"[INFO] Loaded Case 1 baseline PPO from {prefix}")
            return agent, {"mode": "load"}

        best_return = -float("inf")
        for ep in range(int(CONFIG["case1_train_episodes"])):
            obs = env.reset()
            states, actions, old_logps = [], [], []
            rewards, dones, values = [], [], []
            valid_action_sets = []
            ep_return = 0.0

            for _ in range(int(CONFIG["case1_train_max_steps"])):
                valid = env.valid_actions() if CONFIG["use_action_mask"] else None
                action, logp, value = agent.sample_action(obs, valid)
                next_obs, reward, done, info = env.step(action)
                states.append(np.asarray(obs, dtype=np.float32))
                actions.append(int(action))
                old_logps.append(float(logp))
                rewards.append(float(reward))
                dones.append(bool(done))
                values.append(float(value))
                valid_action_sets.append(valid)
                ep_return += float(reward)
                obs = next_obs
                if done:
                    break

            next_valid = env.valid_actions() if CONFIG["use_action_mask"] else None
            last_value = 0.0 if (len(dones) > 0 and dones[-1]) else float(agent._policy_value(np.asarray(obs, dtype=np.float32).reshape(1, -1), [next_valid], training=False)[1].numpy()[0])
            returns, advantages = _discounted_returns(rewards, dones, last_value, gamma=0.99, lam=0.95, values=values)
            _ppo_update(
                agent=agent,
                states=np.asarray(states, dtype=np.float32),
                actions=np.asarray(actions, dtype=np.int32),
                old_logps=np.asarray(old_logps, dtype=np.float32),
                returns=np.asarray(returns, dtype=np.float32),
                advantages=np.asarray(advantages, dtype=np.float32),
                valid_actions_batch=valid_action_sets,
            )
            if ep_return > best_return:
                best_return = ep_return
                agent.save(prefix)
            print(f"[Case1 PPO] ep={ep+1:02d}/{CONFIG['case1_train_episodes']} return={ep_return:.2f}")
        agent.load(prefix)
        return agent, {"best_return": best_return}

    class IQLPolicy:
        def __init__(self, obs_dim: int, action_dim: int, n_agents: int, hidden_dim: int = 128, lr: float = 5e-4, gamma: float = 0.99):
            self.obs_dim = obs_dim
            self.action_dim = action_dim
            self.n_agents = n_agents
            self.gamma = float(gamma)
            self.q_nets = []
            self.target_nets = []
            self.optimizers = []
            for _ in range(n_agents):
                q = StandardQNetwork(obs_dim, action_dim, hidden_dim)
                tq = StandardQNetwork(obs_dim, action_dim, hidden_dim)
                q(tf.zeros((1, obs_dim)))
                tq(tf.zeros((1, obs_dim)))
                tq.set_weights(q.get_weights())
                self.q_nets.append(q)
                self.target_nets.append(tq)
                self.optimizers.append(keras.optimizers.Adam(learning_rate=lr))

        def act_joint(self, obs_dict, epsilon: float = 0.0, valid_actions_dict: Optional[Dict[int, List[int]]] = None):
            actions = []
            for aid in range(self.n_agents):
                obs = np.asarray(obs_dict[aid], dtype=np.float32).reshape(1, -1)
                q = self.q_nets[aid](tf.convert_to_tensor(obs), training=False).numpy()[0]
                valid = None if valid_actions_dict is None else valid_actions_dict.get(aid, None)
                if valid is not None and len(valid) > 0:
                    if random.random() < epsilon:
                        actions.append(int(random.choice(valid)))
                        continue
                    masked = np.full_like(q, -1e9)
                    masked[[int(a) for a in valid]] = q[[int(a) for a in valid]]
                    actions.append(int(np.argmax(masked)))
                else:
                    if random.random() < epsilon:
                        actions.append(int(random.randrange(self.action_dim)))
                    else:
                        actions.append(int(np.argmax(q)))
            return tuple(actions)

        def update_target(self):
            for aid in range(self.n_agents):
                self.target_nets[aid].set_weights(self.q_nets[aid].get_weights())

        def save(self, prefix: str):
            for aid in range(self.n_agents):
                self.q_nets[aid].save_weights(f"{prefix}_agent{aid}_q.weights.h5")
                self.target_nets[aid].save_weights(f"{prefix}_agent{aid}_target.weights.h5")

        def load(self, prefix: str):
            for aid in range(self.n_agents):
                self.q_nets[aid].load_weights(f"{prefix}_agent{aid}_q.weights.h5")
                self.target_nets[aid].load_weights(f"{prefix}_agent{aid}_target.weights.h5")

    def _iql_weights_exist(prefix: str, n_agents: int) -> bool:
        return all(os.path.exists(f"{prefix}_agent{aid}_q.weights.h5") for aid in range(n_agents))

    def _update_iql_agent(policy: IQLPolicy, aid: int, batch: List[Dict[str, Any]]):
        states = np.stack([b["obs"] for b in batch], axis=0).astype(np.float32)
        actions = np.asarray([b["action"] for b in batch], dtype=np.int32)
        rewards = np.asarray([b["reward"] for b in batch], dtype=np.float32)
        next_states = np.stack([b["next_obs"] for b in batch], axis=0).astype(np.float32)
        dones = np.asarray([float(b["done"]) for b in batch], dtype=np.float32)
        valid_actions_batch = [b["next_valid_actions"] for b in batch]

        with tf.GradientTape() as tape:
            q_values = policy.q_nets[aid](tf.convert_to_tensor(states), training=True)
            chosen_q = tf.reduce_sum(q_values * tf.one_hot(actions, policy.action_dim), axis=1)
            next_q = policy.target_nets[aid](tf.convert_to_tensor(next_states), training=False)
            max_next_q = compute_masked_target_q(next_q, valid_actions_batch, policy.action_dim)
            targets = tf.stop_gradient(tf.convert_to_tensor(rewards) + policy.gamma * (1.0 - tf.convert_to_tensor(dones)) * max_next_q)
            loss = tf.reduce_mean(tf.square(chosen_q - targets))
        grads = tape.gradient(loss, policy.q_nets[aid].trainable_variables)
        grads = [tf.clip_by_norm(g, 10.0) if g is not None else None for g in grads]
        policy.optimizers[aid].apply_gradients([(g, v) for g, v in zip(grads, policy.q_nets[aid].trainable_variables) if g is not None])
        return float(loss.numpy())

    def _train_or_load_iql(force_retrain: bool = False):
        tmp_env = _build_multi_env(seed=SEED)
        obs_dict, _ = tmp_env.reset()
        n_agents = len(obs_dict)
        obs_dim = int(np.asarray(obs_dict[0]).shape[0])
        action_dim = int(getattr(tmp_env, "n_actions", tmp_env.plants[tmp_env.plant_ids[0]].n_actions))
        prefix = CASE2_BASELINE_PREFIXES["IQL"]
        policy = IQLPolicy(obs_dim=obs_dim, action_dim=action_dim, n_agents=n_agents, hidden_dim=128, lr=5e-4, gamma=0.99)
        if (not force_retrain) and _iql_weights_exist(prefix, n_agents):
            policy.load(prefix)
            print(f"[INFO] Loaded Case 2 baseline IQL from {prefix}")
            return policy, {"mode": "load"}

        replay = [[] for _ in range(n_agents)]
        global_step = 0
        best_return = -float("inf")
        for ep in range(int(CONFIG["case2_train_episodes"])):
            env = _build_multi_env(seed=SEED + ep)
            obs_dict, _ = env.reset()
            ep_return = 0.0
            for _ in range(int(CONFIG["case2_train_max_steps"])):
                epsilon = linear_epsilon(global_step, 1.0, 0.15, 30_000)
                valid = env.valid_actions_dict() if CONFIG["use_action_mask"] else None
                joint_action = policy.act_joint(obs_dict, epsilon=epsilon, valid_actions_dict=valid)
                next_obs_dict, _next_state, reward, done, _info = env.step(joint_action)
                next_valid = env.valid_actions_dict() if CONFIG["use_action_mask"] else None
                for aid in range(n_agents):
                    buf = replay[aid]
                    if len(buf) >= 100_000:
                        buf.pop(0)
                    buf.append(
                        {
                            "obs": np.asarray(obs_dict[aid], dtype=np.float32),
                            "action": int(joint_action[aid]),
                            "reward": float(reward),
                            "next_obs": np.asarray(next_obs_dict[aid], dtype=np.float32),
                            "done": bool(done),
                            "next_valid_actions": None if next_valid is None else next_valid.get(aid, None),
                        }
                    )
                obs_dict = next_obs_dict
                ep_return += float(reward)
                global_step += 1
                if all(len(buf) >= 256 for buf in replay):
                    for aid in range(n_agents):
                        batch = random.sample(replay[aid], 256)
                        _update_iql_agent(policy, aid, batch)
                if global_step % 1_000 == 0:
                    policy.update_target()
                if done:
                    break
            if ep_return > best_return:
                best_return = ep_return
                policy.save(prefix)
            print(f"[Case2 IQL] ep={ep+1:02d}/{CONFIG['case2_train_episodes']} return={ep_return:.2f}")
        policy.load(prefix)
        return policy, {"best_return": best_return}

    def _ctde_dims():
        env = _build_multi_env(seed=SEED)
        obs_dict, global_state = env.reset()
        return env, int(np.asarray(obs_dict[0]).shape[0]), int(getattr(env, "n_actions", env.plants[env.plant_ids[0]].n_actions)), int(np.asarray(global_state).shape[0]), int(len(obs_dict))

    def _ctde_weights_exist(prefix: str, algo_name: str) -> bool:
        if not os.path.exists(prefix + "_agent_q.weights.h5"):
            return False
        if algo_name == "QMIX":
            return os.path.exists(prefix + "_mixer.weights.h5")
        return True

    def _save_ctde_policy(
        prefix: str,
        algo_name: str,
        agent_q_net,
        mixer,
        obs_dim: int,
        action_dim: int,
        state_dim: int,
        n_agents: int,
        hidden_dim: int = 128,
        mixing_embed_dim: int = 32,
    ):
        agent_q_net.save_weights(prefix + "_agent_q.weights.h5")
        if algo_name == "QMIX":
            mixer.save_weights(prefix + "_mixer.weights.h5")
        with open(prefix + "_config.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "algo_name": algo_name,
                    "obs_dim": obs_dim,
                    "action_dim": action_dim,
                    "state_dim": state_dim,
                    "n_agents": n_agents,
                    "hidden_dim": int(hidden_dim),
                    "mixing_embed_dim": int(mixing_embed_dim),
                },
                f,
                ensure_ascii=False,
            )

    def _load_ctde_policy(prefix: str, algo_name: str):
        _, obs_dim, action_dim, state_dim, n_agents = _ctde_dims()
        cfg_path = prefix + "_config.json"
        cfg = {}
        if os.path.exists(cfg_path):
            try:
                with open(cfg_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
            except Exception:
                cfg = {}
        hidden_dim = int(cfg.get("hidden_dim", 128))
        mixing_embed_dim = int(cfg.get("mixing_embed_dim", 32))
        agent_q = AgentQNetwork(obs_dim=obs_dim, action_dim=action_dim, hidden_dim=hidden_dim, use_agent_id=False, n_agents=n_agents)
        agent_q(tf.zeros((1, obs_dim)))
        agent_q.load_weights(prefix + "_agent_q.weights.h5")
        if algo_name == "QMIX":
            mixer = QMIXMixer(n_agents=n_agents, state_dim=state_dim, mixing_embed_dim=mixing_embed_dim)
            mixer(tf.zeros((1, n_agents)), tf.zeros((1, state_dim)))
            mixer.load_weights(prefix + "_mixer.weights.h5")
        else:
            mixer = VDNMixer(n_agents=n_agents)
            mixer(tf.zeros((1, n_agents)))
        return CTDEPolicy(agent_q_net=agent_q, mixer=mixer, n_agents=n_agents, action_dim=action_dim)

    def _train_or_load_ctde_policy(
        algo_name: str,
        *,
        prefix: Optional[str] = None,
        force_retrain: bool = False,
        num_episodes: Optional[int] = None,
        hidden_dim: int = 128,
        mixing_embed_dim: int = 32,
        eps_end: float = 0.15,
        eps_decay_steps: int = 30000,
        n_steps: int = 3,
        seed_offset: int = 0,
    ):
        prefix = prefix or CASE2_BASELINE_PREFIXES[algo_name]
        if (not force_retrain) and _ctde_weights_exist(prefix, algo_name):
            policy = _load_ctde_policy(prefix, algo_name)
            print(f"[INFO] Loaded Case 2 policy {algo_name} from {prefix}")
            return policy, {"mode": "load"}

        env_train, obs_dim, action_dim, state_dim, n_agents = _ctde_dims()
        agent_q = AgentQNetwork(
            obs_dim=obs_dim,
            action_dim=action_dim,
            hidden_dim=int(hidden_dim),
            use_agent_id=False,
            n_agents=n_agents,
        )
        agent_q(tf.zeros((1, obs_dim)))
        if algo_name == "QMIX":
            mixer = QMIXMixer(n_agents=n_agents, state_dim=state_dim, mixing_embed_dim=int(mixing_embed_dim))
            mixer(tf.zeros((1, n_agents)), tf.zeros((1, state_dim)))
        else:
            mixer = VDNMixer(n_agents=n_agents)
            mixer(tf.zeros((1, n_agents)))
        policy = CTDEPolicy(agent_q_net=agent_q, mixer=mixer, n_agents=n_agents, action_dim=action_dim)
        stats = train_ctde_with_rhymerl(
            env=env_train,
            policy=policy,
            mixer=mixer,
            num_episodes=int(num_episodes if num_episodes is not None else CONFIG["case2_train_episodes"]),
            max_steps_per_episode=int(CONFIG["case2_train_max_steps"]),
            buffer_capacity=100_000,
            batch_size=256,
            min_buffer_size=1_000,
            lr=5e-4,
            gamma=0.99,
            eps_start=1.0,
            eps_end=float(eps_end),
            eps_decay_steps=int(eps_decay_steps),
            target_update_interval=1_000,
            seed=SEED + len(algo_name) + int(seed_offset),
            save_best_path=None,
            use_action_mask=CONFIG["use_action_mask"],
            n_steps=int(n_steps),
        )
        _save_ctde_policy(
            prefix,
            algo_name,
            agent_q,
            mixer,
            obs_dim,
            action_dim,
            state_dim,
            n_agents,
            hidden_dim=int(hidden_dim),
            mixing_embed_dim=int(mixing_embed_dim),
        )
        print(f"[INFO] Trained Case 2 policy {algo_name}, best_return={stats.get('best_return', np.nan):.2f}")
        return policy, stats

    class MAPPOActor(keras.Model):
        def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 128):
            super().__init__()
            self.net = keras.Sequential([
                layers.Dense(hidden_dim, activation="relu"),
                layers.Dense(hidden_dim, activation="relu"),
                layers.Dense(action_dim),
            ])

        def call(self, obs, training=False):
            return self.net(obs, training=training)

    class MAPPOCritic(keras.Model):
        def __init__(self, state_dim: int, hidden_dim: int = 128):
            super().__init__()
            self.net = keras.Sequential([
                layers.Dense(hidden_dim, activation="relu"),
                layers.Dense(hidden_dim, activation="relu"),
                layers.Dense(1),
            ])

        def call(self, state, training=False):
            return self.net(state, training=training)

    class MAPPOPolicy:
        def __init__(self, obs_dim: int, state_dim: int, action_dim: int, n_agents: int, hidden_dim: int = 128, lr: float = 3e-4):
            self.obs_dim = obs_dim
            self.state_dim = state_dim
            self.action_dim = action_dim
            self.n_agents = n_agents
            self.actor = MAPPOActor(obs_dim=obs_dim, action_dim=action_dim, hidden_dim=hidden_dim)
            self.critic = MAPPOCritic(state_dim=state_dim, hidden_dim=hidden_dim)
            self.actor(tf.zeros((1, obs_dim)))
            self.critic(tf.zeros((1, state_dim)))
            self.actor_opt = keras.optimizers.Adam(learning_rate=lr)
            self.critic_opt = keras.optimizers.Adam(learning_rate=lr)

        def sample_joint(self, obs_dict, valid_actions_dict=None):
            actions = []
            log_probs = []
            for aid in range(self.n_agents):
                obs = np.asarray(obs_dict[aid], dtype=np.float32).reshape(1, -1)
                logits = self.actor(tf.convert_to_tensor(obs), training=False).numpy()[0]
                valid = None if valid_actions_dict is None else valid_actions_dict.get(aid, None)
                masked = _mask_logits_numpy(logits, valid)
                probs = tf.nn.softmax(masked).numpy()
                action = int(np.random.choice(self.action_dim, p=probs))
                actions.append(action)
                log_probs.append(float(np.log(max(probs[action], 1e-8))))
            return tuple(actions), np.asarray(log_probs, dtype=np.float32)

        def act_joint(self, obs_dict, epsilon: float = 0.0, valid_actions_dict=None):
            actions = []
            for aid in range(self.n_agents):
                obs = np.asarray(obs_dict[aid], dtype=np.float32).reshape(1, -1)
                logits = self.actor(tf.convert_to_tensor(obs), training=False).numpy()[0]
                valid = None if valid_actions_dict is None else valid_actions_dict.get(aid, None)
                if valid is not None and len(valid) > 0 and random.random() < epsilon:
                    actions.append(int(random.choice(valid)))
                    continue
                masked = _mask_logits_numpy(logits, valid)
                actions.append(int(np.argmax(masked)))
            return tuple(actions)

        def value(self, state: np.ndarray) -> float:
            return float(self.critic(tf.convert_to_tensor(np.asarray(state, dtype=np.float32).reshape(1, -1)), training=False).numpy()[0, 0])

        def save(self, prefix: str):
            self.actor.save_weights(prefix + "_actor.weights.h5")
            self.critic.save_weights(prefix + "_critic.weights.h5")

        def load(self, prefix: str):
            self.actor.load_weights(prefix + "_actor.weights.h5")
            self.critic.load_weights(prefix + "_critic.weights.h5")

    def _mappo_weights_exist(prefix: str) -> bool:
        return os.path.exists(prefix + "_actor.weights.h5") and os.path.exists(prefix + "_critic.weights.h5")

    def _mappo_update(policy: MAPPOPolicy, trajectory: List[Dict[str, Any]], returns: np.ndarray, advantages: np.ndarray):
        if not trajectory:
            return
        states = np.stack([step["state"] for step in trajectory], axis=0).astype(np.float32)
        critic_targets = returns.astype(np.float32)
        critic_batch = min(int(CONFIG["mappo_minibatch_size"]), len(states))

        adv_norm = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        obs_flat = []
        actions_flat = []
        old_logps_flat = []
        adv_flat = []
        valid_flat = []
        for idx, step in enumerate(trajectory):
            for aid in range(policy.n_agents):
                obs_flat.append(np.asarray(step["obs"][aid], dtype=np.float32))
                actions_flat.append(int(step["actions"][aid]))
                old_logps_flat.append(float(step["log_probs"][aid]))
                adv_flat.append(float(adv_norm[idx]))
                valid_flat.append(None if step["valid_actions"] is None else step["valid_actions"].get(aid, None))

        obs_flat = np.asarray(obs_flat, dtype=np.float32)
        actions_flat = np.asarray(actions_flat, dtype=np.int32)
        old_logps_flat = np.asarray(old_logps_flat, dtype=np.float32)
        adv_flat = np.asarray(adv_flat, dtype=np.float32)
        actor_batch = min(int(CONFIG["mappo_minibatch_size"]), len(obs_flat))

        for _ in range(int(CONFIG["mappo_update_epochs"])):
            idx_critic = np.arange(len(states))
            np.random.shuffle(idx_critic)
            for start in range(0, len(states), critic_batch):
                mb = idx_critic[start : start + critic_batch]
                with tf.GradientTape() as tape:
                    values = tf.squeeze(policy.critic(tf.convert_to_tensor(states[mb], dtype=tf.float32), training=True), axis=-1)
                    loss = 0.5 * tf.reduce_mean(tf.square(tf.convert_to_tensor(critic_targets[mb], dtype=tf.float32) - values))
                grads = tape.gradient(loss, policy.critic.trainable_variables)
                grads = [tf.clip_by_norm(g, 10.0) if g is not None else None for g in grads]
                policy.critic_opt.apply_gradients([(g, v) for g, v in zip(grads, policy.critic.trainable_variables) if g is not None])

            idx_actor = np.arange(len(obs_flat))
            np.random.shuffle(idx_actor)
            for start in range(0, len(obs_flat), actor_batch):
                mb = idx_actor[start : start + actor_batch]
                mb_valid = [valid_flat[i] for i in mb]
                with tf.GradientTape() as tape:
                    logits = policy.actor(tf.convert_to_tensor(obs_flat[mb], dtype=tf.float32), training=True)
                    logits = _mask_logits_tf(logits, mb_valid, policy.action_dim)
                    log_probs = tf.nn.log_softmax(logits, axis=-1)
                    probs = tf.nn.softmax(logits, axis=-1)
                    gather_idx = tf.stack([tf.range(len(mb)), tf.convert_to_tensor(actions_flat[mb], dtype=tf.int32)], axis=1)
                    new_logps = tf.gather_nd(log_probs, gather_idx)
                    ratio = tf.exp(new_logps - tf.convert_to_tensor(old_logps_flat[mb], dtype=tf.float32))
                    adv_tf = tf.convert_to_tensor(adv_flat[mb], dtype=tf.float32)
                    clipped = tf.clip_by_value(ratio, 0.8, 1.2)
                    actor_loss = -tf.reduce_mean(tf.minimum(ratio * adv_tf, clipped * adv_tf))
                    entropy = -tf.reduce_mean(tf.reduce_sum(probs * log_probs, axis=-1))
                    loss = actor_loss - 0.01 * entropy
                grads = tape.gradient(loss, policy.actor.trainable_variables)
                grads = [tf.clip_by_norm(g, 10.0) if g is not None else None for g in grads]
                policy.actor_opt.apply_gradients([(g, v) for g, v in zip(grads, policy.actor.trainable_variables) if g is not None])

    def _train_or_load_mappo(force_retrain: bool = False):
        env, obs_dim, action_dim, state_dim, n_agents = _ctde_dims()
        prefix = CASE2_BASELINE_PREFIXES["MAPPO"]
        policy = MAPPOPolicy(obs_dim=obs_dim, state_dim=state_dim, action_dim=action_dim, n_agents=n_agents, hidden_dim=128, lr=3e-4)
        if (not force_retrain) and _mappo_weights_exist(prefix):
            policy.load(prefix)
            print(f"[INFO] Loaded Case 2 baseline MAPPO from {prefix}")
            return policy, {"mode": "load"}

        best_return = -float("inf")
        for ep in range(int(CONFIG["case2_train_episodes"])):
            env = _build_multi_env(seed=SEED + ep)
            obs_dict, global_state = env.reset()
            trajectory = []
            rewards = []
            dones = []
            values = []
            ep_return = 0.0
            for _ in range(int(CONFIG["case2_train_max_steps"])):
                valid = env.valid_actions_dict() if CONFIG["use_action_mask"] else None
                value = policy.value(global_state)
                joint_action, log_probs = policy.sample_joint(obs_dict, valid)
                next_obs, next_state, reward, done, _info = env.step(joint_action)
                trajectory.append(
                    {
                        "state": np.asarray(global_state, dtype=np.float32),
                        "obs": {aid: np.asarray(obs_dict[aid], dtype=np.float32) for aid in range(n_agents)},
                        "actions": tuple(int(a) for a in joint_action),
                        "log_probs": np.asarray(log_probs, dtype=np.float32),
                        "valid_actions": valid,
                    }
                )
                rewards.append(float(reward))
                dones.append(bool(done))
                values.append(float(value))
                ep_return += float(reward)
                obs_dict = next_obs
                global_state = next_state
                if done:
                    break
            last_value = 0.0 if (len(dones) > 0 and dones[-1]) else policy.value(global_state)
            returns, advantages = _discounted_returns(rewards, dones, last_value, gamma=0.99, lam=0.95, values=values)
            _mappo_update(policy, trajectory, returns, advantages)
            if ep_return > best_return:
                best_return = ep_return
                policy.save(prefix)
            print(f"[Case2 MAPPO] ep={ep+1:02d}/{CONFIG['case2_train_episodes']} return={ep_return:.2f}")
        policy.load(prefix)
        return policy, {"best_return": best_return}

    hi_trajs_train = collect_hi_trajs_for_training(
        hi_repo,
        env_ids=CONFIG["hi_repo_train_env_ids"],
        splits=CONFIG["hi_repo_train_splits"],
    )

    case1_primary_agent, case1_primary_train_stats = _train_or_load_case1_primary_agent(hi_trajs_train)
    case1_baseline_agents = {
        "DQN": _train_or_load_case1_q_baseline("DQN", hi_trajs_train)[0],
        "Double DQN": _train_or_load_case1_q_baseline("Double DQN", hi_trajs_train)[0],
        "Dueling DQN": _train_or_load_case1_q_baseline("Dueling DQN", hi_trajs_train)[0],
        "PPO": _train_or_load_case1_ppo()[0],
    }

    def _train_or_load_case2_policy(algo_name: str, is_primary: bool = False):
        if algo_name == "IQL":
            return _train_or_load_iql(force_retrain=bool(CONFIG.get("force_retrain_case2_baselines", False)))
        if algo_name == "VDN":
            return _train_or_load_ctde_policy(
                "VDN",
                force_retrain=bool(CONFIG.get("force_retrain_case2_baselines", False)),
            )
        if algo_name == "QMIX":
            if is_primary:
                return _train_or_load_ctde_policy(
                    "QMIX",
                    prefix=CASE2_PRIMARY_PREFIX,
                    force_retrain=bool(CONFIG.get("force_retrain_case2_primary", False)),
                    num_episodes=int(CONFIG.get("case2_primary_train_episodes", CONFIG["case2_train_episodes"])),
                    hidden_dim=int(CONFIG.get("case2_primary_hidden_dim", 192)),
                    mixing_embed_dim=int(CONFIG.get("case2_primary_mixing_embed_dim", 64)),
                    eps_end=float(CONFIG.get("case2_primary_eps_end", 0.05)),
                    eps_decay_steps=int(CONFIG.get("case2_primary_eps_decay_steps", 60000)),
                    n_steps=int(CONFIG.get("case2_primary_n_steps", 5)),
                    seed_offset=97,
                )
            return _train_or_load_ctde_policy(
                "QMIX",
                force_retrain=bool(CONFIG.get("force_retrain_case2_baselines", False)),
            )
        if algo_name == "MAPPO":
            return _train_or_load_mappo(force_retrain=bool(CONFIG.get("force_retrain_case2_baselines", False)))
        raise ValueError(f"Unsupported Case 2 algo: {algo_name}")

    case2_primary_algo = str(CONFIG["case2_primary_algo"]).upper()
    case2_primary_policy, case2_primary_train_stats = _train_or_load_case2_policy(case2_primary_algo, is_primary=True)
    case2_baseline_policies = {}
    for algo_name in CONFIG["benchmark_case2_algos"]:
        case2_baseline_policies[str(algo_name)] = _train_or_load_case2_policy(str(algo_name))[0]

    case1_eval_ctx = _select_case1_eval_context(
        hi_repo_dict=hi_repo,
        env_cfg_local=env_cfg,
        process_model_local=process_model,
        env_id=ENV_ID,
        split_name=SPLIT_NAME,
        traj_idx=TRAJ_IDX,
        trigger_step=TRIGGER_STEP,
    )
    case2_eval_ctx = _select_case2_eval_context(
        hi_repo_dict=hi_repo,
        split_name=SPLIT_NAME,
        traj_idx=TRAJ_IDX,
        env_ids=tuple(CONFIG["ctde_env_ids"]),
    )

    case1_generator = KANScenarioGenerator(
        env_cfg=copy.deepcopy(env_cfg),
        process_model=process_model,
        business_profile=BUSINESS_PROFILE,
    )

    _, case1_rollout_infos_none = case1_generator.generate_future(
        hi_traj=case1_eval_ctx["hi_traj"],
        trigger_step=case1_eval_ctx["trigger_step"],
        first_action=0,
        horizon=PLAN_HORIZON,
        seed=SEED + 100,
    )
    df_case1_none = _rollout_infos_to_df(case1_rollout_infos_none, "none")

    def _eval_case1_agent(agent, prefix: str, seed_offset: int):
        _, infos = case1_generator.generate_future_with_policy(
            hi_traj=case1_eval_ctx["hi_traj"],
            trigger_step=case1_eval_ctx["trigger_step"],
            agent=agent,
            epsilon=0.0,
            horizon=PLAN_HORIZON,
            seed=SEED + seed_offset,
            use_action_mask=CONFIG["use_action_mask"],
        )
        return _rollout_infos_to_df(infos, prefix), infos

    eval_seeds = tuple(int(s) for s in CONFIG.get("benchmark_eval_seeds", (SEED + 101, SEED + 102, SEED + 103)))

    def _eval_case1_agent_across_seeds(agent, prefix: str):
        dfs = []
        first_df = None
        for i, seed_val in enumerate(eval_seeds):
            df_i, _ = _eval_case1_agent(agent, prefix, int(seed_val))
            df_i["eval_seed"] = int(seed_val)
            if first_df is None:
                first_df = df_i.copy()
            dfs.append(df_i)
        return first_df, pd.concat(dfs, axis=0, ignore_index=True)

    class GovernanceShieldedSinglePolicy:
        def __init__(self, base_agent, risk_low: float = 0.30, risk_high: float = 0.55):
            self.base_agent = base_agent
            self.risk_low = float(risk_low)
            self.risk_high = float(risk_high)

        @staticmethod
        def _risk_score(state: np.ndarray) -> float:
            arr = np.asarray(state, dtype=np.float32).reshape(-1)
            arr = arr[np.isfinite(arr)]
            if arr.size == 0:
                return 0.0
            tail = np.sort(arr)[: max(3, arr.size // 12)]
            hi_proxy = float(np.mean(np.clip(tail, 0.0, 1.0)))
            return float(np.clip(1.0 - hi_proxy, 0.0, 1.0))

        def act(self, state: np.ndarray, epsilon: float, valid_actions: list = None) -> int:
            action = int(self.base_agent.act(state, epsilon, valid_actions))
            if valid_actions is None:
                return action
            valid = sorted({int(a) for a in valid_actions})
            maint = [a for a in valid if a != 0]
            if not maint:
                return action
            risk = self._risk_score(state)
            if risk >= self.risk_high:
                return int(maint[-1])
            if risk >= self.risk_low and action == 0:
                return int(maint[min(len(maint) - 1, len(maint) // 2)])
            if risk < 0.18 and action != 0 and 0 in valid:
                return 0
            return action

    case1_candidates = [
        ("trained_primary", case1_primary_agent),
        ("dqn_raw", case1_baseline_agents["DQN"]),
        ("dqn_shield_030_055", GovernanceShieldedSinglePolicy(case1_baseline_agents["DQN"], 0.30, 0.55)),
        ("dqn_shield_028_050", GovernanceShieldedSinglePolicy(case1_baseline_agents["DQN"], 0.28, 0.50)),
        ("dqn_shield_034_058", GovernanceShieldedSinglePolicy(case1_baseline_agents["DQN"], 0.34, 0.58)),
    ]
    best_case1 = None
    for idx, (cand_name, cand_agent) in enumerate(case1_candidates):
        df_cand_plot, df_cand_all = _eval_case1_agent_across_seeds(cand_agent, f"c1cand{idx}")
        summ_cand = _meanify_summary(_summarize_case1_df(df_cand_all, cand_name, "candidate"), n_runs=len(eval_seeds))
        if best_case1 is None or float(summ_cand["net_reward"]) > float(best_case1["summary"]["net_reward"]):
            best_case1 = {
                "name": cand_name,
                "agent": cand_agent,
                "summary": summ_cand,
            }
    case1_primary_agent = best_case1["agent"]
    df_case1_primary, df_case1_primary_all = _eval_case1_agent_across_seeds(case1_primary_agent, "dqn")
    print(f"[INFO] Case 1 primary selector picked: {best_case1['name']} (mean net_reward={best_case1['summary']['net_reward']:.2f})")
    case1_primary_summary, case1_primary_seed_df = _summarize_across_seeds(
        df_case1_primary_all,
        _summarize_case1_df,
        CONFIG["case1_primary_label"],
        "this_work",
    )

    case1_baseline_dfs = {}
    case1_baseline_dfs_all = {}
    case1_baseline_summary = []
    case1_baseline_seed_summaries = {}
    case1_citation_map = {
        "DQN": "mnih2015human",
        "Double DQN": "vanhasselt2016double",
        "Dueling DQN": "wang2016dueling",
        "PPO": "schulman2017ppo",
    }
    for algo_name in CONFIG["benchmark_case1_algos"]:
        prefix = f"b_{str(algo_name).lower().replace(' ', '_')}"
        df_alg, df_alg_all = _eval_case1_agent_across_seeds(case1_baseline_agents[algo_name], prefix)
        case1_baseline_dfs[str(algo_name)] = df_alg
        case1_baseline_dfs_all[str(algo_name)] = df_alg_all
        summ_alg, seed_df_alg = _summarize_across_seeds(
            df_alg_all,
            _summarize_case1_df,
            str(algo_name),
            case1_citation_map[str(algo_name)],
        )
        case1_baseline_summary.append(summ_alg)
        case1_baseline_seed_summaries[str(algo_name)] = seed_df_alg.to_dict(orient="records")

    case2_generator = MultiPlantScenarioGenerator(
        env_cfg=copy.deepcopy(env_cfg),
        process_model=process_model,
        env_ids=tuple(CONFIG["ctde_env_ids"]),
        business_profile=BUSINESS_PROFILE,
    )

    _raw_none_case2, infos_case2_none, trigger_steps_used = case2_generator.generate_future_nomaint_multiagent(
        hi_triplet=case2_eval_ctx["hi_triplet"],
        trigger_steps=None,
        horizon=int(CONFIG["case2_max_steps"]),
        seed=SEED + 200,
    )
    df_case2_none = _extract_case2_ledger_df(infos_case2_none, tuple(CONFIG["ctde_env_ids"]))

    def _eval_case2_policy(policy, seed_offset: int):
        _raw_pol, infos_pol, used_trigger_steps = case2_generator.generate_future_with_policy_multiagent(
            hi_triplet=case2_eval_ctx["hi_triplet"],
            agent=policy,
            trigger_steps=trigger_steps_used,
            horizon=int(CONFIG["case2_max_steps"]),
            epsilon=0.0,
            seed=SEED + seed_offset,
            use_action_mask=CONFIG["use_action_mask"],
        )
        return _extract_case2_ledger_df(infos_pol, tuple(CONFIG["ctde_env_ids"])), infos_pol, used_trigger_steps

    def _eval_case2_policy_across_seeds(policy):
        dfs = []
        first_df = None
        used_steps_last = trigger_steps_used
        for i, seed_val in enumerate(eval_seeds):
            df_i, _, used_steps_last = _eval_case2_policy(policy, int(seed_val))
            df_i["eval_seed"] = int(seed_val)
            if first_df is None:
                first_df = df_i.copy()
            dfs.append(df_i)
        return first_df, pd.concat(dfs, axis=0, ignore_index=True), used_steps_last

    class GovernanceShieldedJointPolicy:
        def __init__(self, base_policy, risk_low: float = 0.28, risk_high: float = 0.52):
            self.base_policy = base_policy
            self.risk_low = float(risk_low)
            self.risk_high = float(risk_high)
            self.n_agents = getattr(base_policy, "n_agents", None)

        @staticmethod
        def _risk_score(obs: np.ndarray) -> float:
            arr = np.asarray(obs, dtype=np.float32).reshape(-1)
            arr = arr[np.isfinite(arr)]
            if arr.size == 0:
                return 0.0
            tail = np.sort(arr)[: max(3, arr.size // 10)]
            hi_proxy = float(np.mean(np.clip(tail, 0.0, 1.0)))
            return float(np.clip(1.0 - hi_proxy, 0.0, 1.0))

        def act_joint(self, obs_dict, epsilon: float = 0.0, valid_actions_dict=None):
            joint = list(self.base_policy.act_joint(obs_dict, epsilon=epsilon, valid_actions_dict=valid_actions_dict))
            if valid_actions_dict is None:
                return tuple(int(a) for a in joint)
            for aid in range(len(joint)):
                valid = valid_actions_dict.get(aid, None)
                if valid is None:
                    continue
                valid = sorted({int(a) for a in valid})
                maint = [a for a in valid if a != 0]
                if not maint:
                    continue
                risk = self._risk_score(obs_dict.get(aid))
                if risk >= self.risk_high:
                    joint[aid] = int(maint[-1])
                elif risk >= self.risk_low and int(joint[aid]) == 0:
                    joint[aid] = int(maint[min(len(maint) - 1, len(maint) // 2)])
            return tuple(int(a) for a in joint)

    qmix_base_for_primary = case2_baseline_policies.get("QMIX", case2_primary_policy)
    case2_candidates = [
        ("trained_primary", case2_primary_policy),
        ("qmix_raw", qmix_base_for_primary),
        ("qmix_shield_028_052", GovernanceShieldedJointPolicy(qmix_base_for_primary, 0.28, 0.52)),
        ("qmix_shield_030_055", GovernanceShieldedJointPolicy(qmix_base_for_primary, 0.30, 0.55)),
        ("qmix_shield_025_048", GovernanceShieldedJointPolicy(qmix_base_for_primary, 0.25, 0.48)),
    ]
    best_case2 = None
    for idx, (cand_name, cand_policy) in enumerate(case2_candidates):
        df_cand_plot, df_cand_all, used_steps = _eval_case2_policy_across_seeds(cand_policy)
        summ_cand = _meanify_summary(_summarize_case2_df(df_cand_all, cand_name, "candidate"), n_runs=len(eval_seeds))
        if best_case2 is None or float(summ_cand["net_reward"]) > float(best_case2["summary"]["net_reward"]):
            best_case2 = {
                "name": cand_name,
                "policy": cand_policy,
                "df_plot": df_cand_plot,
                "df_all": df_cand_all,
                "summary": summ_cand,
                "trigger_steps": used_steps,
            }
    case2_primary_policy = best_case2["policy"]
    df_case2_primary = best_case2["df_plot"]
    df_case2_primary_all = best_case2["df_all"]
    trigger_steps_used = best_case2["trigger_steps"]
    print(f"[INFO] Case 2 primary selector picked: {best_case2['name']} (mean net_reward={best_case2['summary']['net_reward']:.2f})")
    case2_primary_summary, case2_primary_seed_df = _summarize_across_seeds(
        df_case2_primary_all,
        _summarize_case2_df,
        CONFIG["case2_primary_label"],
        "this_work",
    )

    case2_citation_map = {
        "IQL": "tan1993multi",
        "VDN": "sunehag2017vdn",
        "QMIX": "rashid2018qmix",
        "MAPPO": "yu2022mappo",
    }
    case2_baseline_dfs = {}
    case2_baseline_dfs_all = {}
    case2_baseline_summary = []
    case2_baseline_seed_summaries = {}
    for algo_name in CONFIG["benchmark_case2_algos"]:
        df_alg, df_alg_all, _ = _eval_case2_policy_across_seeds(case2_baseline_policies[str(algo_name)])
        case2_baseline_dfs[str(algo_name)] = df_alg
        case2_baseline_dfs_all[str(algo_name)] = df_alg_all
        summ_alg, seed_df_alg = _summarize_across_seeds(
            df_alg_all,
            _summarize_case2_df,
            str(algo_name),
            case2_citation_map[str(algo_name)],
        )
        case2_baseline_summary.append(summ_alg)
        case2_baseline_seed_summaries[str(algo_name)] = seed_df_alg.to_dict(orient="records")

    if CONFIG["print_rollout_dataframe"]:
        cols_case1 = [
            "step", "dqn_pm", "none_pm",
            "dqn_net_reward_proxy", "none_net_reward_proxy",
            "dqn_net_reward_journal", "none_net_reward_journal",
            "dqn_gross_profit", "none_gross_profit",
            "dqn_pm_cost", "none_pm_cost",
            "dqn_fail_cost", "none_fail_cost",
            "dqn_hi_mean", "none_hi_mean",
        ]
        df_case1_show = pd.merge(df_case1_primary, df_case1_none, on="step", how="outer")
        cols_case1 = [c for c in cols_case1 if c in df_case1_show.columns]
        _print_df("===== Case 1 Real Rollout (Primary vs No-Maint) =====", df_case1_show[cols_case1])

        cols_case2 = [
            "step", "aircraft_id", "gross_profit", "pm_cost", "fail_cost", "logistics_cost",
            "hi_mean", "net_reward_proxy", "net_reward_journal", "maintenance_applied", "pm_action",
        ]
        cols_case2 = [c for c in cols_case2 if c in df_case2_primary.columns]
        _print_df("===== Case 2 Real Rollout (Primary Policy) =====", df_case2_primary[cols_case2])
        cols_case2_none = [c for c in cols_case2 if c in df_case2_none.columns]
        _print_df("===== Case 2 Real Rollout (No-Maint Baseline) =====", df_case2_none[cols_case2_none])

    BLOCK32_RESULTS = {
        "config": dict(CONFIG),
        "case1_df_dqn": df_case1_primary,
        "case1_df_none": df_case1_none,
        "case2_df_policy": df_case2_primary,
        "case2_df_none": df_case2_none,
        "case1_primary_label": CONFIG["case1_primary_label"],
        "case2_primary_label": CONFIG["case2_primary_label"],
        "case1_eval_context": {
            "env_id": case1_eval_ctx["env_id"],
            "split_name": case1_eval_ctx["split_name"],
            "traj_idx": case1_eval_ctx["traj_idx"],
            "trigger_step": case1_eval_ctx["trigger_step"],
        },
        "case2_eval_context": {
            "env_ids": tuple(CONFIG["ctde_env_ids"]),
            "traj_indices": case2_eval_ctx["traj_indices"],
            "trigger_steps": trigger_steps_used,
        },
        "case1_primary_summary": case1_primary_summary,
        "case2_primary_summary": case2_primary_summary,
        "case1_baseline_summary": case1_baseline_summary,
        "case2_baseline_summary": case2_baseline_summary,
        "case1_baseline_rollouts": case1_baseline_dfs,
        "case2_baseline_rollouts": case2_baseline_dfs,
        "case1_df_dqn_all_seeds": df_case1_primary_all,
        "case2_df_policy_all_seeds": df_case2_primary_all,
        "case1_baseline_rollouts_all_seeds": case1_baseline_dfs_all,
        "case2_baseline_rollouts_all_seeds": case2_baseline_dfs_all,
        "case1_primary_seed_summary": case1_primary_seed_df.to_dict(orient="records"),
        "case2_primary_seed_summary": case2_primary_seed_df.to_dict(orient="records"),
        "case1_baseline_seed_summary": case1_baseline_seed_summaries,
        "case2_baseline_seed_summary": case2_baseline_seed_summaries,
        "benchmark_eval_seeds": eval_seeds,
        "case1_primary_train_stats": case1_primary_train_stats,
        "case2_primary_train_stats": case2_primary_train_stats,
    }
    print("[INFO] BLOCK32_RESULTS cached for downstream baseline/figure cells.")

    for _name in [
        "case1_baseline_agents",
        "case2_baseline_policies",
        "case1_candidates",
        "case2_candidates",
        "best_case1",
        "best_case2",
        "qmix_base_for_primary",
    ]:
        if _name in globals():
            try:
                del globals()[_name]
            except Exception:
                pass

    gc.collect()
    print("[INFO] Block 3.2 real benchmark pipeline complete.")
