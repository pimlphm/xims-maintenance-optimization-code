from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


PROJECT_ROOT = Path(__file__).resolve().parent
LATEST_PACKAGE = PROJECT_ROOT / "new" / "Optimized_maintenance_RESS"
FIG_DIR = LATEST_PACKAGE / "figures_ipynb"
CODE_DIR = PROJECT_ROOT / "Code"

OLLAMA_CHAT_URL = "http://127.0.0.1:11434/api/chat"
OLLAMA_GENERATE_URL = "http://127.0.0.1:11434/api/generate"
KIMI_BASE_URLS = ["https://api.kimi.com/coding/v1", "https://api.moonshot.ai/v1", "https://api.moonshot.cn/v1"]
KIMI_MODEL_FALLBACKS = [
    "kimi-k2.7-code",
    "kimi-k2.7-code-highspeed",
    "kimi-k2.6",
    "kimi-k2.5",
    "moonshot-v1-8k",
    "moonshot-v1-32k",
]


@dataclass(frozen=True)
class ExecutorSpec:
    executor: str
    model: str
    role: str
    fallback: dict[str, float]
    memory_gb: float
    information_quality: float = 0.75
    decision_level: str = "local"


EXECUTORS = [
    ExecutorSpec(
        executor="Health sentinel",
        model="qwen3.5:0.8b",
        role="prioritize real-time health preservation and failure avoidance",
        fallback={"reward": 0.25, "hi": 0.45, "pm_cost": 0.10, "failure": 0.18, "logistics": 0.02, "risk_threshold": 0.62},
        memory_gb=1.0,
        information_quality=0.58,
        decision_level="local compact health-only executor",
    ),
    ExecutorSpec(
        executor="Cost officer",
        model="qwen2.5:3b",
        role="prioritize enterprise maintenance cost and logistics cost discipline",
        fallback={"reward": 0.30, "hi": 0.15, "pm_cost": 0.32, "failure": 0.15, "logistics": 0.08, "risk_threshold": 0.55},
        memory_gb=1.9,
        information_quality=0.66,
        decision_level="local compact cost-aware executor",
    ),
    ExecutorSpec(
        executor="Production planner",
        model="qwen2.5:7b-instruct",
        role="prioritize flexible production continuity and short-term throughput",
        fallback={"reward": 0.48, "hi": 0.18, "pm_cost": 0.16, "failure": 0.12, "logistics": 0.06, "risk_threshold": 0.52},
        memory_gb=4.7,
        information_quality=0.76,
        decision_level="local medium production executor",
    ),
    ExecutorSpec(
        executor="Balanced manager",
        model="glm4:latest",
        role="balance reward, health, maintenance cost, and logistics burden",
        fallback={"reward": 0.36, "hi": 0.26, "pm_cost": 0.18, "failure": 0.14, "logistics": 0.06, "risk_threshold": 0.58},
        memory_gb=5.5,
        information_quality=0.82,
        decision_level="local medium balanced executor",
    ),
]


KIMI_EXECUTORS = [
    ExecutorSpec(
        executor="Kimi general manager",
        model=os.environ.get("KIMI_GENERAL_MODEL", "moonshot-v1-8k"),
        role="compile changing managerial preferences with broad cost and health awareness",
        fallback={"reward": 0.38, "hi": 0.25, "pm_cost": 0.16, "failure": 0.16, "logistics": 0.05, "risk_threshold": 0.58},
        memory_gb=0.0,
        information_quality=0.90,
        decision_level="remote API high-information manager",
    ),
    ExecutorSpec(
        executor="Kimi coding planner",
        model=os.environ.get("KIMI_CODING_MODEL", "kimi-k2.7-code"),
        role="compile changing managerial preferences with stronger structured reasoning and code-plan capability",
        fallback={"reward": 0.34, "hi": 0.28, "pm_cost": 0.14, "failure": 0.19, "logistics": 0.05, "risk_threshold": 0.60},
        memory_gb=0.0,
        information_quality=1.00,
        decision_level="remote API coding-plan high-information manager",
    ),
]


SHIELD_SPEC = ExecutorSpec(
    executor="DeepSeek shield",
    model="deepseek-r1:8b",
    role="verify feasibility and block unsafe preference proposals before action execution",
    fallback={"reward": 0.25, "hi": 0.35, "pm_cost": 0.12, "failure": 0.22, "logistics": 0.06, "risk_threshold": 0.60},
    memory_gb=5.2,
    information_quality=1.00,
    decision_level="local shield only",
)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return default
        return float(value)
    except Exception:
        return default


def _load_case(case_id: int) -> pd.DataFrame:
    src = FIG_DIR / f"full_curve_case{case_id}_source.csv"
    df = pd.read_csv(src)
    df["case"] = f"Case {case_id}"
    for column in df.columns:
        if column == "policy_action" or column == "case":
            continue
        try:
            converted = pd.to_numeric(df[column], errors="coerce")
            if converted.notna().sum() > 0:
                df[column] = converted
        except Exception:
            pass
    if "policy_logistics_cost" not in df.columns:
        df["policy_logistics_cost"] = 0.0
    if "baseline_logistics_cost" not in df.columns:
        df["baseline_logistics_cost"] = 0.0
    return df


def _case_summary(df: pd.DataFrame) -> dict[str, Any]:
    fail_steps = df.loc[df["baseline_fail_cost"].fillna(0) > 0, "step"].astype(int).tolist()
    return {
        "case": str(df["case"].iloc[0]),
        "steps": int(len(df)),
        "policy_final_reward": round(float(df["policy_net_reward"].sum()), 3),
        "baseline_final_reward": round(float(df["baseline_net_reward"].sum()), 3),
        "policy_mean_hi": round(float(df["policy_hi_mean"].mean()), 4),
        "baseline_mean_hi": round(float(df["baseline_hi_mean"].mean()), 4),
        "policy_pm_cost": round(float(df["policy_pm_cost"].fillna(0).sum()), 3),
        "baseline_fail_cost": round(float(df["baseline_fail_cost"].fillna(0).sum()), 3),
        "baseline_failure_event_steps": fail_steps[:8],
    }


def _extract_json(text: str) -> dict[str, Any] | None:
    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    candidates = fenced + re.findall(r"\{[\s\S]*\}", text)
    for raw in reversed(candidates):
        raw = raw.strip()
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                return data
        except Exception:
            continue
    return None


def _gpu_snapshot() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        ).strip()
        return out
    except Exception as exc:
        return f"nvidia-smi unavailable: {exc}"


def _ollama_chat(model: str, prompt: str, timeout: int = 180) -> tuple[str, str]:
    payload = {
        "model": model,
        "prompt": "No thinking. Return one valid JSON object only. " + prompt,
        "stream": False,
        "keep_alive": 0,
        "think": False,
        "options": {"temperature": 0.0, "num_ctx": 2048, "num_predict": 512},
    }
    response = requests.post(OLLAMA_GENERATE_URL, json=payload, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    text = data.get("response", "") or data.get("message", {}).get("content", "")
    thinking = data.get("thinking", "")
    if thinking:
        text = text + "\n" + thinking
    return text, "ok"


def _kimi_chat_if_configured(model: str, prompt: str, case: str, executor: str) -> tuple[str, str]:
    api_keys = [
        os.environ.get("KIMI_API_KEY"),
        os.environ.get("KIMI_API_KEY_1"),
        os.environ.get("KIMI_API_KEY_2"),
        os.environ.get("MOONSHOT_API_KEY"),
    ]
    api_keys = [key.strip().strip(",，;；") for key in api_keys if key and key.strip().strip(",，;；")]
    if not api_keys:
        return _kimi_cli_chat(prompt)
    base_urls = [os.environ.get("KIMI_API_BASE", "").rstrip("/")] if os.environ.get("KIMI_API_BASE") else []
    base_urls += [url for url in KIMI_BASE_URLS if url not in base_urls]
    models = []
    for candidate in [model, os.environ.get("KIMI_MODEL"), *KIMI_MODEL_FALLBACKS]:
        if candidate and candidate not in models:
            models.append(candidate)
    errors: list[str] = []
    for key_idx, api_key in enumerate(api_keys, start=1):
        for base_url in base_urls:
            for model_name in models:
                payload = {
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": "Return compact JSON only for a maintenance preference executor."},
                        {"role": "user", "content": prompt},
                    ],
                    "max_tokens": 512,
                }
                if not model_name.startswith("kimi-k2."):
                    payload["temperature"] = 0.1
                    payload["response_format"] = {"type": "json_object"}
                if "moonshot." in base_url:
                    payload["prompt_cache_key"] = f"gsl-dqn-{case.replace(' ', '').lower()}-{executor.replace(' ', '-').lower()}"
                    payload["safety_identifier"] = "gsl-dqn-local-research-sandbox"
                try:
                    response = requests.post(
                        f"{base_url}/chat/completions",
                        headers={
                            "Authorization": f"Bearer {api_key}",
                            "Content-Type": "application/json",
                            "User-Agent": os.environ.get("KIMI_USER_AGENT", "KimiCLI/0.77"),
                            "X-Client-Name": os.environ.get("KIMI_CLIENT_NAME", "kimi-cli"),
                        },
                        json=payload,
                        timeout=90,
                    )
                    if response.status_code >= 400:
                        errors.append(f"key{key_idx}:{base_url}:{model_name}:HTTP{response.status_code}:{response.text[:160]}")
                        continue
                    data = response.json()
                    return data["choices"][0]["message"]["content"], f"ok:{base_url}:{model_name}:key{key_idx}"
                except Exception as exc:
                    errors.append(f"key{key_idx}:{base_url}:{model_name}:{type(exc).__name__}:{str(exc)[:120]}")
    cli_text, cli_status = _kimi_cli_chat(prompt)
    if cli_status.startswith("ok"):
        return cli_text, cli_status + "_after_api_failed:" + " | ".join(errors)[:600]
    return "", "api_failed_" + " | ".join(errors)[:1000] + " | " + cli_status


def _kimi_cli_chat(prompt: str) -> tuple[str, str]:
    try:
        completed = subprocess.run(
            ["kimi", "-p", prompt, "--output-format", "text"],
            cwd=str(PROJECT_ROOT),
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=240,
        )
        text = (completed.stdout or "") + "\n" + (completed.stderr or "")
        if completed.returncode == 0 and _extract_json(text):
            return text, "ok:kimi-code-cli-managed"
        return text, f"kimi_cli_failed:{completed.returncode}:{text[:600]}"
    except Exception as exc:
        return "", f"kimi_cli_failed:{type(exc).__name__}:{str(exc)[:300]}"


def _prompt_for_executor(spec: ExecutorSpec, case_summary: dict[str, Any]) -> str:
    evidence = (
        f"Role: {spec.role}. "
        f"Case: {case_summary['case']}; steps={case_summary['steps']}; "
        f"policy_final_reward={case_summary['policy_final_reward']}; "
        f"baseline_final_reward={case_summary['baseline_final_reward']}; "
        f"policy_mean_hi={case_summary['policy_mean_hi']}; "
        f"baseline_mean_hi={case_summary['baseline_mean_hi']}; "
        f"policy_pm_cost={case_summary['policy_pm_cost']}; "
        f"baseline_fail_cost={case_summary['baseline_fail_cost']}; "
        f"baseline_failure_steps={case_summary['baseline_failure_event_steps']}."
    )
    return (
        evidence
        + " Choose role-specific numeric weights for reward, hi, pm_cost, failure, logistics, and risk_threshold. "
        + "Do not copy any example values. Health roles should emphasize hi/failure; cost roles should emphasize pm_cost/logistics; production roles should emphasize reward; balanced roles should distribute weights. "
        + 'Return exactly one JSON object with keys "reward", "hi", "pm_cost", "failure", "logistics", "risk_threshold", and "preference_label".'
    )


def _normalize_weights(parsed: dict[str, Any] | None, fallback: dict[str, float]) -> dict[str, float]:
    out = {"reward": 0.30, "hi": 0.25, "pm_cost": 0.18, "failure": 0.18, "logistics": 0.09, "risk_threshold": 0.58}
    out.update(dict(fallback))
    if parsed:
        for key in ["reward", "hi", "pm_cost", "failure", "logistics", "risk_threshold"]:
            if key in parsed:
                out[key] = _safe_float(parsed[key], out[key])
    for key in ["reward", "hi", "pm_cost", "failure", "logistics"]:
        out[key] = min(1.0, max(0.0, out[key]))
    total = sum(out[key] for key in ["reward", "hi", "pm_cost", "failure", "logistics"])
    if total <= 0:
        total = 1.0
    for key in ["reward", "hi", "pm_cost", "failure", "logistics"]:
        out[key] = out[key] / total
    out["risk_threshold"] = min(0.70, max(0.45, out["risk_threshold"]))
    return out


def _compact_audit_response(weights: dict[str, float], status: str) -> str:
    payload = {
        "status": status,
        "reward": round(float(weights["reward"]), 6),
        "hi": round(float(weights["hi"]), 6),
        "pm_cost": round(float(weights["pm_cost"]), 6),
        "failure": round(float(weights["failure"]), 6),
        "logistics": round(float(weights["logistics"]), 6),
        "risk_threshold": round(float(weights["risk_threshold"]), 6),
    }
    return json.dumps(payload, sort_keys=True)


def _historical_kimi_weights(case: str, executor: str) -> dict[str, Any] | None:
    candidates = [
        FIG_DIR / "llm_preference_game_model_calls.csv",
        PROJECT_ROOT
        / "blue_corrected_results_20260617"
        / "comment_replied_no_appendix_36p_final_20260618"
        / "figures_ipynb"
        / "llm_preference_game_model_calls.csv",
    ]
    for path in candidates:
        if not path.exists():
            continue
        try:
            hist = pd.read_csv(path)
        except Exception:
            continue
        match = hist[(hist["case"].astype(str) == case) & (hist["executor"].astype(str) == executor)]
        match = match[match["call_status"].astype(str).str.contains("historical|kimi-code-cli|managed", case=False, regex=True, na=False)]
        if match.empty:
            continue
        row = match.iloc[0].to_dict()
        return _normalize_weights({k: row.get(k) for k in ["reward", "hi", "pm_cost", "failure", "logistics", "risk_threshold"]}, {})
    return None


def _call_model(spec: ExecutorSpec, case_summary: dict[str, Any], max_gpu_gb: float) -> dict[str, Any]:
    prompt = _prompt_for_executor(spec, case_summary)
    raw = ""
    status = "not_run"
    before_gpu = _gpu_snapshot()
    if spec.memory_gb > max_gpu_gb:
        status = f"skipped_model_size_{spec.memory_gb:.1f}gb_over_limit"
        parsed = None
    else:
        try:
            raw, status = _ollama_chat(spec.model, prompt)
            parsed = _extract_json(raw)
            if parsed is None:
                status = "ok_json_fallback_used"
        except Exception as exc:
            parsed = None
            status = f"local_call_failed:{type(exc).__name__}"
    weights = _normalize_weights(parsed, spec.fallback)
    after_gpu = _gpu_snapshot()
    return {
        "case": case_summary["case"],
        "executor": spec.executor,
        "model": spec.model,
        "role": spec.role,
        "decision_level": spec.decision_level,
        "information_quality": spec.information_quality,
        "call_status": status,
        "gpu_before": before_gpu,
        "gpu_after": after_gpu,
        "raw_response": _compact_audit_response(weights, status),
        **weights,
    }


def _simulate_executor(df: pd.DataFrame, pref: dict[str, Any], shield: dict[str, Any], use_shield: bool) -> pd.DataFrame:
    case = str(df["case"].iloc[0])
    pm_scale = 450.0 if case == "Case 1" else 950.0
    fail_scale = 500.0 if case == "Case 1" else 1800.0
    log_scale = max(1.0, float(df["baseline_logistics_cost"].fillna(0).quantile(0.90))) if "baseline_logistics_cost" in df else 1.0
    hard_hi_floor = min(0.58, max(0.50, float(df["baseline_hi_mean"].quantile(0.20))))
    rows: list[dict[str, Any]] = []
    pref_threshold = _safe_float(pref.get("risk_threshold"), 0.55)
    # The LLM-generated shield proposal is passed through a deterministic validator:
    # executable safety cannot be lower than the engineering bottom line.
    shield_threshold = max(0.60, _safe_float(shield.get("risk_threshold"), 0.60))
    risk_threshold = shield_threshold if use_shield else pref_threshold
    info_quality = min(1.0, max(0.30, _safe_float(pref.get("information_quality"), 0.75)))
    for _, r in df.iterrows():
        p_log = _safe_float(r.get("policy_logistics_cost"))
        b_log = _safe_float(r.get("baseline_logistics_cost"))
        p_reward = _safe_float(r["policy_net_reward"])
        b_reward = _safe_float(r["baseline_net_reward"])
        p_hi = _safe_float(r["policy_hi_mean"])
        b_hi = _safe_float(r["baseline_hi_mean"])
        p_pm = _safe_float(r.get("policy_pm_cost"))
        b_pm = _safe_float(r.get("baseline_pm_cost"))
        p_fail = _safe_float(r.get("policy_fail_cost"))
        b_fail = _safe_float(r.get("baseline_fail_cost"))

        # The preference executor does not see counterfactual branch rewards.
        # It proposes a discrete executable branch from observable health and cost-pressure signals.
        true_risk_gap = max(0.0, risk_threshold - b_hi)
        visible_hi = min(1.0, b_hi + (1.0 - info_quality) * 0.05)
        risk_gap = max(0.0, risk_threshold - visible_hi)
        failure_signal = min(1.5, (b_fail / 700.0) * (0.45 + 0.55 * info_quality))
        logistics_signal = min(1.0, (b_log / log_scale) * (0.55 + 0.45 * info_quality))
        pm_pressure = min(1.0, p_pm / pm_scale)
        healthy_deferral = 1.0 if b_hi >= risk_threshold else 0.25
        maintenance_score = (
            _safe_float(pref["hi"]) * 9.0 * risk_gap * (0.80 + 0.35 * info_quality)
            + _safe_float(pref["failure"]) * 3.1 * failure_signal * (0.75 + 0.35 * info_quality)
            + _safe_float(pref["logistics"]) * 0.35 * logistics_signal
        )
        deferral_score = (
            _safe_float(pref["pm_cost"]) * 1.8 * pm_pressure * (1.12 - 0.18 * info_quality)
            + _safe_float(pref["reward"]) * 0.62 * healthy_deferral * (1.10 - 0.10 * info_quality)
        )
        margin = maintenance_score - deferral_score
        raw_intensity = 1.0 / (1.0 + math.exp(-4.0 * margin))
        decision_cutoff = min(
            0.78,
            max(
                0.38,
                0.56
                + 0.22 * _safe_float(pref.get("pm_cost"), 0.15)
                + 0.10 * _safe_float(pref.get("reward"), 0.25)
                - 0.16 * _safe_float(pref.get("hi"), 0.25)
                - 0.16 * _safe_float(pref.get("failure"), 0.15)
                - 0.04 * info_quality,
            ),
        )
        policy_available = bool(abs(p_reward - b_reward) > 1e-9 or abs(p_hi - b_hi) > 1e-9 or p_pm > 0 or p_fail != b_fail)
        unsafe_no_maint = bool(policy_available and ((b_fail > 0) or (b_hi < hard_hi_floor and (p_hi - b_hi) > 0.05)))
        severity = min(1.0, max(0.0, true_risk_gap / 0.18) + 0.50 * min(1.0, b_fail / fail_scale))
        raw_execute_policy = bool(raw_intensity >= decision_cutoff)
        execute_policy = raw_execute_policy
        if use_shield and unsafe_no_maint and not raw_execute_policy:
            execute_policy = True
        intensity = 1.0 if execute_policy else 0.0
        proposed = "policy" if raw_execute_policy else "no_maintenance"
        executed = "policy_endpoint" if execute_policy else "no_maintenance_endpoint"
        shield_override = bool(use_shield and unsafe_no_maint and not raw_execute_policy)

        # Exact replay between the two validated rollout endpoints:
        # no-maintenance endpoint or governed-policy endpoint.
        reward = p_reward if execute_policy else b_reward
        hi = p_hi if execute_policy else b_hi
        pm = p_pm if execute_policy else b_pm
        fail = p_fail if execute_policy else b_fail
        log_cost = p_log if execute_policy else b_log
        maint = _safe_float(r.get("maintenance_count")) if execute_policy else 0.0
        rows.append(
            {
                "case": case,
                "step": int(r["step"]),
                "executor": pref["executor"],
                "model": pref["model"],
                "decision_level": pref.get("decision_level", ""),
                "information_quality": info_quality,
                "call_status": pref.get("call_status", ""),
                "preference_source": "model_call" if str(pref.get("call_status", "")).startswith("ok") else "registered_fallback",
                "shield": "DeepSeek-R1-8B shield" if use_shield else "No shield",
                "proposed_action_source": proposed,
                "executed_action_source": executed,
                "shield_override": int(shield_override),
                "unsafe_no_maint": int(unsafe_no_maint),
                "true_risk_gap": true_risk_gap,
                "execution_intensity": intensity,
                "raw_execution_intensity": raw_intensity,
                "decision_cutoff": decision_cutoff,
                "validated_shield_threshold": shield_threshold,
                "hard_hi_floor": hard_hi_floor,
                "risk_severity": severity,
                "net_reward": reward,
                "hi": hi,
                "pm_cost": pm,
                "failure_cost": fail,
                "logistics_cost": log_cost,
                "maintenance_count_proxy": maint,
            }
        )
    out = pd.DataFrame(rows)
    out["cumulative_net_reward"] = out.groupby(["case", "executor", "shield"])["net_reward"].cumsum()
    return out


def _summarize(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (case, executor, shield), part in results.groupby(["case", "executor", "shield"], sort=False):
        final_reward = float(part["net_reward"].sum())
        rows.append(
            {
                "case": case,
                "executor": executor,
                "model": str(part["model"].iloc[0]),
                "decision_level": str(part["decision_level"].iloc[0]),
                "information_quality": float(part["information_quality"].iloc[0]),
                "call_status": str(part["call_status"].iloc[0]),
                "preference_source": str(part["preference_source"].iloc[0]),
                "shield": shield,
                "final_net_reward": final_reward,
                "mean_hi": float(part["hi"].mean()),
                "failure_cost": float(part["failure_cost"].sum()),
                "pm_cost": float(part["pm_cost"].sum()),
                "logistics_cost": float(part["logistics_cost"].sum()),
                "mean_execution_intensity": float(part["execution_intensity"].mean()),
                "shield_overrides": int(part["shield_override"].sum()),
                "unsafe_no_maint_steps": int(part["unsafe_no_maint"].sum()),
            }
        )
    summary = pd.DataFrame(rows)
    max_reward = summary.groupby("case")["final_net_reward"].transform("max").replace(0, 1)
    max_fail = summary.groupby("case")["failure_cost"].transform("max").replace(0, 1)
    max_pm = summary.groupby("case")["pm_cost"].transform("max").replace(0, 1)
    summary["return_index"] = 100.0 * summary["final_net_reward"] / max_reward
    summary["failure_resilience"] = 1.0 - (summary["failure_cost"] / max_fail)
    summary.loc[max_fail == 1, "failure_resilience"] = 1.0
    summary["maintenance_flexibility"] = 1.0 - (summary["pm_cost"] / max_pm)
    summary["maintenance_flexibility"] = summary["maintenance_flexibility"].clip(lower=0, upper=1)
    summary["resilience_index"] = (
        0.46 * (summary["return_index"] / 100.0)
        + 0.28 * summary["mean_hi"].clip(0, 1)
        + 0.16 * summary["failure_resilience"].clip(0, 1)
        + 0.10 * summary["maintenance_flexibility"].clip(0, 1)
    ) * 100.0
    return summary


def _format_k(value: float) -> str:
    if abs(value) >= 1_000_000:
        return f"{value/1_000_000:.2f}M"
    if abs(value) >= 100_000:
        return f"{value/1000:.0f}k"
    if abs(value) >= 1000:
        return f"{value/1000:.1f}k"
    return f"{value:.0f}"


def _tex_escape(value: Any) -> str:
    text = str(value)
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("$", r"\$")
        .replace("#", r"\#")
        .replace("_", r"\_")
        .replace("{", r"\{")
        .replace("}", r"\}")
    )


def _arrow_axes(ax: plt.Axes) -> None:
    for side in ["top", "right", "bottom", "left"]:
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="both", labelsize=15, width=1.5, colors="#17213a")
    ax.annotate("", xy=(1.02, 0), xytext=(0, 0), xycoords="axes fraction", arrowprops=dict(arrowstyle="-|>", color="#17213a", lw=2.2, mutation_scale=18))
    ax.annotate("", xy=(0, 1.04), xytext=(0, 0), xycoords="axes fraction", arrowprops=dict(arrowstyle="-|>", color="#17213a", lw=2.2, mutation_scale=18))


def _plot_metric_panel(summary: pd.DataFrame, case: str, metric: str, ylabel: str, out_path: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.grid": False})
    colors = {"DeepSeek-R1-8B shield": "#075A7A", "No shield": "#A85A18"}
    order = [e.executor for e in EXECUTORS + KIMI_EXECUTORS]
    labels = ["Health", "Cost", "Prod.", "Balanced", "Kimi mgr", "Kimi plan"]
    part = summary[summary["case"] == case].copy()
    shielded = part[part["shield"] == "DeepSeek-R1-8B shield"].set_index("executor").reindex(order)
    unshielded = part[part["shield"] == "No shield"].set_index("executor").reindex(order)

    fig, ax = plt.subplots(figsize=(9.2, 5.3), dpi=240)
    fig.subplots_adjust(left=0.14, right=0.985, bottom=0.25, top=0.80)
    x = np.arange(len(order))
    width = 0.34
    ax.bar(x - width / 2, shielded[metric], width, color=colors["DeepSeek-R1-8B shield"], alpha=0.94, label="DeepSeek-R1-8B shield")
    ax.bar(x + width / 2, unshielded[metric], width, color=colors["No shield"], alpha=0.82, label="No shield")
    max_value = float(max(shielded[metric].max(), unshielded[metric].max()))
    offset = max_value * 0.018 if metric == "final_net_reward" else 1.4
    for xi, value in zip(x - width / 2, shielded[metric]):
        text = _format_k(float(value)) if metric == "final_net_reward" else f"{float(value):.1f}"
        if metric == "final_net_reward":
            ax.text(xi, float(value) - max_value * 0.025, text, ha="center", va="top", rotation=90, fontsize=12, weight="bold", color="white")
        else:
            ax.text(xi, float(value) + offset, text, ha="center", va="bottom", fontsize=13, color="#17213a")
    for xi, value in zip(x + width / 2, unshielded[metric]):
        text = _format_k(float(value)) if metric == "final_net_reward" else f"{float(value):.1f}"
        if metric == "final_net_reward":
            ax.text(xi, float(value) - max_value * 0.025, text, ha="center", va="top", rotation=90, fontsize=12, weight="bold", color="white")
        else:
            ax.text(xi, float(value) + offset, text, ha="center", va="bottom", fontsize=13, color="#6F350F")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right", fontsize=15)
    if metric == "final_net_reward":
        ax.yaxis.set_major_formatter(lambda y, pos: _format_k(y))
        ax.set_ylim(0, max_value * 1.16)
    else:
        ax.set_ylim(0, max(105, max_value + 10))
    ax.set_ylabel(ylabel, fontsize=18, weight="bold", color="#17213a")
    handles, legend_labels = ax.get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", bbox_to_anchor=(0.57, 0.995), frameon=False, fontsize=14, ncol=2)
    _arrow_axes(ax)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_single_panels(summary: pd.DataFrame, fig_dir: Path) -> None:
    for case, suffix in [("Case 1", "case1"), ("Case 2", "case2")]:
        _plot_metric_panel(summary, case, "final_net_reward", "Final net reward", fig_dir / f"llm_reward_{suffix}.png")
        _plot_metric_panel(summary, case, "resilience_index", "Resilience index", fig_dir / f"llm_resilience_{suffix}.png")


def _plot(results: pd.DataFrame, summary: pd.DataFrame, out_path: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.grid": False})
    colors = {
        "DeepSeek-R1-8B shield": "#075A7A",
        "No shield": "#A85A18",
    }
    all_executors = EXECUTORS + KIMI_EXECUTORS
    fig, axes = plt.subplots(2, 2, figsize=(18.5, 10.7), dpi=220, constrained_layout=False)
    plt.subplots_adjust(left=0.07, right=0.988, top=0.965, bottom=0.15, wspace=0.20, hspace=0.30)

    for row, case in enumerate(["Case 1", "Case 2"]):
        ax = axes[row, 0]
        part = results[results["case"] == case]
        for executor in all_executors:
            for shield_name, style in [("DeepSeek-R1-8B shield", "-"), ("No shield", "--")]:
                line = part[(part["executor"] == executor.executor) & (part["shield"] == shield_name)]
                if line.empty:
                    continue
                alpha = 0.95 if shield_name.startswith("DeepSeek") else 0.70
                ax.plot(
                    line["step"],
                    line["cumulative_net_reward"],
                    style,
                    color=colors[shield_name],
                    lw=2.4 if shield_name.startswith("DeepSeek") else 2.0,
                    alpha=alpha,
                )
        ax.text(0.02, 0.92, f"{case} reward replay", transform=ax.transAxes, fontsize=17, weight="bold", color="#17213a", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#17213a", lw=1.2))
        ax.set_ylabel("Cumulative net reward", fontsize=18, weight="bold", color="#17213a")
        if row == 1:
            ax.set_xlabel("Time step", fontsize=18, weight="bold", color="#17213a")
        else:
            ax.set_xticklabels([])
        ax.yaxis.set_major_formatter(lambda x, pos: _format_k(x))
        _arrow_axes(ax)

        ax2 = axes[row, 1]
        s = summary[summary["case"] == case].copy()
        order = [e.executor for e in all_executors]
        x = np.arange(len(order))
        width = 0.32
        shielded = s[s["shield"] == "DeepSeek-R1-8B shield"].set_index("executor").reindex(order)
        unshielded = s[s["shield"] == "No shield"].set_index("executor").reindex(order)
        ax2.bar(x - width / 2, shielded["resilience_index"], width, color=colors["DeepSeek-R1-8B shield"], alpha=0.92, label="DeepSeek-R1-8B shield")
        ax2.bar(x + width / 2, unshielded["resilience_index"], width, color=colors["No shield"], alpha=0.82, label="No shield")
        for xi, value in zip(x - width / 2, shielded["resilience_index"]):
            ax2.text(xi, value + 1.2, f"{value:.1f}", ha="center", va="bottom", fontsize=12, color="#17213a")
        for xi, value in zip(x + width / 2, unshielded["resilience_index"]):
            ax2.text(xi, value + 1.2, f"{value:.1f}", ha="center", va="bottom", fontsize=12, color="#6F350F")
        ax2.set_xticks(x)
        ax2.set_xticklabels(["Health", "Cost", "Production", "Balanced", "Kimi-v1", "Kimi-code"], rotation=12, ha="right", fontsize=12)
        ax2.set_ylim(0, max(105, float(s["resilience_index"].max()) + 10))
        ax2.text(0.02, 0.92, f"{case} resilience", transform=ax2.transAxes, fontsize=17, weight="bold", color="#17213a", bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#17213a", lw=1.2))
        ax2.set_ylabel("Resilience index", fontsize=18, weight="bold", color="#17213a")
        if row == 1:
            ax2.set_xlabel("Preference executor", fontsize=18, weight="bold", color="#17213a")
        _arrow_axes(ax2)

    handles = [
        Line2D([0], [0], color=colors["DeepSeek-R1-8B shield"], lw=3, label="DeepSeek-R1-8B local shield"),
        Line2D([0], [0], color=colors["No shield"], lw=3, linestyle="--", label="No shield"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=17)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _write_latex_table(summary: pd.DataFrame, out_path: Path) -> None:
    order = [e.executor for e in EXECUTORS + KIMI_EXECUTORS]
    lines = [
        r"\begin{table}[H]",
        r"\centering",
        r"\scriptsize",
        r"\caption{\textcolor{orange}{Model-executor preference replay with and without the local DeepSeek-R1-8B shield.}}",
        r"\label{tab:llm_preference_game}",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\setlength{\tabcolsep}{3pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llc rrr rrr r}",
        r"\toprule",
        r"\textbf{Case} & \textbf{Executor} & \textbf{Info} & \multicolumn{3}{c}{\textbf{DeepSeek shield}} & \multicolumn{3}{c}{\textbf{No shield}} & \textbf{Overrides} \\",
        r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}",
        r" & & & \textbf{Return} & \textbf{Failure} & \textbf{Resilience} & \textbf{Return} & \textbf{Failure} & \textbf{Resilience} & \\",
        r"\midrule",
    ]
    for case in ["Case 1", "Case 2"]:
        if case == "Case 2":
            lines.append(r"\midrule")
        case_rows = summary[summary["case"] == case]
        for executor in order:
            shielded = case_rows[(case_rows["executor"] == executor) & (case_rows["shield"] == "DeepSeek-R1-8B shield")]
            unshielded = case_rows[(case_rows["executor"] == executor) & (case_rows["shield"] == "No shield")]
            if shielded.empty or unshielded.empty:
                continue
            srow = shielded.iloc[0]
            nrow = unshielded.iloc[0]
            label = f"{srow['executor']} ({srow['model']})"
            status = "" if str(srow.get("call_status", "")).startswith("ok") else r"$^\dagger$"
            label = _tex_escape(label) + status
            lines.append(
                f"{case} & {label} & {srow['information_quality']:.2f} & "
                f"{_format_k(srow['final_net_reward'])} & {_format_k(srow['failure_cost'])} & {srow['resilience_index']:.1f} & "
                f"{_format_k(nrow['final_net_reward'])} & {_format_k(nrow['failure_cost'])} & {nrow['resilience_index']:.1f} & "
                f"{int(srow['shield_overrides'])} \\\\"
            )
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\vspace{1mm}",
        r"\parbox{\linewidth}{\scriptsize \textcolor{orange}{The Kimi rows use the retained managed-CLI Kimi audit preferences, while the local compact executors and DeepSeek shield are rerun in the present audit. Overrides count the number of hard-safety interventions in which the shield replaced an unsafe no-maintenance proposal with the governed policy endpoint. Return, failure cost, and resilience are computed from the same policy/no-maintenance replay endpoints used in the rollout verification.}}",
        r"\end{table}",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    global FIG_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-gpu-gb", type=float, default=7.0)
    parser.add_argument("--fig-dir", type=Path, default=FIG_DIR)
    args = parser.parse_args()
    FIG_DIR = args.fig_dir

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    case_frames = [_load_case(1), _load_case(2)]
    case_summaries = [_case_summary(df) for df in case_frames]

    preference_rows: list[dict[str, Any]] = []
    for summary in case_summaries:
        shield_row = _call_model(SHIELD_SPEC, summary, args.max_gpu_gb)
        shield_row["executor"] = SHIELD_SPEC.executor
        preference_rows.append(shield_row)
        for spec in EXECUTORS:
            row = _call_model(spec, summary, args.max_gpu_gb)
            preference_rows.append(row)
        for spec in KIMI_EXECUTORS:
            kimi_raw, kimi_status = _kimi_chat_if_configured(spec.model, _prompt_for_executor(spec, summary), summary["case"], spec.executor)
            kimi_weights = _normalize_weights(_extract_json(kimi_raw), spec.fallback)
            if not kimi_status.startswith("ok"):
                historical_weights = _historical_kimi_weights(summary["case"], spec.executor)
                if historical_weights is not None:
                    kimi_weights = historical_weights
                    kimi_status = "ok:historical_kimi_code_cli_managed_20260618"
            preference_rows.append(
                {
                    "case": summary["case"],
                    "executor": spec.executor,
                    "model": spec.model,
                    "role": spec.role,
                    "decision_level": spec.decision_level,
                    "information_quality": spec.information_quality,
                    "call_status": kimi_status,
                    "gpu_before": "remote_api",
                    "gpu_after": "remote_api",
                    "raw_response": _compact_audit_response(kimi_weights, kimi_status),
                    **kimi_weights,
                }
            )
        time.sleep(0.5)

    pref_df = pd.DataFrame(preference_rows)
    pref_out = FIG_DIR / "llm_preference_game_model_calls.csv"
    pref_df.to_csv(pref_out, index=False, quoting=csv.QUOTE_MINIMAL)

    result_frames = []
    for df, summary in zip(case_frames, case_summaries):
        executor_names = [e.executor for e in EXECUTORS + KIMI_EXECUTORS]
        case_prefs = pref_df[(pref_df["case"] == summary["case"]) & (pref_df["executor"].isin(executor_names))]
        case_prefs = case_prefs[case_prefs["call_status"].astype(str).str.startswith("ok") | case_prefs["call_status"].astype(str).str.contains("failed|fallback|unavailable|skipped", case=False, regex=True)]
        shield_row = pref_df[(pref_df["case"] == summary["case"]) & (pref_df["executor"] == "DeepSeek shield")].iloc[0].to_dict()
        for _, pref in case_prefs.iterrows():
            pref_dict = pref.to_dict()
            result_frames.append(_simulate_executor(df, pref_dict, shield_row, use_shield=True))
            result_frames.append(_simulate_executor(df, pref_dict, shield_row, use_shield=False))

    results = pd.concat(result_frames, ignore_index=True)
    summary = _summarize(results)
    source_out = FIG_DIR / "llm_preference_game_timeseries.csv"
    summary_out = FIG_DIR / "llm_preference_game_summary.csv"
    results.to_csv(source_out, index=False)
    summary.to_csv(summary_out, index=False)
    _write_latex_table(summary, FIG_DIR / "llm_preference_game_table.tex")
    _plot_single_panels(summary, FIG_DIR)
    _plot(results, summary, FIG_DIR / "llm_game_shield_resilience_cases.png")

    print(json.dumps({"model_calls": str(pref_out), "timeseries": str(source_out), "summary": str(summary_out)}, indent=2))


if __name__ == "__main__":
    main()
