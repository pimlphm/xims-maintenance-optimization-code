from __future__ import annotations

from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable


ACTION_ORDER = {
    "none": 0,
    "minor": 1,
    "general": 2,
    "perfect": 3,
    "emergency": 4,
}


def _action_score(action: Any, action_order: dict[str, int]) -> int:
    if isinstance(action, (int, float)):
        return int(action)
    return int(action_order.get(str(action), 0))


def _reason_flags(reason: Any) -> Counter:
    flags: Counter = Counter()
    if isinstance(reason, dict):
        for key, value in reason.items():
            if isinstance(value, bool) and value:
                flags[key] += 1
            elif isinstance(value, (list, tuple, set)) and value:
                flags[key] += len(value)
            elif value not in (None, "", 0, False):
                flags[key] += 1
    elif reason not in (None, "", False):
        flags[str(reason)] += 1
    return flags


def _net_value_gap(entry: Any) -> float:
    if not isinstance(entry, dict):
        return 0.0
    if "economic_loss_due_to_gap" in entry:
        return max(float(entry["economic_loss_due_to_gap"]), 0.0)
    if "desired_net_system_value" in entry and "executed_net_system_value" in entry:
        return max(float(entry["desired_net_system_value"]) - float(entry["executed_net_system_value"]), 0.0)
    if "desired" in entry and "executed" in entry:
        desired = entry["desired"]
        executed = entry["executed"]
        if isinstance(desired, dict) and isinstance(executed, dict):
            return max(
                float(desired.get("net_system_value", 0.0)) - float(executed.get("net_system_value", 0.0)),
                0.0,
            )
    return 0.0


def compute_implementation_gap(
    desired_actions,
    executed_actions,
    mask_reasons,
    hi_trajectory,
    cost_proxy_outputs,
    params,
) -> dict:
    """
    Quantify the gap between desired maintenance interventions and executable
    maintenance actions under real operational constraints.
    """

    cfg = deepcopy(params or {})
    action_order = cfg.get("action_order", ACTION_ORDER)
    delay_window = int(cfg.get("delay_window", 3))
    risk_scale = float(cfg.get("risk_scale", 1.0))
    severity_weights = cfg.get(
        "severity_weights",
        {
            "blocked": 1.0,
            "delayed": 0.6,
            "capacity": 0.9,
            "spare": 0.9,
            "cooldown": 0.5,
            "budget": 0.7,
            "risk": 0.4,
        },
    )

    desired = list(desired_actions)
    executed = list(executed_actions)
    reasons = list(mask_reasons)
    hi_values = [float(x) for x in hi_trajectory]
    proxy_outputs = list(cost_proxy_outputs)

    n = min(len(desired), len(executed), len(reasons), len(hi_values), len(proxy_outputs))
    desired = desired[:n]
    executed = executed[:n]
    reasons = reasons[:n]
    hi_values = hi_values[:n]
    proxy_outputs = proxy_outputs[:n]

    blocked = 0
    delayed = 0
    capacity_blocks = 0
    spare_blocks = 0
    cooldown_blocks = 0
    budget_blocks = 0
    accumulated_hi_risk_due_to_gap = 0.0
    economic_loss_due_to_gap = 0.0
    demand_steps = 0

    for idx in range(n):
        desired_score = _action_score(desired[idx], action_order)
        executed_score = _action_score(executed[idx], action_order)
        reason_counter = _reason_flags(reasons[idx])

        if desired_score > 0:
            demand_steps += 1
        if desired_score <= executed_score:
            continue

        blocked += 1
        hi_penalty = max(1.0 - hi_values[idx], 0.0) * risk_scale
        accumulated_hi_risk_due_to_gap += hi_penalty
        economic_loss_due_to_gap += _net_value_gap(proxy_outputs[idx])

        if reason_counter.get("capacity", 0) or reason_counter.get("resource", 0):
            capacity_blocks += 1
        if reason_counter.get("spare", 0) or reason_counter.get("stockout", 0):
            spare_blocks += 1
        if reason_counter.get("cooldown", 0):
            cooldown_blocks += 1
        if reason_counter.get("budget", 0):
            budget_blocks += 1

        future_slice = executed[idx + 1 : idx + 1 + delay_window]
        if desired_score > 0 and any(_action_score(item, action_order) >= desired_score for item in future_slice):
            delayed += 1

    gap_rate = blocked / demand_steps if demand_steps else 0.0
    denominator = max(float(n), 1.0)
    gap_severity_score = (
        severity_weights["blocked"] * blocked
        + severity_weights["delayed"] * delayed
        + severity_weights["capacity"] * capacity_blocks
        + severity_weights["spare"] * spare_blocks
        + severity_weights["cooldown"] * cooldown_blocks
        + severity_weights["budget"] * budget_blocks
        + severity_weights["risk"] * accumulated_hi_risk_due_to_gap
    ) / denominator

    return {
        "blocked_intervention_count": blocked,
        "delayed_intervention_count": delayed,
        "capacity_block_count": capacity_blocks,
        "spare_block_count": spare_blocks,
        "cooldown_block_count": cooldown_blocks,
        "budget_block_count": budget_blocks,
        "accumulated_hi_risk_due_to_gap": round(accumulated_hi_risk_due_to_gap, 6),
        "economic_loss_due_to_gap": round(economic_loss_due_to_gap, 6),
        "gap_rate": round(gap_rate, 6),
        "gap_severity_score": round(gap_severity_score, 6),
    }
