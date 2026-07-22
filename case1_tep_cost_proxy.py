from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


DEFAULT_PARAMS_PATH = Path(__file__).with_name("case1_tep_cost_params.yaml")
ACTION_LEVELS = ("none", "minor", "general", "perfect", "emergency")


def load_case1_params(path: str | Path | None = None) -> dict[str, Any]:
    target = Path(path) if path else DEFAULT_PARAMS_PATH
    return yaml.safe_load(target.read_text(encoding="utf-8"))


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _action_profile(params: dict[str, Any], action_level: str) -> dict[str, float]:
    if action_level not in ACTION_LEVELS:
        raise ValueError(f"Unsupported action_level={action_level!r}")
    return deepcopy(params["action_levels"][action_level])


def _weight(governance_weights: dict[str, float], key: str, fallback: float = 1.0) -> float:
    return float(governance_weights.get(key, fallback))


def compute_case1_tep_cost_proxy(
    production_rate: float,
    uptime_factor: float,
    downtime_hours: float,
    action_level: str,
    num_concurrent_maintenance: int,
    spare_unavailable: bool,
    failure_event: bool,
    hi_value: float,
    governance_weights: dict,
    params: dict,
) -> dict:
    """
    Compute an evidence-supported auxiliary techno-economic cost proxy
    for the TEP multi-plant maintenance case.

    Returns a dictionary of decomposed ledger terms.
    """

    cfg = deepcopy(params)
    action = _action_profile(cfg, action_level)
    hi = _clamp01(hi_value)
    production_rate = max(float(production_rate), 0.0)
    uptime_factor = max(float(uptime_factor), 0.0)
    downtime_hours = max(float(downtime_hours), 0.0)
    concurrent = max(int(num_concurrent_maintenance), 0)

    value_rate = float(cfg["base_values"]["gross_operating_value_per_rate_unit"])
    loss_rate = float(cfg["base_values"]["production_loss_per_downtime_hour"])
    shutdown_cost_index = float(cfg["base_values"]["failure_shutdown_cost_index"])

    gross_operating_value = production_rate * uptime_factor * value_rate
    effective_downtime = downtime_hours + float(action["added_downtime_hours"])
    production_loss_cost = production_rate * effective_downtime * loss_rate

    preventive_maintenance_cost = 0.0
    if action_level in {"minor", "general", "perfect"}:
        preventive_maintenance_cost = float(action["preventive_maintenance_cost"])

    corrective_maintenance_cost = 0.0
    if action_level == "emergency" or failure_event:
        corrective_maintenance_cost = float(action["corrective_maintenance_cost"])

    failure_shutdown_cost = 0.0
    if failure_event:
        failure_shutdown_cost = shutdown_cost_index * (1.0 + effective_downtime / max(cfg["normalizers"]["hours"], 1.0))

    overlap = max(concurrent - 1, 0)
    logistics_coordination_cost = overlap * float(action["logistics_intensity"]) * float(
        cfg["coordination"]["logistics_cost_per_overlap"]
    )
    shared_crew_cost = overlap * float(action["crew_hours"]) * float(cfg["coordination"]["crew_cost_per_overlap_hour"])

    spare_stockout_cost = float(cfg["stockout"]["stockout_cost_index"]) if spare_unavailable else 0.0

    warning_threshold = float(cfg["risk"]["warning_hi_threshold"])
    critical_threshold = float(cfg["risk"]["critical_hi_threshold"])
    warning_gap = max(warning_threshold - hi, 0.0)
    critical_gap = max(critical_threshold - hi, 0.0)
    defer_multiplier = float(cfg["risk"]["defer_action_multiplier"]) if action_level == "none" else 1.0
    if spare_unavailable:
        defer_multiplier *= float(cfg["risk"]["spare_unavailable_multiplier"])
    if failure_event:
        defer_multiplier *= float(cfg["risk"]["failure_event_multiplier"])
    deferred_maintenance_risk_cost = warning_gap * float(cfg["risk"]["deferred_risk_scale"]) * defer_multiplier
    hi_risk_penalty = warning_gap * float(cfg["risk"]["hi_penalty_scale"])
    if hi <= critical_threshold:
        hi_risk_penalty += critical_gap * float(cfg["risk"]["critical_hi_multiplier"]) * float(
            cfg["risk"]["hi_penalty_scale"]
        )

    net_system_value = (
        _weight(governance_weights, "w_profit") * gross_operating_value
        - production_loss_cost
        - _weight(governance_weights, "w_maint")
        * (preventive_maintenance_cost + corrective_maintenance_cost + shared_crew_cost)
        - _weight(governance_weights, "w_logistics") * logistics_coordination_cost
        - _weight(governance_weights, "w_stockout") * spare_stockout_cost
        - _weight(governance_weights, "w_fail") * failure_shutdown_cost
        - _weight(governance_weights, "w_hi") * (deferred_maintenance_risk_cost + hi_risk_penalty)
    )

    return {
        "gross_operating_value": round(gross_operating_value, 6),
        "production_loss_cost": round(production_loss_cost, 6),
        "preventive_maintenance_cost": round(preventive_maintenance_cost, 6),
        "corrective_maintenance_cost": round(corrective_maintenance_cost, 6),
        "failure_shutdown_cost": round(failure_shutdown_cost, 6),
        "logistics_coordination_cost": round(logistics_coordination_cost, 6),
        "shared_crew_cost": round(shared_crew_cost, 6),
        "spare_stockout_cost": round(spare_stockout_cost, 6),
        "deferred_maintenance_risk_cost": round(deferred_maintenance_risk_cost, 6),
        "hi_risk_penalty": round(hi_risk_penalty, 6),
        "net_system_value": round(net_system_value, 6),
        "_meta": {
            "unit_system": cfg["metadata"]["unit_system"],
            "calibration_status": cfg["metadata"]["calibration_status"],
            "action_level": action_level,
            "failure_event": bool(failure_event),
            "spare_unavailable": bool(spare_unavailable),
        },
    }
