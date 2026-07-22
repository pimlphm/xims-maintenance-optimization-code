from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


DEFAULT_PARAMS_PATH = Path(__file__).with_name("case2_fleet_cost_params.yaml")
ACTION_LEVELS = ("none", "minor", "general", "perfect", "emergency")


def load_case2_params(path: str | Path | None = None) -> dict[str, Any]:
    target = Path(path) if path else DEFAULT_PARAMS_PATH
    return yaml.safe_load(target.read_text(encoding="utf-8"))


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _weight(governance_weights: dict[str, float], key: str, fallback: float = 1.0) -> float:
    return float(governance_weights.get(key, fallback))


def compute_case2_fleet_cost_proxy(
    aircraft_available: int,
    total_aircraft: int,
    maintenance_duration_hours: float,
    action_level: str,
    facility_queue_minutes: float,
    flight_delay_minutes: float,
    cancellation_event: bool,
    spare_unavailable: bool,
    failure_event: bool,
    hi_value: float,
    governance_weights: dict,
    params: dict,
) -> dict:
    """
    Compute an evidence-supported auxiliary techno-economic cost proxy
    for fleet-scale aircraft maintenance and dispatch coordination.

    Returns a dictionary of decomposed ledger terms.
    """

    if action_level not in ACTION_LEVELS:
        raise ValueError(f"Unsupported action_level={action_level!r}")

    cfg = deepcopy(params)
    action = deepcopy(cfg["action_levels"][action_level])
    total_aircraft = max(int(total_aircraft), 1)
    aircraft_available = max(0, min(int(aircraft_available), total_aircraft))
    maintenance_duration_hours = max(float(maintenance_duration_hours), 0.0)
    facility_queue_minutes = max(float(facility_queue_minutes), 0.0)
    flight_delay_minutes = max(float(flight_delay_minutes), 0.0)
    hi = _clamp01(hi_value)

    availability_ratio = aircraft_available / float(total_aircraft)
    scarcity = 1.0 + (1.0 - availability_ratio) * float(cfg["facility"]["scarcity_multiplier"])
    effective_duration = maintenance_duration_hours + float(action["added_duration_hours"])

    availability_value = aircraft_available * float(cfg["base_values"]["availability_value_per_aircraft"])
    scheduled_service_value = availability_ratio * total_aircraft * float(
        cfg["base_values"]["scheduled_service_value_per_aircraft"]
    ) * float(action["service_retention_factor"])

    preventive_maintenance_cost = 0.0
    if action_level in {"minor", "general", "perfect"}:
        preventive_maintenance_cost = float(action["preventive_maintenance_cost"])

    corrective_maintenance_cost = 0.0
    if action_level == "emergency" or failure_event:
        corrective_maintenance_cost = float(action["corrective_maintenance_cost"])

    failure_cost = float(cfg["base_values"]["failure_cost_index"]) if failure_event else 0.0
    facility_occupation_cost = effective_duration * float(cfg["facility"]["occupation_cost_per_hour"]) * scarcity
    facility_queue_delay_cost = facility_queue_minutes * float(cfg["facility"]["queue_cost_per_minute"]) * scarcity
    flight_delay_cost = flight_delay_minutes * float(cfg["delay"]["flight_delay_cost_per_minute"])
    cancellation_or_mission_loss = (
        float(cfg["delay"]["cancellation_cost_index"]) if cancellation_event else 0.0
    )
    spare_stockout_cost = float(cfg["stockout"]["stockout_cost_index"]) if spare_unavailable else 0.0

    warning_threshold = float(cfg["risk"]["warning_hi_threshold"])
    critical_threshold = float(cfg["risk"]["critical_hi_threshold"])
    warning_gap = max(warning_threshold - hi, 0.0)
    critical_gap = max(critical_threshold - hi, 0.0)
    deferred_multiplier = 1.0
    if action_level == "none":
        deferred_multiplier *= float(cfg["risk"]["no_action_multiplier"])
    if spare_unavailable:
        deferred_multiplier *= float(cfg["risk"]["spare_unavailable_multiplier"])
    if failure_event:
        deferred_multiplier *= float(cfg["risk"]["failure_event_multiplier"])
    deferred_maintenance_risk_cost = warning_gap * float(cfg["risk"]["deferred_risk_scale"]) * deferred_multiplier
    hi_risk_penalty = warning_gap * float(cfg["risk"]["hi_penalty_scale"])
    if hi <= critical_threshold:
        hi_risk_penalty += critical_gap * float(cfg["risk"]["critical_hi_multiplier"]) * float(
            cfg["risk"]["hi_penalty_scale"]
        )

    net_system_value = (
        _weight(governance_weights, "w_availability") * availability_value
        + _weight(governance_weights, "w_service") * scheduled_service_value
        - _weight(governance_weights, "w_maint")
        * (preventive_maintenance_cost + corrective_maintenance_cost)
        - _weight(governance_weights, "w_fail") * failure_cost
        - _weight(governance_weights, "w_facility") * facility_occupation_cost
        - _weight(governance_weights, "w_queue") * facility_queue_delay_cost
        - _weight(governance_weights, "w_delay") * flight_delay_cost
        - _weight(governance_weights, "w_cancel") * cancellation_or_mission_loss
        - _weight(governance_weights, "w_stockout") * spare_stockout_cost
        - _weight(governance_weights, "w_risk") * deferred_maintenance_risk_cost
        - _weight(governance_weights, "w_hi") * hi_risk_penalty
    )

    return {
        "availability_value": round(availability_value, 6),
        "scheduled_service_value": round(scheduled_service_value, 6),
        "preventive_maintenance_cost": round(preventive_maintenance_cost, 6),
        "corrective_maintenance_cost": round(corrective_maintenance_cost, 6),
        "failure_cost": round(failure_cost, 6),
        "facility_occupation_cost": round(facility_occupation_cost, 6),
        "facility_queue_delay_cost": round(facility_queue_delay_cost, 6),
        "flight_delay_cost": round(flight_delay_cost, 6),
        "cancellation_or_mission_loss": round(cancellation_or_mission_loss, 6),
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
            "cancellation_event": bool(cancellation_event),
        },
    }
