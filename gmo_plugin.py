"""Dependency-free plug-in façade for the GMO-CODE decision sandbox.

The research repository contains broader optimization workflows. This module
intentionally exposes only a small, deterministic, JSON-compatible contract
that host software can integrate without starting a GUI or web server.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Callable, Mapping, MutableMapping


PLUGIN_METADATA = {
    "id": "org.xims.gmo.maintenance-decision",
    "name": "GMO-CODE Governed Maintenance Decision Plug-in",
    "version": "0.2.0",
    "api_version": "1.0",
    "entry_point": "gmo_plugin:create_plugin",
    "capabilities": [
        "maintenance-decision",
        "risk-proxy",
        "transparent-cost-ledger",
    ],
}

DEFAULT_INPUT = {
    "health": 0.58,
    "degradation": 0.48,
    "anomaly": 0.35,
    "failureCost": 100.0,
    "downtimeCost": 30.0,
    "inspectionCost": 8.0,
    "preventiveCost": 25.0,
    "replacementCost": 55.0,
}

ACTION_LABELS = {
    "defer": "Defer to next review",
    "inspect": "Targeted inspection",
    "preventive": "Preventive maintenance",
    "replace": "Immediate replacement",
}

EXPLANATIONS = {
    "defer": "Deferral has the lowest current expected burden because estimated failure exposure remains below the cost of an intervention.",
    "inspect": "Targeted inspection buys information and reduces residual exposure without immediately committing to a larger intervention.",
    "preventive": "Preventive maintenance absorbs a planned intervention cost while reducing residual failure exposure enough to outperform inspection and deferral.",
    "replace": "Replacement is preferred because severe condition evidence and failure exposure outweigh the higher immediate replacement cost.",
}


def _bounded(value: Any, name: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number.") from exc
    if not isfinite(parsed):
        raise ValueError(f"{name} must be a finite number.")
    return min(1.0, max(0.0, parsed))


def _non_negative(value: Any, name: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a non-negative finite number.") from exc
    if not isfinite(parsed) or parsed < 0:
        raise ValueError(f"{name} must be a non-negative finite number.")
    return parsed


@dataclass(frozen=True)
class GovernedMaintenancePlugin:
    """Host-neutral GMO-CODE plug-in implementing API version 1.0."""

    config: Mapping[str, Any]

    def describe(self) -> dict[str, Any]:
        """Return a defensive copy of plug-in discovery metadata."""

        return {**PLUGIN_METADATA, "capabilities": list(PLUGIN_METADATA["capabilities"])}

    def evaluate(self, payload: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Evaluate a maintenance scenario and return an auditable ledger."""

        merged = {**DEFAULT_INPUT, **self.config, **dict(payload or {})}
        health = _bounded(merged["health"], "health")
        degradation = _bounded(merged["degradation"], "degradation")
        anomaly = _bounded(merged["anomaly"], "anomaly")
        failure_cost = _non_negative(merged["failureCost"], "failureCost")
        downtime_cost = _non_negative(merged["downtimeCost"], "downtimeCost")
        inspection_cost = _non_negative(merged["inspectionCost"], "inspectionCost")
        preventive_cost = _non_negative(merged["preventiveCost"], "preventiveCost")
        replacement_cost = _non_negative(merged["replacementCost"], "replacementCost")

        risk = min(1.0, max(0.0, 0.55 * (1 - health) + 0.25 * degradation + 0.20 * anomaly))
        costs = {
            "defer": risk * failure_cost + degradation * downtime_cost,
            "inspect": inspection_cost + 0.55 * risk * failure_cost + 0.22 * degradation * downtime_cost,
            "preventive": preventive_cost + 0.12 * risk * failure_cost + 0.12 * downtime_cost,
            "replace": replacement_cost + 0.03 * risk * failure_cost + 0.05 * downtime_cost,
        }
        ranked = sorted(
            (
                {"key": key, "label": ACTION_LABELS[key], "expected_cost": cost}
                for key, cost in costs.items()
            ),
            key=lambda item: item["expected_cost"],
        )
        recommendation = ranked[0]
        savings = ranked[1]["expected_cost"] - recommendation["expected_cost"]
        risk_band = "critical" if risk >= 0.7 else "elevated" if risk >= 0.4 else "watch" if risk >= 0.2 else "low"
        normalized_input = {
            "health": health,
            "degradation": degradation,
            "anomaly": anomaly,
            "failureCost": failure_cost,
            "downtimeCost": downtime_cost,
            "inspectionCost": inspection_cost,
            "preventiveCost": preventive_cost,
            "replacementCost": replacement_cost,
        }

        return {
            "plugin": self.describe(),
            "model": "transparent-cost-ledger-v1",
            "input": normalized_input,
            "risk": {"score": risk, "band": risk_band},
            "recommendation": recommendation,
            "ranked_alternatives": ranked,
            "ledger": costs,
            "savings_vs_next_best": savings,
            "explanation": EXPLANATIONS[recommendation["key"]],
            "advisory": "Research decision support only; no autonomous equipment control.",
        }


def create_plugin(config: Mapping[str, Any] | None = None) -> GovernedMaintenancePlugin:
    """Create a plug-in instance for direct use or host-managed lifecycle."""

    return GovernedMaintenancePlugin(dict(config or {}))


def register_plugin(registry: MutableMapping[str, Callable[..., GovernedMaintenancePlugin]] | Any) -> None:
    """Register the factory with a mapping-style or method-based host registry."""

    plugin_id = str(PLUGIN_METADATA["id"])
    if isinstance(registry, MutableMapping):
        registry[plugin_id] = create_plugin
        return
    register = getattr(registry, "register", None)
    if callable(register):
        register(plugin_id, create_plugin)
        return
    raise TypeError("registry must be mutable mapping or expose register(plugin_id, factory).")
