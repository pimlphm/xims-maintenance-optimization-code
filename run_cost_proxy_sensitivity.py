from __future__ import annotations

import argparse
import csv
import json
from copy import deepcopy
from pathlib import Path
from statistics import mean
from typing import Any

import matplotlib.pyplot as plt
import yaml

from case1_tep_cost_proxy import compute_case1_tep_cost_proxy, load_case1_params
from case2_fleet_cost_proxy import compute_case2_fleet_cost_proxy, load_case2_params
from external_cost_support_data import support_dir, write_catalog_snapshot, write_final_report, write_static_support_files
from implementation_gap_metrics import compute_implementation_gap


ROOT_DIR = Path(__file__).resolve().parent
SUPPORT_DIR = support_dir()
SCENARIO_PATH = ROOT_DIR / "techno_economic_sensitivity_scenarios.yaml"
CASE1_PARAMS_PATH = ROOT_DIR / "case1_tep_cost_params.yaml"
CASE2_PARAMS_PATH = ROOT_DIR / "case2_fleet_cost_params.yaml"
ILLUSTRATIVE_LABEL = "illustrative_proxy_test_not_main_result"


def _deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_update(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def _case1_examples() -> list[dict[str, Any]]:
    return [
        {
            "example_id": "case1_warn_minor",
            "production_rate": 1.0,
            "uptime_factor": 0.97,
            "downtime_hours": 0.30,
            "action_level": "minor",
            "num_concurrent_maintenance": 1,
            "spare_unavailable": False,
            "failure_event": False,
            "hi_value": 0.68,
        },
        {
            "example_id": "case1_overlap_general",
            "production_rate": 1.0,
            "uptime_factor": 0.92,
            "downtime_hours": 0.75,
            "action_level": "general",
            "num_concurrent_maintenance": 3,
            "spare_unavailable": False,
            "failure_event": False,
            "hi_value": 0.58,
        },
        {
            "example_id": "case1_spare_block",
            "production_rate": 1.0,
            "uptime_factor": 0.88,
            "downtime_hours": 0.90,
            "action_level": "minor",
            "num_concurrent_maintenance": 2,
            "spare_unavailable": True,
            "failure_event": False,
            "hi_value": 0.49,
        },
        {
            "example_id": "case1_failure_emergency",
            "production_rate": 1.0,
            "uptime_factor": 0.74,
            "downtime_hours": 2.10,
            "action_level": "emergency",
            "num_concurrent_maintenance": 2,
            "spare_unavailable": False,
            "failure_event": True,
            "hi_value": 0.21,
        },
    ]


def _case2_examples() -> list[dict[str, Any]]:
    return [
        {
            "example_id": "case2_nominal_minor",
            "aircraft_available": 5,
            "total_aircraft": 6,
            "maintenance_duration_hours": 1.0,
            "action_level": "minor",
            "facility_queue_minutes": 10.0,
            "flight_delay_minutes": 15.0,
            "cancellation_event": False,
            "spare_unavailable": False,
            "failure_event": False,
            "hi_value": 0.74,
        },
        {
            "example_id": "case2_queue_general",
            "aircraft_available": 4,
            "total_aircraft": 6,
            "maintenance_duration_hours": 3.5,
            "action_level": "general",
            "facility_queue_minutes": 45.0,
            "flight_delay_minutes": 30.0,
            "cancellation_event": False,
            "spare_unavailable": False,
            "failure_event": False,
            "hi_value": 0.61,
        },
        {
            "example_id": "case2_spare_delay",
            "aircraft_available": 3,
            "total_aircraft": 6,
            "maintenance_duration_hours": 4.0,
            "action_level": "general",
            "facility_queue_minutes": 70.0,
            "flight_delay_minutes": 55.0,
            "cancellation_event": False,
            "spare_unavailable": True,
            "failure_event": False,
            "hi_value": 0.47,
        },
        {
            "example_id": "case2_failure_cancel",
            "aircraft_available": 2,
            "total_aircraft": 6,
            "maintenance_duration_hours": 7.0,
            "action_level": "emergency",
            "facility_queue_minutes": 90.0,
            "flight_delay_minutes": 120.0,
            "cancellation_event": True,
            "spare_unavailable": False,
            "failure_event": True,
            "hi_value": 0.19,
        },
    ]


def _scenario_case_rows(
    scenarios: dict[str, Any],
    case_name: str,
    base_params: dict[str, Any],
    base_examples: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for scenario_name, scenario_cfg in scenarios.items():
        case_cfg = scenario_cfg[case_name]
        scenario_params = _deep_update(base_params, case_cfg.get("param_overrides", {}))
        governance_weights = deepcopy(case_cfg["governance_weights"])
        examples = deepcopy(base_examples)
        for example in examples:
            example.update(case_cfg.get("example_overrides", {}))
            if case_name == "case1":
                result = compute_case1_tep_cost_proxy(
                    production_rate=example["production_rate"],
                    uptime_factor=example["uptime_factor"],
                    downtime_hours=example["downtime_hours"],
                    action_level=example["action_level"],
                    num_concurrent_maintenance=example["num_concurrent_maintenance"],
                    spare_unavailable=example["spare_unavailable"],
                    failure_event=example["failure_event"],
                    hi_value=example["hi_value"],
                    governance_weights=governance_weights,
                    params=scenario_params,
                )
            else:
                result = compute_case2_fleet_cost_proxy(
                    aircraft_available=example["aircraft_available"],
                    total_aircraft=example["total_aircraft"],
                    maintenance_duration_hours=example["maintenance_duration_hours"],
                    action_level=example["action_level"],
                    facility_queue_minutes=example["facility_queue_minutes"],
                    flight_delay_minutes=example["flight_delay_minutes"],
                    cancellation_event=example["cancellation_event"],
                    spare_unavailable=example["spare_unavailable"],
                    failure_event=example["failure_event"],
                    hi_value=example["hi_value"],
                    governance_weights=governance_weights,
                    params=scenario_params,
                )
            row = {
                "scenario": scenario_name,
                "case": case_name,
                "result_class": ILLUSTRATIVE_LABEL,
                "trajectory_source": scenario_cfg["source_mode"],
                **example,
                **{key: value for key, value in result.items() if key != "_meta"},
            }
            rows.append(row)
    return rows


def _write_summary_plot(rows: list[dict[str, Any]], path: Path, title: str) -> None:
    scenarios = sorted({row["scenario"] for row in rows})
    scenario_to_net = {scenario: mean(float(row["net_system_value"]) for row in rows if row["scenario"] == scenario) for scenario in scenarios}
    scenario_to_risk = {
        scenario: mean(
            float(row.get("deferred_maintenance_risk_cost", 0.0)) + float(row.get("hi_risk_penalty", 0.0))
            for row in rows
            if row["scenario"] == scenario
        )
        for scenario in scenarios
    }
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].bar(scenarios, [scenario_to_net[item] for item in scenarios], color="#376996")
    axes[0].set_title(f"{title}: mean net system value")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].set_ylabel("normalized proxy index")
    axes[1].bar(scenarios, [scenario_to_risk[item] for item in scenarios], color="#A6513B")
    axes[1].set_title(f"{title}: mean risk proxy")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].set_ylabel("normalized proxy index")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _build_gap_example() -> dict[str, Any]:
    desired = ["minor", "general", "general", "emergency", "minor", "perfect"]
    executed = ["minor", "none", "minor", "general", "none", "perfect"]
    reasons = [
        {"cooldown": []},
        {"capacity": [0, 1]},
        {"spare": [2]},
        {"budget": True},
        {"cooldown": [1]},
        {},
    ]
    hi = [0.74, 0.58, 0.46, 0.23, 0.39, 0.81]
    costs = [
        {"desired_net_system_value": 1.2, "executed_net_system_value": 1.0},
        {"desired_net_system_value": 1.6, "executed_net_system_value": 0.9},
        {"desired_net_system_value": 1.3, "executed_net_system_value": 0.8},
        {"desired_net_system_value": 0.4, "executed_net_system_value": -0.2},
        {"desired_net_system_value": 1.1, "executed_net_system_value": 0.7},
        {"desired_net_system_value": 1.7, "executed_net_system_value": 1.7},
    ]
    params = {
        "delay_window": 2,
        "risk_scale": 1.0,
    }
    return compute_implementation_gap(desired, executed, reasons, hi, costs, params)


def _write_sensitivity_reports(case1_rows: list[dict[str, Any]], case2_rows: list[dict[str, Any]], gap_example: dict[str, Any]) -> None:
    case1_summary = {
        scenario: mean(float(row["net_system_value"]) for row in case1_rows if row["scenario"] == scenario)
        for scenario in sorted({row["scenario"] for row in case1_rows})
    }
    case2_summary = {
        scenario: mean(float(row["net_system_value"]) for row in case2_rows if row["scenario"] == scenario)
        for scenario in sorted({row["scenario"] for row in case2_rows})
    }
    summary_lines = [
        "# Cost Sensitivity Summary",
        "",
        f"- Result class: `{ILLUSTRATIVE_LABEL}`",
        "- Reason: fresh step-wise exported evaluation trajectories are not yet available in the current standalone wrapper, so the sensitivity runner falls back to explicit diagnostic examples.",
        "",
        "## Case 1 scenario means",
        "",
    ]
    summary_lines.extend(f"- `{name}`: mean net_system_value = {value:.4f}" for name, value in case1_summary.items())
    summary_lines.extend(["", "## Case 2 scenario means", ""])
    summary_lines.extend(f"- `{name}`: mean net_system_value = {value:.4f}" for name, value in case2_summary.items())
    summary_lines.extend(
        [
            "",
            "## Implementation-gap diagnostic example",
            "",
            *[f"- `{key}`: {value}" for key, value in gap_example.items()],
        ]
    )
    _write_text(SUPPORT_DIR / "cost_sensitivity_summary.md", "\n".join(summary_lines))

    report = [
        "# Sensitivity Analysis Report",
        "",
        "This report belongs to the external cost-proxy layer and must not be presented as a fresh RL benchmark table.",
        "",
        "## Execution mode",
        "",
        f"- Current mode: `{ILLUSTRATIVE_LABEL}`",
        "- Integration target: post-hoc economic audit of existing predictive-maintenance decisions",
        "- Training reward modified: no",
        "",
        "## Interpretation",
        "",
        "- `cost_saving` reduces intervention willingness and therefore usually suppresses preventive burden at the cost of higher deferred-risk exposure.",
        "- `safety_first` raises failure and HI penalties, which makes earlier intervention more attractive.",
        "- `availability_first` emphasizes service continuity and therefore makes fleet disruption terms dominate.",
        "- `disruption_mode` intentionally stresses spare shortage and constrained maintenance capacity.",
        "",
        "## Paper-safe usage",
        "",
        "- Use these outputs as transparent sensitivity diagnostics.",
        "- Do not label them as main experimental rollouts unless the same pipeline is rerun on exported real trajectories.",
        "",
        "## Files",
        "",
        "- `external_economic_support/cost_sensitivity_case1.csv`",
        "- `external_economic_support/cost_sensitivity_case2.csv`",
        "- `external_economic_support/fig_cost_sensitivity_case1.png`",
        "- `external_economic_support/fig_cost_sensitivity_case2.png`",
        "- `external_economic_support/cost_sensitivity_summary.md`",
        "- `external_economic_support/FINAL_EXTERNAL_COST_SUPPORT_REPORT.md`",
    ]
    _write_text(SUPPORT_DIR / "sensitivity_analysis_report.md", "\n".join(report))


def main() -> int:
    parser = argparse.ArgumentParser(description="Run external techno-economic proxy sensitivity.")
    parser.add_argument("--scenario-path", default=str(SCENARIO_PATH))
    args = parser.parse_args()

    scenario_cfg = _load_yaml(Path(args.scenario_path))
    case1_params = load_case1_params(CASE1_PARAMS_PATH)
    case2_params = load_case2_params(CASE2_PARAMS_PATH)

    write_static_support_files()
    write_catalog_snapshot()

    case1_rows = _scenario_case_rows(
        scenario_cfg["scenarios"],
        "case1",
        case1_params,
        _case1_examples(),
    )
    case2_rows = _scenario_case_rows(
        scenario_cfg["scenarios"],
        "case2",
        case2_params,
        _case2_examples(),
    )

    _write_csv(SUPPORT_DIR / "cost_sensitivity_case1.csv", case1_rows)
    _write_csv(SUPPORT_DIR / "cost_sensitivity_case2.csv", case2_rows)
    _write_csv(SUPPORT_DIR / "case1_tep_cost_sensitivity.csv", case1_rows)
    _write_csv(SUPPORT_DIR / "case2_fleet_cost_sensitivity.csv", case2_rows)

    _write_summary_plot(case1_rows, SUPPORT_DIR / "fig_cost_sensitivity_case1.png", "Case 1")
    _write_summary_plot(case2_rows, SUPPORT_DIR / "fig_cost_sensitivity_case2.png", "Case 2")

    gap_example = _build_gap_example()
    _write_text(SUPPORT_DIR / "implementation_gap_example.json", json.dumps(gap_example, indent=2, ensure_ascii=False))
    _write_sensitivity_reports(case1_rows, case2_rows, gap_example)
    final_report = write_final_report()

    payload = {
        "support_dir": str(SUPPORT_DIR),
        "static_files_written": [str(path) for path in write_static_support_files()],
        "final_report": str(final_report),
        "case1_rows": len(case1_rows),
        "case2_rows": len(case2_rows),
        "result_class": ILLUSTRATIVE_LABEL,
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
