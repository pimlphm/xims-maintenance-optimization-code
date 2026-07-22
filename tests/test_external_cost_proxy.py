from __future__ import annotations

import json
import unittest
from pathlib import Path

from case1_tep_cost_proxy import compute_case1_tep_cost_proxy, load_case1_params
from case2_fleet_cost_proxy import compute_case2_fleet_cost_proxy, load_case2_params
from implementation_gap_metrics import compute_implementation_gap


CODE_DIR = Path(__file__).resolve().parents[1]
SUPPORT_DIR = CODE_DIR / "external_economic_support"


class ExternalCostProxyContracts(unittest.TestCase):
    def test_case1_proxy_returns_required_terms(self) -> None:
        params = load_case1_params()
        result = compute_case1_tep_cost_proxy(
            production_rate=1.0,
            uptime_factor=0.95,
            downtime_hours=0.5,
            action_level="general",
            num_concurrent_maintenance=2,
            spare_unavailable=False,
            failure_event=False,
            hi_value=0.6,
            governance_weights={"w_profit": 1.0, "w_maint": 1.0, "w_logistics": 1.0, "w_stockout": 1.0, "w_fail": 1.0, "w_hi": 1.0},
            params=params,
        )
        self.assertIn("net_system_value", result)
        self.assertIn("production_loss_cost", result)
        self.assertGreaterEqual(result["gross_operating_value"], 0.0)

    def test_case2_proxy_failure_is_costlier_than_minor(self) -> None:
        params = load_case2_params()
        weights = {
            "w_availability": 1.0,
            "w_service": 1.0,
            "w_maint": 1.0,
            "w_fail": 1.0,
            "w_facility": 1.0,
            "w_queue": 1.0,
            "w_delay": 1.0,
            "w_cancel": 1.0,
            "w_stockout": 1.0,
            "w_risk": 1.0,
            "w_hi": 1.0,
        }
        minor = compute_case2_fleet_cost_proxy(
            aircraft_available=5,
            total_aircraft=6,
            maintenance_duration_hours=1.0,
            action_level="minor",
            facility_queue_minutes=10.0,
            flight_delay_minutes=5.0,
            cancellation_event=False,
            spare_unavailable=False,
            failure_event=False,
            hi_value=0.7,
            governance_weights=weights,
            params=params,
        )
        failure = compute_case2_fleet_cost_proxy(
            aircraft_available=2,
            total_aircraft=6,
            maintenance_duration_hours=5.0,
            action_level="emergency",
            facility_queue_minutes=80.0,
            flight_delay_minutes=90.0,
            cancellation_event=True,
            spare_unavailable=False,
            failure_event=True,
            hi_value=0.2,
            governance_weights=weights,
            params=params,
        )
        failure_total = failure["failure_cost"] + failure["cancellation_or_mission_loss"] + failure["flight_delay_cost"]
        minor_total = minor["preventive_maintenance_cost"] + minor["flight_delay_cost"]
        self.assertGreater(failure_total, minor_total)

    def test_implementation_gap_counts_blocks(self) -> None:
        metrics = compute_implementation_gap(
            desired_actions=["general", "general", "minor"],
            executed_actions=["none", "minor", "minor"],
            mask_reasons=[{"capacity": [0]}, {"spare": [1]}, {}],
            hi_trajectory=[0.5, 0.4, 0.8],
            cost_proxy_outputs=[
                {"desired_net_system_value": 1.5, "executed_net_system_value": 0.7},
                {"desired_net_system_value": 1.0, "executed_net_system_value": 0.5},
                {"desired_net_system_value": 0.9, "executed_net_system_value": 0.9},
            ],
            params={"delay_window": 1},
        )
        self.assertEqual(metrics["blocked_intervention_count"], 2)
        self.assertEqual(metrics["capacity_block_count"], 1)
        self.assertEqual(metrics["spare_block_count"], 1)

    def test_generated_support_directory_contains_final_report(self) -> None:
        report = SUPPORT_DIR / "FINAL_EXTERNAL_COST_SUPPORT_REPORT.md"
        self.assertTrue(report.exists(), "Run run_cost_proxy_sensitivity.py first.")
        data = report.read_text(encoding="utf-8")
        self.assertIn("post-hoc", data.lower())

    def test_generated_gap_example_json_is_valid(self) -> None:
        path = SUPPORT_DIR / "implementation_gap_example.json"
        self.assertTrue(path.exists(), "Missing implementation_gap_example.json")
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertIn("gap_rate", payload)


if __name__ == "__main__":
    unittest.main()
