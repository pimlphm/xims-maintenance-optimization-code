from __future__ import annotations

import unittest

import nash_stability_metrics as metrics


class NashStabilityMetricTests(unittest.TestCase):
    def test_compute_empirical_nash_gap(self) -> None:
        gap = metrics.compute_empirical_nash_gap([10.0, 5.0, 4.0], [10.0, 7.5, 3.0])
        self.assertAlmostEqual(gap, 2.5)

    def test_compute_one_step_deviation_gain(self) -> None:
        q_values = {0: [1.0, 3.0, 2.0], 1: [0.5, 0.1, 0.3]}
        selected_actions = {0: 0, 1: 2}
        valid_masks = {0: [True, True, False], 1: [False, True, True]}
        self.assertAlmostEqual(metrics.compute_one_step_deviation_gain(q_values, selected_actions, valid_masks, 0), 2.0)
        self.assertAlmostEqual(metrics.compute_one_step_deviation_gain(q_values, selected_actions, valid_masks, 1), 0.0)

    def test_compute_nash_stability_rate(self) -> None:
        rate = metrics.compute_nash_stability_rate([0.0, 0.2, 0.8, 1.4], tolerance=0.5)
        self.assertAlmostEqual(rate, 0.5)

    def test_case2_local_proxy_rows_have_expected_columns(self) -> None:
        df = metrics.run_local_no_maintenance_nash_audit("Case 2")
        expected = {
            "agent_id",
            "case",
            "governance_profile",
            "current_utility",
            "best_response_utility",
            "nash_gap",
            "relative_nash_gap",
            "current_action",
            "best_response_action",
            "hi_value",
            "mask_status",
            "resource_conflict_change",
            "failure_risk_change",
            "deviation_ledger_shift",
        }
        self.assertTrue(expected.issubset(df.columns))
        self.assertTrue((df["case"] == "Case 2").all())
        self.assertGreater(len(df), 0)


if __name__ == "__main__":
    unittest.main()
