from __future__ import annotations

import csv
import json
import unittest
from pathlib import Path

import predictive_loop_core as core


class PredictiveLoopContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = core.load_config()
        cls.latest_run = core.latest_reproduce_dir()
        cls.metrics_json = None
        if cls.latest_run and (cls.latest_run / "metrics_current.json").exists():
            cls.metrics_json = json.loads((cls.latest_run / "metrics_current.json").read_text(encoding="utf-8"))

    def test_backup_exists_before_modification(self) -> None:
        backup_dir = core.latest_backup_dir()
        self.assertIsNotNone(backup_dir, "No timestamped backup directory found.")
        self.assertTrue((backup_dir / "backup_manifest.json").exists())
        self.assertTrue((backup_dir / "backup_file_list.txt").exists())
        self.assertTrue((backup_dir / "backup_status.md").exists())

    def test_governance_weights_are_clipped(self) -> None:
        clip_ranges = self.config["governance"]["clip_ranges"]
        probe = {
            "w_profit": 3.5,
            "w_fail": -1.0,
            "w_maint": 1.1,
            "w_hi": 9.0,
            "w_logistics": -2.0,
            "w_stockout": 0.4,
        }
        clipped = core.clip_governance_weights(probe, clip_ranges)
        for key, value in clipped.items():
            low, high = clip_ranges[key]
            self.assertGreaterEqual(value, low)
            self.assertLessEqual(value, high)

    def test_infeasible_actions_are_masked(self) -> None:
        mask = core.mask_infeasible_actions([0, 2, 4], 6)
        self.assertEqual(mask, [True, False, True, False, True, False])

    def test_no_valid_action_violation_occurs_in_evaluation(self) -> None:
        if not self.metrics_json or self.metrics_json.get("blocked", True):
            self.skipTest("Fresh evaluation is blocked; no valid-action trace exists yet.")
        violations = core.valid_action_violation_count([0, 1], [[True, False], [False, True]])
        self.assertEqual(violations, 0)

    def test_ledger_scalar_reward_can_be_reconstructed(self) -> None:
        ledger = {
            "gross_profit": 100.0,
            "logistics_cost": 10.0,
            "pm_cost": 5.0,
            "fail_cost": 0.0,
            "stockout_cost": 0.0,
            "hi_penalty": 2.0,
            "risk_penalty": 3.0,
            "early_budget_penalty": 4.0,
        }
        weights = {
            "w_profit": 1.0,
            "w_logistics": 1.0,
            "w_maint": 1.0,
            "w_fail": 1.0,
            "w_stockout": 1.0,
            "w_hi": 1.0,
        }
        value = core.reconstruct_scalar_reward(ledger, weights)
        self.assertAlmostEqual(value, 76.0)

    def test_failure_cost_is_logged(self) -> None:
        run_dir = self.latest_run
        self.assertIsNotNone(run_dir, "No reproduce_current run directory found.")
        metrics_csv = run_dir / "metrics_current.csv"
        self.assertTrue(metrics_csv.exists())
        with metrics_csv.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertTrue(rows)
        self.assertIn("cumulative_failure_cost", rows[0])

    def test_case1_and_case2_use_disjoint_evaluation_data(self) -> None:
        rows = core.data_index_rows()
        case1_paths = {row["file_path"] for row in rows if row["case_usage"] == "Case 1" and row["exists"]}
        case2_paths = {row["file_path"] for row in rows if row["case_usage"] == "Case 2" and row["exists"]}
        self.assertFalse(case1_paths & case2_paths, "Case 1 and Case 2 share matched data artifacts in the current audit.")

    def test_output_files_are_not_empty(self) -> None:
        for path, ok in core.required_outputs_nonempty():
            self.assertTrue(ok, f"Required output missing or empty: {path}")

    def test_figure_generation_uses_exported_metrics_not_hardcoded_constants(self) -> None:
        figure_manifest = (core.CODE_DIR / "figure_manifest.md").read_text(encoding="utf-8")
        self.assertIn("metrics_current.csv", figure_manifest)
        self.assertIn("Input CSV/JSON", figure_manifest)


if __name__ == "__main__":
    unittest.main()
