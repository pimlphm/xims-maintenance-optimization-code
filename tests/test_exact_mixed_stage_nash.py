from __future__ import annotations

import unittest

import exact_mixed_stage_nash as exact


class ExactMixedStageNashTests(unittest.TestCase):
    def test_case1_exact_stage_equilibrium_has_no_profitable_deviation(self) -> None:
        payload = exact.solve_case_equilibrium("case1")
        summary = payload["summary"]
        self.assertLessEqual(summary["max_positive_deviation_gain"], 1e-10)
        self.assertEqual(summary["support_actions"], [[4, 8], [0, 1], [4, 7]])

    def test_case2_exact_stage_equilibrium_has_no_profitable_deviation(self) -> None:
        payload = exact.solve_case_equilibrium("case2")
        summary = payload["summary"]
        self.assertLessEqual(summary["max_positive_deviation_gain"], 1e-10)
        self.assertEqual(summary["support_actions"], [[5, 6], [6, 8, 9], [4, 7]])


if __name__ == "__main__":
    unittest.main()
