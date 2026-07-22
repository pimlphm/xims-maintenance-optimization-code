from __future__ import annotations

from fractions import Fraction
import unittest

import sympy as sp

import abstract_global_exact_nash as abstract_nash


class AbstractGlobalExactNashTests(unittest.TestCase):
    def test_rationalize_float_keeps_requested_precision(self) -> None:
        value = abstract_nash.rationalize_float(1.23456789, digits=4)
        self.assertEqual(value, sp.Rational("1.2346"))

    def test_stationary_strategy_count_matches_power_set(self) -> None:
        states = ["due", "critical"]
        strategies = abstract_nash.enumerate_stationary_strategies(states)
        self.assertEqual(len(strategies), 4)
        self.assertIn((0, 0), strategies)
        self.assertIn((1, 1), strategies)

    def test_exact_pure_stationary_solver_on_tiny_coordination_game(self) -> None:
        states = ["s0"]
        kernel = {
            "state_to_index": {"s0": 0},
            "expected_transitions": {
                ("s0", (0, 0, 0)): {"s0": Fraction(1, 1)},
                ("s0", (1, 1, 1)): {"s0": Fraction(1, 1)},
                ("s0", (0, 1, 1)): {"s0": Fraction(1, 1)},
                ("s0", (1, 0, 1)): {"s0": Fraction(1, 1)},
                ("s0", (1, 1, 0)): {"s0": Fraction(1, 1)},
                ("s0", (0, 0, 1)): {"s0": Fraction(1, 1)},
                ("s0", (0, 1, 0)): {"s0": Fraction(1, 1)},
                ("s0", (1, 0, 0)): {"s0": Fraction(1, 1)},
            },
            "expected_rewards": {
                ("s0", (0, 0, 0)): (sp.Integer(3), sp.Integer(3), sp.Integer(3)),
                ("s0", (1, 1, 1)): (sp.Integer(5), sp.Integer(5), sp.Integer(5)),
                ("s0", (0, 1, 1)): (sp.Integer(0), sp.Integer(4), sp.Integer(4)),
                ("s0", (1, 0, 1)): (sp.Integer(4), sp.Integer(0), sp.Integer(4)),
                ("s0", (1, 1, 0)): (sp.Integer(4), sp.Integer(4), sp.Integer(0)),
                ("s0", (0, 0, 1)): (sp.Integer(2), sp.Integer(2), sp.Integer(0)),
                ("s0", (0, 1, 0)): (sp.Integer(2), sp.Integer(0), sp.Integer(2)),
                ("s0", (1, 0, 0)): (sp.Integer(0), sp.Integer(2), sp.Integer(2)),
            },
        }
        result = abstract_nash.find_exact_pure_stationary_nash(
            states=states,
            initial_state="s0",
            kernel=kernel,
            discount=Fraction(1, 2),
        )
        profiles = {tuple(item["profile"]) for item in result["equilibria"]}
        self.assertIn((0, 0, 0), profiles)
        self.assertIn((1, 1, 1), profiles)


if __name__ == "__main__":
    unittest.main()
