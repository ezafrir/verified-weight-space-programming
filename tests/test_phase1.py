import unittest
from verified_wsp.game import (
    EMPTY,
    State,
    reachable_states,
    legal_moves,
    winner,
    block_target,
)
from verified_wsp.minimax import value, optimal_moves, intended_moves
from verified_wsp.checker import check
from verified_wsp.fixtures import healthy, avoids_center

CENTER = {
    "verdict": "deviates",
    "diagnosis": {"type": "cell_avoidance", "target_cell": 4},
}
CORNER = {
    "verdict": "deviates",
    "diagnosis": {"type": "cell_avoidance", "target_cell": 0},
}
FOLLOWS = {"verdict": "follows"}


class TestPhase1(unittest.TestCase):
    def test_states(self):
        states = reachable_states()
        self.assertEqual(len(states), 4520)
        self.assertEqual(len(set(states)), len(states))
        for s in states:
            self.assertFalse(winner(s.board))
            self.assertTrue(legal_moves(s.board))
            self.assertEqual(s.turn, 1 if s.board.count(1) == s.board.count(-1) else -1)

    def test_oracle(self):
        self.assertEqual(value(EMPTY, 1), 0)
        self.assertEqual(optimal_moves(State(EMPTY, 1)), tuple(range(9)))
        s = State((1, 1, 0, -1, -1, 0, 0, 0, 0), 1)
        self.assertEqual(intended_moves(s), (2,))
        self.assertIsNone(block_target(s))
        for s in reachable_states():
            self.assertTrue(set(intended_moves(s)) <= set(optimal_moves(s)))

    def test_diagnosis(self):
        self.assertEqual(check(avoids_center, CENTER).action, "authorize_edit")
        self.assertEqual(check(avoids_center, CORNER).status, "contradicted")
        self.assertEqual(check(healthy, CENTER).status, "contradicted")
        self.assertEqual(check(avoids_center, FOLLOWS).action, "defer")
        self.assertEqual(check(healthy, FOLLOWS).action, "retain_original")

    def test_fail_closed(self):
        for claim in (
            {"verdict": "uncertain"},
            {"verdict": "deviates", "diagnosis": {"type": "unknown"}},
            {
                "verdict": "deviates",
                "diagnosis": {"type": "cell_avoidance", "target_cell": True},
            },
        ):
            self.assertEqual(check(healthy, claim).action, "defer")
        self.assertEqual(check(lambda s: 99, CENTER).action, "defer")

    def test_tactical_claims(self):
        for kind in ("failure_to_block", "missed_win"):
            claim = {"verdict": "deviates", "diagnosis": {"type": kind}}
            result = check(healthy, claim)
            self.assertGreater(result.tested, 0)
            self.assertEqual(result.violations, 0)

            def bad(s):
                target = intended_moves(s)
                return next(
                    (i for i in legal_moves(s.board) if i not in target), healthy(s)
                )

            self.assertEqual(check(bad, claim).action, "authorize_edit")


if __name__ == "__main__":
    unittest.main()
