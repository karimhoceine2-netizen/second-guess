import unittest

import numpy as np

from second_guess.attempts import CHEAP, Table
from second_guess.decide import decide, pick_best, slipped_through


class Choosing(unittest.TestCase):
    def test_picks_the_most_trusted_and_the_first_on_a_tie(self):
        task = np.array(["a", "a", "a", "b", "b"])
        self.assertEqual(pick_best(task, np.array([0.1, 0.9, 0.9, 0.5, 0.2])).tolist(), [1, 3])

    def test_slips_by_hand(self):
        wrong, trust, one = np.array([0, 0, 1, 1]), np.array([0.9, 0.8, 0.7, 0.1]), np.ones(4)
        self.assertAlmostEqual(slipped_through(wrong, trust, 0.0, one), 0.5)
        self.assertAlmostEqual(slipped_through(wrong, trust, 0.25, one), 1 / 3)
        self.assertAlmostEqual(slipped_through(wrong, trust, 0.5, one), 0.0)

    def test_no_reward_for_file_order(self):
        """When every bug has the same trust, sending some to a human must not help."""
        for wrong in ([0, 0, 1, 1], [1, 1, 0, 0]):
            self.assertAlmostEqual(slipped_through(np.array(wrong), np.zeros(4), 0.5, np.ones(4)), 0.5)

    def test_weights_equal_copies(self):
        wrong, trust = np.array([1, 0, 1]), np.array([0.3, 0.2, 0.1])
        double = slipped_through(np.repeat(wrong, [2, 1, 1]), np.repeat(trust, [2, 1, 1]), 0.25, np.ones(4))
        self.assertAlmostEqual(slipped_through(wrong, trust, 0.25, np.array([2.0, 1, 1])), double)

    def test_perfect_doubt_beats_guessing(self):
        rng = np.random.default_rng(0)
        n = 60
        task = np.repeat(np.arange(n), 4).astype(str)
        right = rng.random(4 * n) < 0.6
        table = Table(task, task, task, np.where(right, "correct", "green_but_wrong"), rng.random((4 * n, len(CHEAP))), {})
        found = decide(table, {"cheap": rng.random(4 * n), "cheap + states": right * 1.0}, np.ones((20, 4 * n)))
        self.assertGreater(found["gain"], 0.2)
        self.assertLess(found["table"]["0.0"]["cheap + states"], 0.1)
        self.assertAlmostEqual(found["table"]["0.2"]["first green"], found["table"]["0.0"]["first green"])


if __name__ == "__main__":
    unittest.main()
