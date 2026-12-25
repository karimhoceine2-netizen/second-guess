import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import fake_run
from second_guess import attempts, train_meter
from second_guess.measure import auc, auc_draws, calibration_error, draws
from second_guess.meter import Meter
from second_guess.probe import Probe, fit_logistic, main_directions, sigmoid


class Maths(unittest.TestCase):
    def test_auc_by_hand(self):
        correct = np.array([True, False, True, False])
        self.assertEqual(auc(np.array([4.0, 1, 3, 2]), correct), 1.0)
        self.assertEqual(auc(np.array([1.0, 1, 1, 1]), correct), 0.5)
        self.assertEqual(auc(np.array([3.0, 4, 1, 2]), correct), 0.25)
        # Inside blocks only (3 beats nothing, 1 loses to 2): block 0 loses, block 1 loses.
        self.assertEqual(auc(np.array([3.0, 4, 1, 2]), correct, np.array([0, 0, 1, 1])), 0.0)

    def test_bootstrap_matches_copying_rows(self):
        rng = np.random.default_rng(1)
        score, correct, group = rng.normal(size=40), rng.random(40) < 0.5, np.repeat(np.arange(10), 4)
        weights = draws(group, 5)
        fast = auc_draws(score, correct, np.zeros(40), weights)
        for row, value in zip(weights, fast):
            copies = np.repeat(np.arange(40), row.astype(int))
            self.assertAlmostEqual(auc(score[copies], correct[copies]), value)

    def test_logistic_reaches_the_minimum(self):
        rng = np.random.default_rng(2)
        x, y = rng.normal(size=(200, 5)), (rng.random(200) < 0.4).astype(float)
        w, b = fit_logistic(x, y, 3.0)
        left = sigmoid(x @ w + b) - y
        self.assertLess(np.abs(x.T @ left + 3.0 * w).max(), 1e-3)
        self.assertLess(abs(left.sum()), 1e-3)

    def test_directions_match_svd(self):
        for shape in ((30, 80), (80, 30)):
            z = np.random.default_rng(3).normal(size=shape)
            axes, strength = main_directions(z, 6)
            _, s, v = np.linalg.svd(z, full_matrices=False)
            np.testing.assert_allclose(strength, s[:6])
            np.testing.assert_allclose(np.abs(np.sum(axes * v[:6].T, 0)), 1)

    def test_calibration_error(self):
        correct = np.array([True, False] * 50)
        self.assertAlmostEqual(calibration_error(np.full(100, 0.5), correct, bins=1), 0.0)
        self.assertAlmostEqual(calibration_error(np.full(100, 0.9), correct, bins=1), 0.4)


class Worlds(unittest.TestCase):
    """Pretend data with a known answer: the meter must find it, and only it."""

    def run_world(self, world):
        with tempfile.TemporaryDirectory() as place:
            folder = Path(place) / "run"
            fake_run.make(folder, world)
            report = train_meter.train(folder, Path(place) / "meter")
            table = attempts.load_attempts(folder, ("meter_calibration",))
            chance = Meter(Path(place) / "meter" / "meter.npz").chance(table) if report["enough_data"] else None
        return report, table, chance


class Signal(Worlds):
    def test_found_and_saved_meter_works(self):
        report, table, chance = self.run_world("signal")
        self.assertGreater(report["auc"]["cheap + states|same bug"]["value"], 0.75)
        self.assertGreater(report["gain"]["all"]["margin"][0], 0.1)
        self.assertLess(report["calibration_error"]["adjusted"], 0.15)
        self.assertTrue(((chance > 0) & (chance < 1))[table.green].all())
        self.assertTrue((chance[~table.green] == 0).all())
        self.assertGreater(auc(chance[table.green], table.correct[table.green]), 0.75)
        self.assertIn("YES", train_meter.show(report))


class Trap(Worlds):
    def test_nothing_to_learn(self):
        report, _, _ = self.run_world("trap")
        self.assertLess(report["gain"]["all"]["margin"][0], 0)
        self.assertTrue(0.3 < report["auc"]["states|all"]["value"] < 0.7)

    def test_the_trap_is_real(self):
        """Mixing attempts of one exercise over both sides looks superb here, and is worthless."""
        with tempfile.TemporaryDirectory() as place:
            fake_run.make(Path(place), "trap")
            table = attempts.load_attempts(Path(place), ("meter_train",))
        x, side = table.states["last"][:, 3].astype(float), np.random.default_rng(0).random(len(table.task)) < 0.5
        right = np.array([label == "correct" for label in table.label])
        keep = table.green
        probe = Probe.fit(x[side & keep], right[side & keep], 1.0, 32)
        self.assertGreater(auc(probe.score(x[~side & keep]), right[~side & keep]), 0.85)


class CheapOnly(Worlds):
    def test_no_credit_for_the_states(self):
        report, _, _ = self.run_world("cheap")
        self.assertGreater(report["auc"]["average_certainty|all"]["value"], 0.75)
        self.assertLess(report["gain"]["all"]["margin"][0], 0.01)


class Difficulty(Worlds):
    def test_hard_bugs_are_not_mistaken_for_good_judgement(self):
        report, _, _ = self.run_world("difficulty")
        self.assertGreater(report["auc"]["states|all"]["value"], 0.7)
        self.assertLess(report["auc"]["states|same bug"]["value"], 0.62)


class ClearCases(unittest.TestCase):
    def test_second_look_drops_only_near_misses(self):
        with tempfile.TemporaryDirectory() as place:
            folder = Path(place) / "run"
            fake_run.make(folder, "signal")
            shares, small = {}, 0
            for path in sorted(folder.glob("*.json")):
                record = json.loads(path.read_text())
                for n, attempt in enumerate(record["attempts"]):
                    if attempt["label"] == "green_but_wrong":
                        shares[f"{record['id']}#{n}"] = 0.01 if n == 0 else 0.5
                        small += n == 0 and record["split"] == "meter_train"
            (Path(place) / "run_failing.json").write_text(json.dumps(shares))
            report = train_meter.train(folder, Path(place) / "meter")
        self.assertEqual(report["train"]["green_but_wrong"] - report["clear_wrong"], small)
        self.assertGreater(report["clear"]["gain"]["all"]["margin"][0], 0.1)
        self.assertIn("Clear mistakes only", train_meter.show(report))


class Rules(unittest.TestCase):
    def test_folds_never_split_an_exercise(self):
        rng = np.random.default_rng(5)
        group, correct = np.repeat(np.arange(40), 4).astype(str), rng.random(160) < 0.7
        fold = train_meter.make_folds(group, correct, 5, 0)
        self.assertTrue(all(len(set(fold[group == g])) == 1 for g in set(group)))
        wrong = [int((~correct[fold == f]).sum()) for f in range(5)]
        self.assertLessEqual(max(wrong) - min(wrong), 3)

    def test_too_little_data_is_said_out_loud(self):
        with tempfile.TemporaryDirectory() as place:
            folder = Path(place) / "run"
            fake_run.make(folder, "signal", exercises=8)
            report = train_meter.train(folder, Path(place) / "meter")
            self.assertFalse((Path(place) / "meter" / "meter.npz").exists())
        self.assertIn("TOO LITTLE DATA", train_meter.show(report))


if __name__ == "__main__":
    unittest.main()
