import json
import tempfile
import unittest
from pathlib import Path

import fake_run
import numpy as np

from second_guess import collect, exam


def records(rng, skill):
    return {f"b{n}": {"id": f"b{n}", "family": f"f{n % 78}", "split": "final",
                      "attempts": [{"label": "correct" if rng.random() < s else "visible_failed"} for _ in range(4)]} for n, s in enumerate(skill)}


class Versions(unittest.TestCase):
    def test_equal_versions_are_rarely_proven(self):
        rng = np.random.default_rng(0)
        proven = 0
        for _ in range(400):
            skill = rng.uniform(0, 0.9, 128)
            proven += exam.compare_versions(records(rng, skill), records(rng, skill), times=800)["proven"]
        self.assertLessEqual(proven, 13)  # Promised 1.25%, so about 5 of 400.

    def test_clear_progress_is_proven(self):
        rng = np.random.default_rng(1)
        skill = rng.uniform(0, 0.6, 128)
        found = exam.compare_versions(records(rng, skill), records(rng, skill + 0.25))
        self.assertTrue(found["proven"])
        self.assertAlmostEqual(found["gain"], found["after"] - found["before"])

    def test_needs_the_same_bugs(self):
        rng = np.random.default_rng(2)
        one, two = records(rng, np.full(9, 0.5)), records(rng, np.full(9, 0.5))
        two.pop("b0")
        with self.assertRaises(ValueError):
            exam.compare_versions(one, two)


class Opening(unittest.TestCase):
    def home(self, place, nights=3, current="night1"):
        home = Path(place)
        (home / "runs").mkdir()
        (home / "models" / "versions").mkdir(parents=True)
        history = [{"name": f"night{n + 1}"} for n in range(nights)]
        (home / "runs" / "versions.json").write_text(json.dumps({"current": current, "history": history}))
        return home

    def test_not_before_all_nights_are_done(self):
        with tempfile.TemporaryDirectory() as place, self.assertRaises(SystemExit):
            exam.prepare(self.home(place, nights=2), call=lambda *words: None)

    def test_not_without_preparation(self):
        with tempfile.TemporaryDirectory() as place, self.assertRaises(SystemExit):
            exam.open_exam(self.home(place), call=lambda *words: self.fail("nothing may run"))

    def test_other_seeds_get_the_same_lessons(self):
        with tempfile.TemporaryDirectory() as place:
            did = []
            exam.prepare(self.home(place, current="night2"), call=lambda *words: did.append(words))
        lessons = [words for words in did if words[0] == "learn"]
        self.assertEqual([words[1:6] for words in lessons], [("base", "night1_lessons", "night2_lessons", "--out", f"night2_seed{s}") for s in (1, 2)])
        self.assertFalse(any("final" in words for words in did))

    def test_the_collector_keeps_the_exam_closed(self):
        import sys
        from unittest import mock
        with mock.patch.object(sys, "argv", ["collect", "sneaky", "--splits", "final"]), self.assertRaises(SystemExit) as stop:
            collect.main()
        self.assertIn("closed", str(stop.exception))

    def test_whole_exam_and_no_second_version(self):
        with tempfile.TemporaryDirectory() as place:
            home = self.home(place)
            (home / "runs" / "night1_meter").mkdir()
            (home / "runs" / "night1_meter" / "report.json").write_text("{}")
            for seed in (1, 2):
                (home / "models" / "versions" / f"night1_seed{seed}.safetensors").write_text("x")
            fake_run.make(home / "runs" / "night1", "cheap", exercises=60, seed=5)

            def call(module, name, *words):
                self.assertIn("--open-final-exam", words)
                fake_run.make(home / "runs" / name, "cheap", exercises=50, seed=6)
                for path in (home / "runs" / name).glob("*.json"):
                    path.write_text(json.dumps(json.loads(path.read_text()) | {"split": "final"}))

            found = exam.open_exam(home, call)
            self.assertEqual(found["version"]["gain"], 0)  # The same pretend answers for every version.
            self.assertFalse(found["version"]["proven"])
            self.assertEqual(len(found["repeats"]), 2)
            self.assertGreater(found["meter"]["auc"]["cheap"]["value"], 0.7)
            self.assertTrue(found["meter"]["proven"])
            (home / "runs" / "versions.json").write_text(json.dumps({"current": "night3", "history": [{"name": f"night{n}"} for n in (1, 2, 3)]}))
            (home / "runs" / "night3_meter").mkdir()
            (home / "runs" / "night3_meter" / "report.json").write_text("{}")
            for seed in (1, 2):
                (home / "models" / "versions" / f"night3_seed{seed}.safetensors").write_text("x")
            with self.assertRaises(SystemExit):
                exam.open_exam(home, call)


if __name__ == "__main__":
    unittest.main()
