import json
import random
import tempfile
import unittest
from ast import literal_eval
from pathlib import Path
from unittest import mock

from second_guess import exam2
from second_guess.cross_check import Decision, answers_of, best_question, cross_check, decide, make_inputs, new_arguments
from second_guess.leetcode import convert
from second_guess.sandbox import run_values
from second_guess.task import Case, Task

GOOD = "def f(x):\n    return max(x)\n"
SAME = "def f(x):\n    best = x[0]\n    for y in x:\n        if y > best:\n            best = y\n    return best\n"
WRONG = "def f(x):\n    return x[-1]\n"
TASK = Task("t", "t", "The largest number.", "f", WRONG, (Case(([3, 9, 4, 12],), 12),), (Case(([1],), 1),))


def largest(text):
    return str(max(literal_eval(text)[0]))


def nobody(text):
    raise AssertionError("no question was needed")


class Checking(unittest.TestCase):
    def test_equal_fixes_are_approved_without_a_question(self):
        self.assertEqual(cross_check(TASK, [GOOD, SAME, GOOD], nobody), Decision("agreed", 0))

    def test_one_question_removes_the_wrong_fix(self):
        found = cross_check(TASK, [WRONG, GOOD, SAME, GOOD], largest)
        self.assertEqual((found.how, found.chosen), ("asked", 1))

    def test_too_few_fixes_left_means_a_human_reads_the_code(self):
        self.assertEqual(cross_check(TASK, [WRONG, GOOD, SAME], largest).how, "human")

    def test_two_green_fixes_are_too_few(self):
        self.assertEqual(cross_check(TASK, [GOOD, SAME], nobody).how, "human")

    def test_a_wrong_fix_never_survives_the_question_about_it(self):
        self.assertEqual(cross_check(TASK, [WRONG, WRONG, WRONG, GOOD], largest).how, "human")

    def test_shared_mistake_is_not_seen(self):
        """The known limit of this idea: when every fix is wrong in the same way, it looks fine."""
        self.assertEqual(cross_check(TASK, [WRONG, WRONG, WRONG], nobody).how, "agreed")

    def test_input_that_is_not_allowed_is_ignored(self):
        answers = [["1", "a"], ["1", "a"], ["1", "b"]]
        self.assertEqual(decide(answers, ["(1,)", "(0,)"], 1, lambda text: None), Decision("asked", 0, "(0,)"))

    def test_look_alike_input_is_asked_first(self):
        self.assertEqual(best_question([["1", "a"], ["2", "b"], ["1", "c"]], 1), 0)
        self.assertEqual(best_question([["1", "a"], ["1", "b"]], 1), 1)
        self.assertIsNone(best_question([["1"], ["1"]], 1))

    def test_inputs_are_fixed_new_and_never_use_hidden_tests(self):
        inputs, similar = make_inputs(TASK)
        self.assertEqual((inputs, similar), make_inputs(TASK))
        self.assertEqual(len(inputs), len(set(inputs)))
        self.assertLessEqual(similar, 120)
        other = Task("t", "t", "", "f", WRONG, TASK.visible, (Case(([7, 7],), 7),))
        self.assertEqual((inputs, similar), make_inputs(other))

    def test_rounding_noise_is_no_disagreement(self):
        first = answers_of("def f(x):\n    return 0.1 + 0.2\n", TASK, ["([1],)"])
        self.assertEqual(first, answers_of("def f(x):\n    return 0.3\n", TASK, ["([1],)"]))


class LookAlikes(unittest.TestCase):
    def many(self, *example):
        dice = random.Random(1)
        return [new_arguments(example, dice) for _ in range(300)]

    def test_promises_are_kept(self):
        for numbers, size in self.many([1, 4, 9, 20], 4):
            self.assertEqual(numbers, sorted(numbers))
            self.assertGreaterEqual(min(numbers), 1)
            self.assertEqual(size, len(numbers))
        for left, right in self.many([3, 1, 2], [7, 9, 8]):
            self.assertEqual(len(left), len(right))
        for (table,) in self.many([[1, 2, 3], [4, 5, 6]]):
            self.assertEqual({len(row) for row in table}, {3})
        for (moves,) in self.many("LLRRL"):
            self.assertLessEqual(set(moves), {"L", "R"})
        for (date,) in self.many("02-28-2000"):
            self.assertRegex(date, r"^\d\d-\d\d-\d{4}$")

    def test_mixed_and_empty_values(self):
        for example in ((["Python", 3, 2.5],), ([],), ("",), ({"a": 1},), (("Ann", 30),), (None,), (True,)):
            self.assertEqual(len(self.many(*example)), 300)


class Values(unittest.TestCase):
    def test_values_and_crashes(self):
        code = "def f(x):\n    return 10 // x\n"
        self.assertEqual(run_values(code, "f", ["(5,)", "(0,)"]), ["2", "crash"])

    def test_endless_code_gives_no_answer(self):
        self.assertEqual(run_values("def f(x):\n    while True:\n        pass\n", "f", ["(5,)"], timeout=0.3), ["no answer"])


class Exam(unittest.TestCase):
    @staticmethod
    def line(number, how, first, chosen):
        return {"id": str(number), "group": str(number), "green": 4, "how": how, "question": "(1,)" if how != "agreed" else None,
                "first_right": first, "chosen_right": chosen}

    def test_result_counts(self):
        lines = [self.line(n, "agreed" if n < 50 else "asked" if n < 70 else "human", n >= 20, n != 0) for n in range(100)]
        found = exam2.result([*lines, {"id": "x", "group": "x", "green": 0}], 2000)
        self.assertEqual((found["bugs"], found["with_green"], found["first_green_wrong"], found["questions"]), (101, 100, 20, 50))
        alone, asked = found["without_human"], found["with_one_question"]
        self.assertEqual((alone["approved"], alone["approved_wrong"], alone["human_reads_code"]), (50, 1, 50))
        self.assertEqual((asked["approved"], asked["approved_wrong"], asked["human_reads_code"]), (70, 1, 30))
        self.assertAlmostEqual(alone["fewer_wrong"]["value"], 0.18)
        self.assertAlmostEqual(alone["stopped"]["value"], 0.95)
        self.assertTrue(alone["fewer_wrong"]["proven"] and found["almost_solved"])

    def test_useless_rule_proves_nothing(self):
        found = exam2.result([self.line(n, "agreed", n % 5 > 0, n % 5 > 0) for n in range(100)], 2000)
        self.assertFalse(found["without_human"]["fewer_wrong"]["proven"] or found["almost_solved"])

    def test_approving_nothing_is_no_solution(self):
        self.assertFalse(exam2.result([self.line(n, "human", n % 5 > 0, None) for n in range(100)], 2000)["almost_solved"])

    def test_changed_rule_stops_the_exam(self):
        with tempfile.TemporaryDirectory() as folder:
            home = Path(folder)
            (home / "runs").mkdir()
            (home / "runs" / "exam2.json").write_text(json.dumps({"fingerprint": {"cross_check.py": "old"}}))
            with mock.patch.object(exam2, "fingerprint", return_value={"cross_check.py": "new"}), self.assertRaises(SystemExit):
                exam2.open_exam(home, lambda *words: self.fail("nothing may run"))

    def test_versions_take_turns(self):
        with tempfile.TemporaryDirectory() as folder:
            home, calls = Path(folder), []

            def call(_, name, *words):
                calls.append(name)
                place = home / "runs" / name
                place.mkdir(parents=True, exist_ok=True)
                for _ in range(int(words[-1])):
                    (place / f"{len(list(place.iterdir()))}.json").write_text("{}")

            exam2.collect("e", "final_2", 2, home, call)
            self.assertEqual(calls, ["e_base", "e_night1"] * 2)
            exam2.collect("e", "final_2", 2, home, call)
            self.assertEqual(len(calls), 4)


class Exercises(unittest.TestCase):
    ROW = {"task_id": "add-one", "problem_description": "Add one.\nExample 1:\nInput: 1",
           "completion": "class Solution:\n    def addOne(self, n: int, x: List[int]) -> int:\n        return sum(accumulate(x)) + n + 1\n",
           "test": "def check(candidate):\n" + "".join(f"    assert candidate(n = {n},x = [1, 2]) == {n + 5}\n" for n in range(12))}

    def test_method_becomes_a_function(self):
        exercise = convert(self.ROW)
        self.assertEqual((exercise.family, exercise.entry, exercise.description), ("LC_add_one", "addOne", "Add one."))
        self.assertIn("from itertools import accumulate", exercise.code)
        self.assertIn("list[int]", exercise.code)
        self.assertEqual(len(exercise.cases), 12)

    def test_questions_with_many_answers_are_skipped(self):
        self.assertIsNone(convert(self.ROW | {"problem_description": "Return the answer in any order."}))


if __name__ == "__main__":
    unittest.main()
