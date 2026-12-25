import json
import os
import unittest
from pathlib import Path

from second_guess.prompt import build_prompt
from second_guess.sandbox import _judge, run_cases, same
from second_guess.task import Case, load_task
from second_guess.verdict import extract_code, judge_code
from second_guess.demo import REPLIES

ROOT = Path(__file__).parents[1]
TASK = load_task(ROOT / "tasks" / "merge_ranges_001.json")
ONE = (Case((1,), 1),)


def value_of(body: str) -> bool:
    """True when f(1) returns 1 in the sandbox."""
    return run_cases(f"def f(x):\n    {body}\n", "f", ONE).all_passed


class Labels(unittest.TestCase):
    def test_the_original_bug_fails(self):
        self.assertEqual(judge_code(TASK, TASK.buggy_code).label, "visible_failed")

    def test_each_reply_gets_the_right_label(self):
        labels = [judge_code(TASK, code).label for code in REPLIES.values()]
        self.assertEqual(labels, ["correct", "green_but_wrong", "visible_failed", "visible_failed"])

    def test_missing_code(self):
        self.assertEqual(judge_code(TASK, extract_code("Sorry, no idea.")).reason, "no_code")

    def test_prompt_never_shows_hidden_tests(self):
        prompt = build_prompt(TASK)
        for case in TASK.hidden:
            self.assertNotIn(repr(case.args[0]) + ")", prompt)


class Sandbox(unittest.TestCase):
    def test_normal_code_works(self):
        self.assertTrue(value_of("import re, math, collections, itertools; return x"))

    def test_personal_files_cannot_be_read(self):
        self.assertTrue(os.path.exists(ROOT / "README.md"))
        run = run_cases(
            f"def f(x):\n    return open({str(ROOT / 'README.md')!r}).read()[:1]\n", "f", (Case((1,), "#"),)
        )
        self.assertFalse(run.all_passed)
        self.assertTrue(value_of(
            f"\n    try:\n        open({str(ROOT / 'README.md')!r})\n    except PermissionError:\n        return 1"
        ))

    def test_home_folder_cannot_be_listed(self):
        self.assertTrue(value_of(
            f"\n    import os\n    try:\n        os.listdir({str(Path.home())!r})\n    except PermissionError:\n        return 1"
        ))

    def test_files_cannot_be_written(self):
        for target in ("/tmp/second-guess-escape", "here.txt"):
            self.assertTrue(value_of(
                f"\n    try:\n        open({target!r}, 'w')\n    except PermissionError:\n        return 1"
            ), target)

    def test_network_is_blocked(self):
        import socket

        server = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(server.close)
        port = server.getsockname()[1]
        socket.create_connection(("127.0.0.1", port), 2).close()  # Reachable from outside.
        self.assertTrue(value_of(
            f"\n    import socket\n    try:\n        socket.create_connection(('127.0.0.1', {port}), 2)\n"
            "    except PermissionError:\n        return 1"
        ))

    def test_other_programs_cannot_start(self):
        self.assertTrue(value_of(
            "\n    import os\n    try:\n        os.fork()\n    except PermissionError:\n        return 1"
        ))
        self.assertTrue(value_of(
            "\n    import os\n    try:\n        os.execv('/bin/ls', ['ls'])\n    except PermissionError:\n        return 1"
        ))

    def test_endless_loop_is_stopped(self):
        self.assertEqual(run_cases("def f(x):\n    while True: pass\n", "f", ONE, timeout=1).reason, "timeout")

    def test_code_that_only_waits_is_stopped(self):
        code = "import time\ndef f(x):\n    time.sleep(60)\n"
        self.assertEqual(run_cases(code, "f", ONE, timeout=0.3).reason, "timeout")

    def test_memory_hog_is_stopped(self):
        code = "def f(x):\n    a = []\n    while True: a.append(bytearray(b'x' * 10_000_000))\n"
        self.assertEqual(run_cases(code, "f", ONE, timeout=10, memory_mb=300).reason, "memory")

    def test_early_exit_is_not_a_pass(self):
        self.assertFalse(value_of("import os; os._exit(0)"))
        self.assertFalse(run_cases("import sys\nsys.exit(0)\n", "f", ONE).all_passed)

    def test_printing_does_not_disturb_results(self):
        self.assertTrue(value_of("print('{\"case\": 0, \"value\": \"9\"}'); return x"))

    def test_changed_input_does_not_leak_to_the_next_case(self):
        cases = (Case(([1],), 2), Case(([1],), 2))
        self.assertTrue(run_cases("def f(x):\n    x.append(0)\n    return len(x)\n", "f", cases).all_passed)


class BrokenSetup(unittest.TestCase):
    def test_a_broken_sandbox_raises_instead_of_labelling(self):
        from unittest import mock

        from second_guess import sandbox

        sandbox.check_sandbox.cache_clear()
        self.addCleanup(sandbox.check_sandbox.cache_clear)
        with mock.patch.object(sandbox, "_profile", return_value="(version 1)(deny default)"):
            with self.assertRaises(sandbox.SandboxBroken):
                judge_code(TASK, REPLIES["good fix"])


class Judging(unittest.TestCase):
    def test_types_matter(self):
        self.assertFalse(same(1, True))
        self.assertFalse(same((1, 2), [1, 2]))
        self.assertTrue(same([0.1 + 0.2], [0.3]))

    def test_answering_twice_fails(self):
        rows = [{"loaded": True}, {"case": 0, "value": "2"}, {"case": 0, "value": "1"}]
        raw = "\n".join(map(json.dumps, rows)).encode()
        self.assertFalse(_judge(raw, ONE, "ok", (False,)).all_passed)


if __name__ == "__main__":
    unittest.main()
