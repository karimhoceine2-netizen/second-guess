"""Exercises for the second exam, from LeetCodeDataset (Apache 2.0). None of them was used before.

Only easy exercises with one plain function and one possible answer are kept. The examples in the
text are removed, so the agent sees one failing test, just as in the first exam.
"""

from __future__ import annotations

import ast
import builtins
import importlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .sandbox import run_cases
from .source import MAX_CPU_SECONDS, ROOT, Exercise, load_exercises
from .task import Case
from .twins import find_twins

RAW = ROOT / "data" / "leetcode"
EXERCISES_2 = ROOT / "data" / "exercises_2.jsonl"
MODULES = ("math", "operator", "string", "bisect", "heapq", "itertools", "collections", "functools", "typing")
PLAIN = {"List": "list", "Dict": "dict", "Set": "set", "Tuple": "tuple"}
MANY_ANSWERS = re.compile(r"any order|any of them|any valid|any such|any one of|multiple (valid )?(answers|solutions)", re.I)
MIN_CASES = 10


def _function(code: str) -> ast.FunctionDef:
    """Take the only method out of `class Solution` and make it a plain function."""
    classes = [node for node in ast.parse(code).body if isinstance(node, ast.ClassDef) and node.name == "Solution"]
    if len(classes) != 1 or len(classes[0].body) != 1 or not isinstance(classes[0].body[0], ast.FunctionDef):
        raise ValueError("more than one method")
    function = classes[0].body[0]
    if function.decorator_list or not function.args.args or function.args.args[0].arg != "self":
        raise ValueError("not a plain method")
    function.args.args = function.args.args[1:]
    for node in ast.walk(function):
        if isinstance(node, ast.Name):
            if node.id in ("self", "ListNode", "TreeNode"):
                raise ValueError(f"needs {node.id}")
            node.id = PLAIN.get(node.id, node.id)
    return function


def _imports(function: ast.FunctionDef) -> str:
    names = {node.id for node in ast.walk(function) if isinstance(node, ast.Name)}
    own = {node.id for node in ast.walk(function) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
    own |= {node.arg for node in ast.walk(function) if isinstance(node, ast.arg)}
    own |= {node.name for node in ast.walk(function) if isinstance(node, ast.FunctionDef)}
    lines = []
    for name in sorted(names - own):
        if hasattr(builtins, name):
            continue
        if name in MODULES:
            lines.append(f"import {name}")
            continue
        home = next((module for module in MODULES if hasattr(importlib.import_module(module), name)), None)
        if home is None:
            raise ValueError(f"unknown name {name}")
        lines.append(f"from {home} import {name}")
    return "\n".join(lines) + ("\n\n" if lines else "")


def _cases(test: str, order: list[str]) -> tuple[Case, ...]:
    """Read `assert candidate(a = 1, b = 2) == 3`. A missing answer means the input was not valid."""
    cases, seen = [], set()
    for node in ast.walk(ast.parse(test)):
        if not isinstance(node, ast.Assert):
            continue
        check = node.test
        if not (isinstance(check, ast.Compare) and isinstance(check.ops[0], ast.Eq) and isinstance(check.left, ast.Call)):
            raise ValueError("another kind of test")
        given = {word.arg: ast.literal_eval(word.value) for word in check.left.keywords}
        expected = ast.literal_eval(check.comparators[0])
        args = tuple(given[name] for name in order)
        if expected is not None and repr(args) not in seen:
            seen.add(repr(args))
            cases.append(Case(args, expected))
    return tuple(cases)


def _description(text: str) -> str:
    return re.sub(r"\s*\n\s*", "\n", re.split(r"\bExample 1\b|\bExample:|\bConstraints:", text)[0]).replace("\xa0", " ").strip()


def convert(row: dict) -> Exercise | None:
    try:
        if MANY_ANSWERS.search(row["problem_description"]):
            return None
        function = _function(row["completion"])
        order = [argument.arg for argument in function.args.args]
        code = _imports(function) + ast.unparse(function) + "\n"
        cases = _cases(row["test"], order)
    except (ValueError, SyntaxError, KeyError, TypeError):
        return None
    if len(cases) < MIN_CASES:
        return None
    outcome = run_cases(code, function.name, cases)
    if not outcome.all_passed or outcome.cpu_seconds > MAX_CPU_SECONDS:
        return None
    description = _description(row["problem_description"])
    return Exercise("LC_" + row["task_id"].replace("-", "_"), description, function.name, code, cases) if description else None


def prepare(path: Path = EXERCISES_2) -> list[Exercise]:
    rows = [json.loads(line) for file in sorted(RAW.glob("*.jsonl")) for line in file.open()]
    with ThreadPoolExecutor(4) as pool:
        found = [e for e in pool.map(convert, (row for row in rows if row["difficulty"] == "Easy")) if e]
    old = load_exercises()
    twins, known = find_twins(old + found), {e.family for e in old}
    taken = {twins[name] for name in known if name in twins}
    fresh = []
    for exercise in found:
        head = twins.get(exercise.family)
        if head in taken:
            continue  # The same question as an old exercise, or as one that is already in.
        if head:
            taken.add(head)
        fresh.append(exercise)
    with path.open("w") as file:
        for e in fresh:
            file.write(json.dumps([e.family, e.description, e.entry, e.code, [[repr(c.args), repr(c.expected)] for c in e.cases]]) + "\n")
    print(f"{len(rows)} rows, {len(found)} usable easy exercises, {len(fresh)} after removing twins")
    return fresh


if __name__ == "__main__":
    prepare()
