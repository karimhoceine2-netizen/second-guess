"""Build the bug dataset: apply the bug rules to working code and keep the changes that tests can catch."""

from __future__ import annotations

import ast
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import bugs, splits
from .mutate import variants
from .sandbox import run_cases
from .source import ROOT, Exercise, load_exercises

TASKS = ROOT / "data" / "tasks.jsonl"
PER_FAMILY = 2


def _order(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _is_empty_answer(code: str, entry: str) -> bool:
    """True for `return x` alone: that is a missing solution, not a bug."""
    for node in ast.parse(code).body:
        if isinstance(node, ast.FunctionDef) and node.name == entry and len(node.body) == 1:
            only = node.body[0]
            return isinstance(only, ast.Return) and isinstance(only.value, (ast.Name, ast.Constant))
    return False


def make_bugs(exercise: Exercise) -> list[dict]:
    """Try changes in a fixed shuffled order and keep the first usable ones, each from another rule."""
    options = [(name, code) for name, rule in bugs.RULES.items() for code in variants(exercise.code, rule)]
    options.sort(key=lambda option: _order(exercise.family + option[0] + option[1]))
    kept: list[dict] = []
    for name, code in options:
        if len(kept) == PER_FAMILY:
            break
        if any(name == row["rule"] or code == row["buggy_code"] for row in kept):
            continue
        if _is_empty_answer(code, exercise.entry):
            continue
        outcome = run_cases(code, exercise.entry, exercise.cases, timeout=2)
        if outcome.reason != "ok":
            continue
        visible = bugs.choose_visible(list(outcome.passed))
        if visible is None:
            continue
        cases = [{"args": repr(c.args), "expected": repr(c.expected)} for c in exercise.cases]
        kept.append({
            "id": f"{exercise.family}__{name}",
            "family": exercise.family,
            "split": splits.assign_split(exercise.family),
            "rule": name,
            "description": exercise.description,
            "entry": exercise.entry,
            "buggy_code": code,
            "failing_share": round(1 - sum(outcome.passed) / len(outcome.passed), 4),
            "visible": [cases[visible]],
            "hidden": cases[:visible] + cases[visible + 1:],
        })
    return kept


def build(path: Path = TASKS) -> list[dict]:
    with ThreadPoolExecutor(4) as pool:
        rows = [row for found in pool.map(make_bugs, load_exercises()) for row in found]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return rows


def show(rows: list[dict]) -> None:
    print(f"\n{len(rows)} bugs from {len({row['family'] for row in rows})} exercises\n")
    for title, key in (("Per rule", "rule"), ("Per group", "split")):
        print(title)
        for name, count in Counter(row[key] for row in rows).most_common():
            print(f"  {name:<22}{count:>5}  {count / len(rows):>4.0%}")
    subtle = sum(row["failing_share"] < 0.2 for row in rows)
    print(f"Subtle (fewer than 20% of the tests fail): {subtle}")


if __name__ == "__main__":
    made = build()
    show(made)
    print(f"\nSaved in {TASKS.relative_to(ROOT)}")
