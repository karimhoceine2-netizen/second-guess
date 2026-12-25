"""Extra bugs for the learning nights, made only from exercises in the agent_train group.

Every night gets its own file with bugs the agent has never tried. All other groups stay untouched.
"""

from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from . import bugs, splits
from .build_dataset import TASKS, _is_empty_answer, _order
from .gate import NIGHTS
from .mutate import variants
from .sandbox import run_cases
from .source import ROOT, Exercise, load_exercises
from .twins import code_shape

PER_FAMILY = 9  # Three new bugs per exercise for each of three nights.
PER_RULE = 3


def practice_file(night: int):
    return ROOT / "data" / f"practice_{night}.jsonl"


def make_practice(exercise: Exercise, taken: frozenset[str]) -> list[dict]:
    options = [(name, code) for name, rule in bugs.RULES.items() for code in variants(exercise.code, rule)]
    options.sort(key=lambda option: _order("practice" + exercise.family + option[0] + option[1]))
    kept, seen, rules = [], set(taken), Counter()
    for name, code in options:
        if len(kept) == PER_FAMILY:
            break
        shape = code_shape(code)
        if shape in seen or rules[name] == PER_RULE or _is_empty_answer(code, exercise.entry):
            continue
        outcome = run_cases(code, exercise.entry, exercise.cases, timeout=2)
        visible = bugs.choose_visible(list(outcome.passed)) if outcome.reason == "ok" else None
        if visible is None:
            continue
        seen.add(shape)
        rules[name] += 1
        cases = [{"args": repr(c.args), "expected": repr(c.expected)} for c in exercise.cases]
        kept.append({
            "id": f"{exercise.family}__practice{len(kept) + 1}", "family": exercise.family, "split": "agent_train", "rule": name,
            "description": exercise.description, "entry": exercise.entry, "buggy_code": code,
            "failing_share": round(1 - sum(outcome.passed) / len(outcome.passed), 4),
            "visible": [cases[visible]], "hidden": cases[:visible] + cases[visible + 1:],
        })
    return kept


def main() -> None:
    # Bugs that already exist in any group are taken, so nothing from an exam can slip into practice.
    with TASKS.open() as file:
        taken = frozenset(code_shape(json.loads(line)["buggy_code"]) for line in file)
    exercises = [e for e in load_exercises() if splits.assign_split(e.family) == "agent_train"]
    with ThreadPoolExecutor(3) as pool:
        made = list(pool.map(lambda e: make_practice(e, taken), exercises))
    for night in range(1, NIGHTS + 1):
        rows = [row for found in made for row in found[night - 1 :: NIGHTS]]
        practice_file(night).write_text("".join(json.dumps(row) + "\n" for row in rows))
        print(f"night {night}: {len(rows)} new bugs from {len({r['family'] for r in rows})} exercises, {dict(Counter(r['rule'] for r in rows))}")


if __name__ == "__main__":
    main()
