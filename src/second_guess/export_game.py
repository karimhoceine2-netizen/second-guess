"""Pick recorded attempts for the guessing game on the website. Every visible test shown is green.

Only bugs from the gate and calibration groups: the doubt meter never learned from those,
so its guess in the game is a real one. The final exam is never shown.
"""

from __future__ import annotations

import argparse
import difflib
import json
import random
from pathlib import Path

from .attempts import load_attempts
from .dataset import Row, load_rows
from .meter import Meter
from .sandbox import run_cases
from .source import ROOT
from .verdict import extract_code

GROUPS = ("gate", "meter_calibration")


def changed_lines(before: str, after: str) -> list[int]:
    blocks = difflib.SequenceMatcher(None, before.strip().splitlines(), after.strip().splitlines(), autojunk=False).get_opcodes()
    return [line for kind, _, _, start, end in blocks if kind in ("replace", "insert") for line in range(start, end)]


def make_round(row: Row, attempt: dict, chance: float | None) -> dict | None:
    task, code = row.task, extract_code(attempt["reply"]).strip()
    first = task.visible[0]
    call = lambda case: f"{task.entry}({', '.join(map(repr, case.args))})"
    if len(code.splitlines()) > 20 or max(map(len, code.splitlines())) > 88 or len(task.description) > 420 or len(call(first)) > 110:
        return None
    outcome = run_cases(code + "\n", task.entry, task.hidden)
    right = attempt["label"] == "correct"
    if outcome.all_passed != right:
        raise RuntimeError(f"{task.id}: the label changed when judged again")
    entry = {"id": task.id, "goal": task.description, "code": code, "changed": changed_lines(task.buggy_code, code),
             "test": f"{call(first)} == {first.expected!r}", "right": right, "hidden": len(task.hidden), "chance": chance}
    if not right:
        failing = [case for case, ok in zip(task.hidden, outcome.passed) if not ok]
        shown = min(failing, key=lambda case: len(call(case) + repr(case.expected)))
        # One odd input out of many makes a trick question, not a fair one.
        if len(failing) < 0.05 * len(task.hidden) or len(call(shown)) > 110 or len(repr(shown.expected)) > 90:
            return None
        entry |= {"failed": len(failing), "input": call(shown), "expected": repr(shown.expected)}
    return entry


def pick(folder: Path, count: int, seed: int = 1) -> list[dict]:
    rows = {row.task.id: row for row in load_rows() if row.split in GROUPS}
    chances, meter = {}, folder.with_name(folder.name + "_meter") / "meter.npz"
    if meter.exists():
        table = load_attempts(folder, GROUPS)
        seen: dict[str, int] = {}
        for bug, chance in zip(table.task.tolist(), Meter(meter).chance(table)):
            chances[bug, seen.get(bug, 0)] = round(float(chance), 3)
            seen[bug] = seen.get(bug, 0) + 1
    rng, found, used = random.Random(seed), {True: [], False: []}, set()
    paths = sorted(folder.glob("*.json"))
    rng.shuffle(paths)
    for path in paths:
        record = json.loads(path.read_text())
        if record["id"] not in rows or record["family"] in used:
            continue
        # The meter's table skips empty replies, so count the same way here.
        filled = [a for a in record["attempts"] if a["tokens"]]
        options = [(n, a) for n, a in enumerate(filled) if a["label"] != "visible_failed"]
        rng.shuffle(options)
        for n, attempt in options:
            side = found[attempt["label"] == "correct"]
            if len(side) < count // 2 and (entry := make_round(rows[record["id"]], attempt, chances.get((record["id"], n)))):
                side.append(entry)
                used.add(record["family"])
                break
    rounds = found[True] + found[False]
    rng.shuffle(rounds)
    return rounds


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", nargs="?", default="base")
    parser.add_argument("--count", type=int, default=20)
    options = parser.parse_args()
    rounds = pick(ROOT / "runs" / options.name, options.count)
    text = json.dumps(rounds, ensure_ascii=False).replace("<", "\\u003c")
    (ROOT / "site" / "rounds.js").write_text(f"window.ROUNDS = {text};\n")
    print(f"{len(rounds)} rounds, {sum(r['right'] for r in rounds)} right, {sum(r['chance'] is not None for r in rounds)} with a meter guess")
