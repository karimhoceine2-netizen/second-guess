"""The second exam: do fixes that check each other solve the problem that a green test leaves?

The first exam showed that the doubt meter helps, but not enough to prove it. So this is a new idea,
tested on new exercises from another source. Fixed on 26 December 2026, before the exam opened:

- 300 bugs from 300 easy LeetCodeDataset exercises. None was used before, for anything.
- Every bug gets 8 attempts: 4 by the original model and 4 by night1, the version that won the first gate.
- The rule in cross_check.py approves a fix when at least 3 green fixes agree on every made-up input,
  if needed after a human answered one short question. It never reads a hidden test.
- The working code plays the human, so this assumes a human who answers that one question correctly.
- Compared with the usual habit: trust the first green fix.
- Question 1: are the fixes that the rule approves wrong less often than first green fixes?
- Question 2: is the problem almost solved? Only when at least 90% of the wrong first green fixes are
  stopped and the margin stays above 80%.
- Two questions, so each gets a 97.5% margin. Luck is counted per exercise.
- Everything else is shown but proves nothing: the rule without any question, how much code a human
  still reads, and the doubt meter at the same amount of reading.
- Whatever comes out is published, and nothing is changed and tried again afterwards.

The rule was chosen on 287 old practice bugs and 41 new ones, which are not in this exam. A first
version approved nothing on 11 trial bugs, because made-up input was often not allowed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

from .attempts import load_attempts
from .build_dataset import make_bugs
from .cross_check import answers_of, cross_check
from .dataset import TASKS_2, load_rows
from .decide import pick_best, slipped_through
from .exam import margin
from .leetcode import EXERCISES_2
from .measure import draws
from .night import _call
from .source import ROOT, load_exercises
from .train_meter import fit_meter
from .verdict import extract_code

BUGS, PILOT, BLOCK = 300, 48, 50
VERSIONS = ("base", "night1")
STOPPED, FLOOR = 0.90, 0.80
RULE_FILES = ("cross_check.py", "exam2.py", "sandbox.py", "_child.py", "verdict.py", "prompt.py")


def _order(text: str) -> str:
    return hashlib.sha256(("second exam " + text).encode()).hexdigest()


def build(path: Path = TASKS_2) -> list[dict]:
    """One bug per exercise. A fixed lottery picks the exam; the next few are for a trial run."""
    with ThreadPoolExecutor(4) as pool:
        found = [bugs[0] for bugs in pool.map(make_bugs, load_exercises(EXERCISES_2)) if bugs]
    found.sort(key=lambda row: _order(row["family"]))
    if len(found) < BUGS + PILOT:
        raise SystemExit(f"only {len(found)} bugs, which is too few")
    rows = [row | {"split": "final_2" if number < BUGS else "pilot_2"} for number, row in enumerate(found[: BUGS + PILOT])]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return rows


def fingerprint() -> dict[str, str]:
    """Shows afterwards that neither the rule nor the bugs changed once the exam was open."""
    files = [Path(__file__).with_name(name) for name in RULE_FILES] + [TASKS_2]
    return {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in files}


def collect(prefix: str, split: str, blocks: int, home: Path = ROOT, call=_call) -> None:
    """Both versions take turns, so an interrupted run still leaves complete bugs."""
    for block in range(1, blocks + 1):
        for name in VERSIONS:
            done = len(list((home / "runs" / f"{prefix}_{name}").glob("*.json")))
            if done >= block * BLOCK:
                continue
            words = [] if name == "base" else ["--version", name]
            call("collect", f"{prefix}_{name}", *words, "--second", "--open-final-exam", "--only-on-charger",
                 "--splits", split, "--limit", str(block * BLOCK - done))


def judge(prefix: str, split: str, home: Path = ROOT) -> list[dict]:
    """One line per bug with at least one green fix. The rule never sees the labels."""
    rows = [row for row in load_rows(True, TASKS_2) if row.split == split]
    right_code = {exercise.family: exercise.code for exercise in load_exercises(EXERCISES_2)}

    def one(row) -> dict:
        green = []
        for name in VERSIONS:
            record = json.loads((home / "runs" / f"{prefix}_{name}" / f"{row.task.id}.json").read_text())
            green += [(extract_code(a["reply"]), a["label"] == "correct") for a in record["attempts"] if a["label"] != "visible_failed"]
        line = {"id": row.task.id, "group": row.task.family, "green": len(green)}
        if not green:
            return line

        def ask(text: str) -> str | None:
            """Stands in for the human: the working code answers this one question. A crash means: not allowed."""
            answer = answers_of(right_code[row.task.family], row.task, [text])[0]
            return None if answer in ("crash", "no answer") else answer

        found = cross_check(row.task, [code for code, _ in green], ask)
        return line | {"first_right": green[0][1], "how": found.how, "question": found.question,
                       "chosen_right": None if found.chosen is None else green[found.chosen][1]}

    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(one, rows))


def compare(seen: list[dict], ways: tuple[str, ...], weights: np.ndarray) -> dict:
    """First green counts every bug with a green fix. The rule counts only what it approves."""
    approved = np.array([line["how"] in ways for line in seen], dtype=float)
    first_wrong = np.array([not line["first_right"] for line in seen], dtype=float)
    slipped = np.array([line["how"] in ways and not line["chosen_right"] for line in seen], dtype=float)

    def numbers(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with np.errstate(divide="ignore", invalid="ignore"):
            before, after = weight @ first_wrong / weight.sum(-1), weight @ slipped / (weight @ approved)
            return before - after, 1 - weight @ slipped / (weight @ first_wrong)

    fewer, stopped = numbers(np.ones(len(seen)))
    fewer_margin, stopped_margin = (margin(values) for values in numbers(weights))
    return {
        "approved": int(approved.sum()), "approved_wrong": int(slipped.sum()), "human_reads_code": int(len(seen) - approved.sum()),
        "fewer_wrong": {"value": float(fewer), "margin": fewer_margin, "proven": fewer_margin[0] > 0},
        "stopped": {"value": float(stopped), "margin": stopped_margin},
    }


def result(lines: list[dict], times: int = 20000) -> dict:
    seen = [line for line in lines if line["green"]]
    weights = draws(np.array([line["group"] for line in seen]), times)
    alone, asked = compare(seen, ("agreed",), weights), compare(seen, ("agreed", "asked"), weights)
    stopped = asked["stopped"]
    solved = asked["fewer_wrong"]["proven"] and stopped["value"] >= STOPPED and stopped["margin"][0] >= FLOOR
    return {"bugs": len(lines), "with_green": len(seen), "first_green_wrong": sum(not line["first_right"] for line in seen),
            "questions": sum(line["question"] is not None for line in seen),
            "with_one_question": asked, "almost_solved": bool(solved), "without_human": alone}


def meter_at_same_work(prefix: str, split: str, human: float, home: Path = ROOT) -> dict:
    """For comparison only: how often the doubt meter is wrong when a human gets equally much work."""
    lessons = load_attempts(home / "runs" / "night1", ("meter_train",))
    score, _ = fit_meter(lessons.pick(lessons.green))
    table = load_attempts(home / "runs" / f"{prefix}_night1", (split,))
    table = table.pick(table.green)
    trust = score(table)["cheap + states"]
    rows = pick_best(table.task, trust)
    return {"wrong": slipped_through(~table.correct[rows], trust[rows], human, np.ones(len(rows)))}


def report(prefix: str, split: str, home: Path = ROOT) -> dict:
    lines = judge(prefix, split, home)
    found = result(lines)
    found["meter"] = meter_at_same_work(prefix, split, found["with_one_question"]["human_reads_code"] / found["with_green"], home)
    (home / "runs" / f"{prefix}_report.json").write_text(json.dumps({"result": found, "bugs": lines}, indent=1))
    return found


def open_exam(home: Path = ROOT, call=_call) -> dict:
    note = home / "runs" / "exam2.json"
    if note.exists():
        if json.loads(note.read_text())["fingerprint"] != fingerprint():
            raise SystemExit("the rule or the bugs changed after the exam was opened")
    else:
        note.write_text(json.dumps({"opened": f"{datetime.now():%Y-%m-%d %H:%M}", "fingerprint": fingerprint()}, indent=1))
    collect("exam2", "final_2", -(-BUGS // BLOCK), home, call)
    return report("exam2", "final_2", home)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("build", "pilot", "open"))
    step = parser.parse_args().step
    if step == "build":
        print(len(build()), "bugs ready")
    elif step == "pilot":
        collect("pilot2", "pilot_2", 1)
        print(json.dumps(report("pilot2", "pilot_2"), indent=1))
    else:
        print(json.dumps(open_exam(), indent=1))
