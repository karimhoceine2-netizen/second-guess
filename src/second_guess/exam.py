"""The final exam: 128 bugs that no version, meter or decision has ever seen. It opens once.

Fixed on 25 December 2026, after night 2 and before the result of night 3:
- Question 1: does the version that won the nights solve more exam bugs than the original model?
- Question 2: does the doubt meter let fewer wrong fixes through than taking the first green one,
  when a human looks at 20% of the bugs?
- Two questions, so each needs a 97.5% margin that stays above zero. Luck is counted per exercise.
- Everything else is shown but proves nothing: hidden states against cheap signals, other shares
  for the human, and the same training repeated with two other seeds.
- Whatever comes out is published, and nothing is changed and tried again afterwards.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from .attempts import load_attempts
from .decide import HUMAN, MAIN, pick_best, slipped_through
from .gate import NIGHTS
from .measure import auc, auc_draws, draws
from .night import _call, state
from .source import ROOT
from .train_meter import fit_meter
from .twins import TWINS

SEEDS = (1, 2)
TAIL = 100 * 0.05 / 2 / 2  # Two questions, two sides.
METHODS = ("first green", "cheap", "cheap + states")


def learned_from(home: Path, winner: str) -> list[str]:
    """The same runs the winner was trained on."""
    names = [past["name"] for past in state(home)["history"]]
    return ["base", *(f"{name}_lessons" for name in names[: names.index(winner) + 1])]


def repeats(winner: str) -> list[str]:
    return [] if winner == "base" else [f"{winner}_seed{seed}" for seed in SEEDS]


def finished_winner(home: Path = ROOT) -> str:
    now = state(home)
    if len(now["history"]) < NIGHTS:
        raise SystemExit("not all learning nights are done, so the winner is not known yet")
    return now["current"]


def prepare(home: Path = ROOT, call=_call) -> None:
    """Everything that must exist before the exam opens. Touches no exam bug."""
    winner = finished_winner(home)
    if winner != "base":
        call("collect", winner, "--version", winner, "--only-on-charger", "--splits", "meter_train", "meter_calibration")
    call("failing", winner)
    call("train_meter", winner)
    for seed, name in zip(SEEDS, repeats(winner)):
        if not (home / "models" / "versions" / f"{name}.safetensors").exists():
            call("learn", *learned_from(home, winner), "--out", name, "--seed", str(seed), "--only-on-charger")


def open_exam(home: Path = ROOT, call=_call) -> dict:
    winner = finished_winner(home)
    if not (home / "runs" / f"{winner}_meter" / "report.json").exists():
        raise SystemExit("prepare first: the meter of the winner is missing")
    missing = [name for name in repeats(winner) if not (home / "models" / "versions" / f"{name}.safetensors").exists()]
    if missing:
        raise SystemExit(f"prepare first: {missing} are missing")
    note = home / "runs" / "exam.json"
    if note.exists() and json.loads(note.read_text())["winner"] != winner:
        raise SystemExit("the exam was already opened for another version, and it opens only once")
    if not note.exists():
        note.write_text(json.dumps({"winner": winner, "opened": f"{datetime.now():%Y-%m-%d %H:%M}"}))
    for name in ("base", *([] if winner == "base" else [winner]), *repeats(winner)):
        words = [] if name == "base" else ["--version", name]
        call("collect", f"exam_{name}", *words, "--open-final-exam", "--only-on-charger", "--splits", "final")
    return report(home, winner)


def read(folder: Path) -> dict[str, dict]:
    return {record["id"]: record for record in (json.loads(path.read_text()) for path in sorted(folder.glob("*.json")))}


def margin(values: np.ndarray) -> list[float]:
    return [float(v) for v in np.nanpercentile(values, [TAIL, 100 - TAIL])]


def _right(record: dict) -> float:
    return sum(a["label"] == "correct" for a in record["attempts"]) / len(record["attempts"])


def compare_versions(old: dict[str, dict], new: dict[str, dict], times: int = 20000) -> dict:
    if not old or old.keys() != new.keys():
        raise ValueError("both versions must have tried exactly the same exam bugs")
    twins, bugs = json.loads(TWINS.read_text()), sorted(old)
    group = np.array([twins.get(old[b]["family"], old[b]["family"]) for b in bugs])
    before, after = (np.array([_right(version[b]) for b in bugs]) for version in (old, new))
    weights = draws(group, times)
    low, high = margin(weights @ (after - before) / weights.sum(1))
    return {"bugs": len(bugs), "exercises": len(set(group.tolist())), "before": float(before.mean()), "after": float(after.mean()),
            "gain": float((after - before).mean()), "margin": [low, high], "proven": low > 0}


def judge_meter(learned: Path, exam: Path, times: int = 4000) -> dict:
    """Train on the meter group exactly as the shipped meter was, then score the exam."""
    lessons = load_attempts(learned, ("meter_train",))
    score, _ = fit_meter(lessons.pick(lessons.green))
    table = load_attempts(exam, ("final",))
    table = table.pick(table.green)
    found, wrong, weights = score(table), ~table.correct, draws(table.group, times)
    trusts = {"first green": np.zeros(len(wrong)), "cheap": found["cheap"], "cheap + states": found["cheap + states"]}
    picked = {name: pick_best(table.task, trust) for name, trust in trusts.items()}

    def slip(name: str, human: float, weight: np.ndarray) -> float:
        rows = picked[name]
        return slipped_through(wrong[rows], trusts[name][rows], human, weight[rows])

    even, none = np.ones(len(wrong)), np.zeros(len(wrong))
    gains = np.array([slip("first green", MAIN, w) - slip("cheap + states", MAIN, w) for w in weights])
    low, high = margin(gains)
    spread = {name: auc_draws(trusts[name], table.correct, none, weights[:2000]) for name in METHODS[1:]}
    return {"green": len(wrong), "wrong": int(wrong.sum()), "bugs": len(set(table.task.tolist())),
            "gain": slip("first green", MAIN, even) - slip("cheap + states", MAIN, even), "margin": [low, high], "proven": low > 0,
            "table": {str(h): {name: slip(name, h, even) for name in METHODS} for h in HUMAN},
            "auc": {name: {"value": auc(trusts[name], table.correct), "margin": margin(spread[name])} for name in spread},
            "states_add": {"value": auc(trusts["cheap + states"], table.correct) - auc(trusts["cheap"], table.correct),
                           "margin": margin(spread["cheap + states"] - spread["cheap"])}}


def report(home: Path, winner: str) -> dict:
    runs = home / "runs"
    base = read(runs / "exam_base")
    result = {"winner": winner, "meter": judge_meter(runs / winner, runs / f"exam_{winner}")}
    if winner != "base":
        result["version"] = compare_versions(base, read(runs / f"exam_{winner}"))
        result["repeats"] = {name: compare_versions(base, read(runs / f"exam_{name}")) for name in repeats(winner)}
    (runs / "exam_report.json").write_text(json.dumps(result, indent=1))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("prepare", "open"))
    if parser.parse_args().step == "prepare":
        prepare()
        print("ready: the exam can be opened")
    else:
        print(json.dumps(open_exam(), indent=1))
