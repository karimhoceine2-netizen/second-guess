#!/usr/bin/env python3
"""Recompute the published numbers from results/. Needs only Python: no model, no GPU, no packages.

This shares no code with src/, so a mistake there is not simply repeated here.

    python3 recheck.py           recompute every number (a few seconds)
    python3 recheck.py --judge   also run all attempts of the first exam against the hidden tests again (macOS, needs the project installed)
"""

import gzip
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
DRAWS = 10000
twins = json.loads((HERE / "src/second_guess/twins.json").read_text())


def lines(name):
    with gzip.open(HERE / "results" / name, "rt") as file:
        yield from map(json.loads, file)


def exercise(family):
    return twins.get(family, family)


def share(record, label="correct"):
    return sum(a["label"] == label for a in record["attempts"]) / len(record["attempts"])


def compare(old, new, tail, seed=1):
    """Mean gain, and its margin when whole exercises are drawn again."""
    if old.keys() != new.keys():
        raise SystemExit("the versions did not try the same bugs")
    groups = defaultdict(list)
    for bug in old:
        groups[exercise(old[bug]["family"])].append(share(new[bug]) - share(old[bug]))
    sums = [(sum(v), len(v)) for v in groups.values()]
    rng, found = random.Random(seed), []
    for _ in range(DRAWS):
        drawn = rng.choices(sums, k=len(sums))
        found.append(sum(s for s, _ in drawn) / sum(n for _, n in drawn))
    found.sort()
    return sum(s for s, _ in sums) / len(old), found[int(DRAWS * tail)], found[int(DRAWS * (1 - tail)) - 1]


def slips(bugs, human=0.2):
    """Share of wrong fixes among the accepted ones, when the least trusted bugs go to a human.

    `bugs` holds (trust, wrong) for the chosen attempt of each bug. Equal trust is treated alike.
    """
    levels, room = defaultdict(lambda: [0, 0]), (1 - human) * len(bugs)
    for trust, wrong in bugs:
        levels[trust][0] += 1
        levels[trust][1] += wrong
    taken = bad = 0.0
    for trust in sorted(levels, reverse=True):
        count, wrong = levels[trust]
        part = min(1.0, (room - taken) / count)
        taken, bad = taken + part * count, bad + part * wrong
        if taken >= room - 1e-9:
            break
    return bad / taken


def main():
    runs = defaultdict(dict)
    for record in lines("attempts.jsonl.gz"):
        runs[record["run"]][record["id"]] = record
    exam_runs = [name for name in runs if name.startswith("exam_")]
    used = {exercise(r["family"]) for name in runs if name not in exam_runs for r in runs[name].values()}
    exam = {exercise(r["family"]) for r in runs["exam_base"].values()}
    print(f"Exam: {len(runs['exam_base'])} bugs from {len(exam)} exercises, {len(exam & used)} of them used before")

    gate = {name: {k: r for k, r in runs[name].items() if r["split"] == "gate"} for name in ("base", "night1", "night2", "night3")}
    print("\nPractice rounds, 98 bugs. A round is kept when the lower margin is above zero.")
    wrong = {n: sum(share(r, "green_but_wrong") for r in gate[n].values()) / len(gate[n]) for n in gate}
    print("  green but wrong: " + ", ".join(f"{n} {v:.1%}" for n, v in wrong.items()))
    for old, new in (("base", "night1"), ("night1", "night2"), ("night1", "night3")):
        gain, low, _ = compare(gate[old], gate[new], 0.05 / 3)
        right = [sum(map(share, gate[n].values())) / len(gate[n]) for n in (old, new)]
        print(f"  {new} against {old:<7}{right[0]:.1%} -> {right[1]:.1%}  gain {gain:+.1%}, at least {low:+.1%}  {'kept' if low > 0 else 'rejected'}")

    print("\nExam question 1: more right fixes than the original model?")
    for name in ("exam_night1", "exam_night1_seed1", "exam_night1_seed2"):
        gain, low, high = compare(runs["exam_base"], runs[name], 0.0125)
        right = [sum(map(share, runs[n].values())) / len(runs[n]) for n in ("exam_base", name)]
        print(f"  {name:<19}{right[0]:.1%} -> {right[1]:.1%}  gain {gain:+.1%} ({low:+.1%} to {high:+.1%})  {'proven' if low > 0 else 'not proven'}")

    scores = defaultdict(list)
    for row in json.loads((HERE / "results/exam_scores.json").read_text()):
        scores[row["id"]].append(row)
    for bug, rows in scores.items():  # The scores must describe the same attempts.
        if [r["right"] for r in rows] != [a["label"] == "correct" for a in runs["exam_night1"][bug]["attempts"] if a["label"] != "visible_failed"]:
            raise SystemExit(f"scores and attempts disagree for {bug}")
    ways = {"first green": lambda r: 0.0, "cheap signals": lambda r: r["cheap"], "doubt meter": lambda r: r["meter"]}
    chosen = {way: {bug: max(rows, key=trust) for bug, rows in scores.items()} for way, trust in ways.items()}
    picked = {way: {bug: (ways[way](r), not r["right"]) for bug, r in best.items()} for way, best in chosen.items()}
    print(f"\nExam question 2: fewer wrong fixes, when a human checks 20% of {len(scores)} bugs?")
    for way in ways:
        print(f"  {way:<15}{slips(list(picked[way].values())):.1%} wrong")
    groups = defaultdict(list)
    for bug in scores:
        groups[exercise(runs["exam_night1"][bug]["family"])].append(bug)
    rng, names, gains = random.Random(2), list(groups), []
    for _ in range(DRAWS):
        drawn = [bug for g in rng.choices(names, k=len(names)) for bug in groups[g]]
        first, meter = ([picked[way][bug] for bug in drawn] for way in ("first green", "doubt meter"))
        gains.append(slips(first) - slips(meter))
    gains.sort()
    gain = slips(list(picked["first green"].values())) - slips(list(picked["doubt meter"].values()))
    low, high = gains[int(DRAWS * 0.0125)], gains[int(DRAWS * 0.9875) - 1]
    print(f"  fewer wrong fixes with the meter: {gain:+.1%} ({low:+.1%} to {high:+.1%})  {'proven' if low > 0 else 'not proven'}")

    second_exam()

    if "--judge" in sys.argv:
        judge(runs, exam_runs)


def second_exam():
    """Repeat every decision of the second exam from the recorded answers, without running any code."""
    counted = []  # (exercise, first green is wrong, approved, approved but wrong, a question was asked)
    for bug in lines("exam2.jsonl.gz"):
        green = [label == "correct" for label in bug["labels"] if label != "visible_failed"]
        if not green:
            continue
        approved, asked = None, False
        if len(green) >= 3:
            left, columns = range(len(green)), bug["answers"]
            split = [(place >= bug["look_alikes"], max(Counter(c).values()), place) for place, c in enumerate(columns) if len(set(c)) > 1]
            if split:
                asked, place = True, min(split)[2]
                if bug["working_code"] is not None:  # None: the question was not allowed, so nobody drops out.
                    left = [fix for fix in left if columns[place][fix] == str(bug["working_code"])]
                columns = columns[:place] + columns[place + 1:]
            if len(left) >= 3 and all(len({c[fix] for fix in left}) == 1 for c in columns):
                approved = left[0]
        counted.append((bug["exercise"], not green[0], approved is not None, approved is not None and not green[approved], asked))

    def rates(rows):
        _, wrong, accepted, slipped, _ = zip(*rows)
        return sum(wrong) / len(rows) - sum(slipped) / sum(accepted), 1 - sum(slipped) / sum(wrong)

    wrong, accepted, slipped, asked = map(sum, list(zip(*counted))[1:])
    print(f"\nSecond exam: {len(counted)} bugs with a green fix, from {len({row[0] for row in counted})} exercises")
    print(f"  first green fix     {wrong} of {len(counted)} wrong ({wrong / len(counted):.1%})")
    print(f"  approved fixes      {slipped} of {accepted} wrong ({slipped / accepted:.1%}), {asked} short questions, a human reads {len(counted) - accepted}")
    rng = random.Random(3)
    drawn = [rates(rng.choices(counted, k=len(counted))) for _ in range(DRAWS)]
    for place, (name, bar) in enumerate((("fewer wrong fixes", 0), ("wrong fixes stopped", 0.8))):
        values = sorted(row[place] for row in drawn)
        low, high = values[int(DRAWS * 0.0125)], values[int(DRAWS * 0.9875) - 1]
        value = rates(counted)[place]
        goal = "proven" if low > 0 else "not proven"
        if place:
            goal = "goal reached" if value >= 0.9 and low >= bar else "goal missed"
        print(f"  {name:<20}{value:.1%} ({low:.1%} to {high:.1%})  {goal}")


def judge(runs, names):
    from ast import literal_eval
    from concurrent.futures import ThreadPoolExecutor

    sys.path.insert(0, str(HERE / "src"))
    from second_guess.task import Case, Task
    from second_guess.verdict import extract_code, judge_code

    tasks = {}
    for raw in lines("bugs.jsonl.gz"):
        visible, hidden = (tuple(Case(literal_eval(c["args"]), literal_eval(c["expected"])) for c in raw[k]) for k in ("visible", "hidden"))
        tasks[raw["id"]] = Task(raw["id"], raw["family"], raw["description"], raw["entry"], raw["buggy_code"], visible, hidden)
    jobs = [(bug, a) for name in names for bug, r in runs[name].items() for a in r["attempts"]]
    with ThreadPoolExecutor(6) as pool:
        again = list(pool.map(lambda job: judge_code(tasks[job[0]], extract_code(job[1]["reply"])).label, jobs))
    changed = sum(label != a["label"] for label, (_, a) in zip(again, jobs))
    print(f"\nJudged {len(jobs)} exam attempts again: {changed} labels changed {dict(Counter(again))}")


if __name__ == "__main__":
    main()
