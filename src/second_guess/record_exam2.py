"""Run the check of the second exam again and save what every green fix answered, for recheck.py.

The file holds no exercise texts. Per bug it has the verdict on every attempt and, for every made-up
input, which green fixes gave the same answer. That is enough to repeat every decision without
running any code.
"""

from __future__ import annotations

import gzip
import json
from concurrent.futures import ThreadPoolExecutor

from .cross_check import NEEDED, answers_of, best_question, make_inputs
from .dataset import TASKS_2, load_rows
from .exam2 import VERSIONS
from .leetcode import EXERCISES_2
from .source import ROOT, load_exercises
from .verdict import extract_code

OUT = ROOT / "results" / "exam2.jsonl.gz"


def main() -> None:
    rows = [row for row in load_rows(True, TASKS_2) if row.split == "final_2"]
    working = {exercise.family: exercise.code for exercise in load_exercises(EXERCISES_2)}

    def one(row) -> dict:
        attempts = []
        for name in VERSIONS:
            attempts += json.loads((ROOT / "runs" / f"exam2_{name}" / f"{row.task.id}.json").read_text())["attempts"]
        line = {"id": row.task.id, "exercise": row.task.family, "labels": [a["label"] for a in attempts]}
        green = [extract_code(a["reply"]) for a in attempts if a["label"] != "visible_failed"]
        if len(green) < NEEDED:
            return line
        inputs, similar = make_inputs(row.task)
        answers = [answers_of(code, row.task, inputs) for code in green]
        # "00100" means: the third green fix gave another answer than the rest on this input.
        same = ["".join(str(list(dict.fromkeys(given)).index(answer)) for answer in given) for given in zip(*answers)]
        line |= {"look_alikes": similar, "answers": same}
        place = best_question(answers, similar)
        if place is not None:
            right = answers_of(working[row.task.family], row.task, [inputs[place]])[0]
            given = list(dict.fromkeys(fix[place] for fix in answers))
            # The number of the right answer, "none" when nobody gave it, null when this input is not allowed.
            line["working_code"] = None if right in ("crash", "no answer") else given.index(right) if right in given else "none"
        return line

    with ThreadPoolExecutor(8) as pool:
        lines = list(pool.map(one, rows))
    with gzip.GzipFile(OUT, "wb", mtime=0) as file:
        file.write("".join(json.dumps(line) + "\n" for line in lines).encode())
    print(len(lines), "bugs saved in", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
