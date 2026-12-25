"""Pack the recorded runs into results/, small enough to publish. Hidden states stay out: they take 1.7 GB."""

from __future__ import annotations

import gzip
import json

import numpy as np

from .attempts import load_attempts
from .build_dataset import TASKS
from .exam import finished_winner, repeats
from .gate import NIGHTS
from .practice import practice_file
from .source import ROOT
from .train_meter import fit_meter

OUT = ROOT / "results"


def _pack(name: str, lines: list[str]) -> None:
    # No name and no time inside, so the same content always gives the same file.
    with (OUT / name).open("wb") as raw, gzip.GzipFile("", "wb", 9, raw, mtime=0) as file:
        file.write("".join(line + "\n" for line in lines).encode())


def exam_scores(winner: str) -> list[dict]:
    """What the meter thought of every green exam attempt, so the exam can be recomputed without the model."""
    lessons = load_attempts(ROOT / "runs" / winner, ("meter_train",))
    score, _ = fit_meter(lessons.pick(lessons.green))
    table = load_attempts(ROOT / "runs" / f"exam_{winner}", ("final",))
    table = table.pick(table.green)
    found = score(table)
    return [{"id": bug, "right": bool(right), "cheap": float(cheap), "meter": float(meter)}
            for bug, right, cheap, meter in zip(table.task.tolist(), table.correct, found["cheap"], found["cheap + states"], strict=True)]


def main() -> None:
    OUT.mkdir(exist_ok=True)
    winner, runs = finished_winner(), ROOT / "runs"
    rounds = [past["name"] for past in json.loads((runs / "versions.json").read_text())["history"]]
    names = ["base", *(n for r in rounds for n in (f"{r}_lessons", r)), "exam_base", *(f"exam_{n}" for n in (winner, *repeats(winner)))]
    lines = []
    for name in names:
        for path in sorted((runs / name).glob("*.json")):
            record = json.loads(path.read_text())
            lines.append(json.dumps({"run": name, **{k: record[k] for k in ("id", "family", "split", "rule", "attempts")}}))
    _pack("attempts.jsonl.gz", lines)
    _pack("bugs.jsonl.gz", TASKS.read_text().splitlines())
    for night in range(1, NIGHTS + 1):
        _pack(f"practice_{night}.jsonl.gz", practice_file(night).read_text().splitlines())
    (OUT / "exam_scores.json").write_text(json.dumps(exam_scores(winner), indent=0) + "\n")
    for name in ("versions.json", "exam_report.json"):
        (OUT / name).write_text((runs / name).read_text().rstrip() + "\n")
    print(f"{len(lines)} records from {len(names)} runs, {sum(p.stat().st_size for p in OUT.iterdir()) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
