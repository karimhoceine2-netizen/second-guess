"""Read the finished bug dataset."""

from __future__ import annotations

import json
from ast import literal_eval
from dataclasses import dataclass
from pathlib import Path

from .source import ROOT
from .task import Case, Task

TASKS = ROOT / "data" / "tasks.jsonl"
TASKS_2 = ROOT / "data" / "tasks_2.jsonl"  # Second exam, from exercises that were never used before.


@dataclass(frozen=True)
class Row:
    task: Task
    split: str
    rule: str
    failing_share: float


def load_rows(open_final_exam: bool = False, path: Path = TASKS) -> list[Row]:
    """An exam stays out unless someone asks for it by name."""
    rows = []
    with path.open() as file:
        for line in file:
            raw = json.loads(line)
            if raw["split"].startswith("final") and not open_final_exam:
                continue
            visible, hidden = (
                tuple(Case(literal_eval(c["args"]), literal_eval(c["expected"])) for c in raw[key])
                for key in ("visible", "hidden")
            )
            task = Task(raw["id"], raw["family"], raw["description"], raw["entry"], raw["buggy_code"], visible, hidden)
            rows.append(Row(task, raw["split"], raw["rule"], raw["failing_share"]))
    return rows
