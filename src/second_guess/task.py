"""A bug-fixing task: broken code, one visible test and a set of hidden tests."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Case:
    """One function call and the answer it should give. Values are Python literals."""

    args: tuple[Any, ...]
    expected: Any


@dataclass(frozen=True)
class Task:
    id: str
    family: str  # Bugs made from the same exercise share a family and never cross a data split.
    description: str
    entry: str
    buggy_code: str
    visible: tuple[Case, ...]
    hidden: tuple[Case, ...]


def load_task(path: Path) -> Task:
    """Read a task from JSON. Arguments and answers are stored as Python literals in text."""
    from ast import literal_eval

    raw = json.loads(path.read_text())

    def cases(key: str) -> tuple[Case, ...]:
        return tuple(Case(literal_eval(c["args"]), literal_eval(c["expected"])) for c in raw[key])

    return Task(
        id=raw["id"],
        family=raw["family"],
        description=raw["description"],
        entry=raw["entry"],
        buggy_code=raw["buggy_code"],
        visible=cases("visible"),
        hidden=cases("hidden"),
    )
