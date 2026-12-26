"""Turn the EvalPlus files into plain exercises: working code plus many tests."""

from __future__ import annotations

import ast
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .sandbox import run_cases
from .task import Case

ROOT = Path(__file__).parents[2]
RAW = ROOT / "data" / "evalplus"
EXERCISES = ROOT / "data" / "exercises.jsonl"
MAX_CPU_SECONDS = 0.5  # Ten times below the limit used for judging.


@dataclass(frozen=True)
class Exercise:
    family: str
    description: str
    entry: str
    code: str
    cases: tuple[Case, ...]


def _literal(source: str, name: str):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == name:
            return ast.literal_eval(node.value)
    raise ValueError(f"no {name}")


def _without_docstring(code: str, entry: str) -> tuple[str, str | None]:
    tree = ast.parse(code)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == entry:
            text = ast.get_docstring(node)
            if text and len(node.body) > 1:
                node.body = node.body[1:]
            return ast.unparse(tree) + "\n", text
    raise ValueError("no entry function")


def _convert(row: dict) -> Exercise | None:
    """Return None when the tests are not plain values or the reference code fails them."""
    try:
        inputs, results = _literal(row["test"], "inputs"), _literal(row["test"], "results")
        if "entry_point" in row:
            entry, raw = row["entry_point"], row["prompt"] + row["canonical_solution"]
            family = row["task_id"].replace("/", "_")
        else:
            entry = re.search(r"assertion\((\w+)\(\*inp", row["test"]).group(1)
            raw, family = row["code"], f"MBPP_{row['task_id']}"
        code, docstring = _without_docstring(raw, entry)
        cases = tuple(Case(tuple(i), r) for i, r in zip(inputs, results, strict=True))
    except (ValueError, AttributeError, SyntaxError):
        return None
    if len(cases) < 5:
        return None
    outcome = run_cases(code, entry, cases)
    # Slow exercises come too close to the time limit, which would give correct code a wrong label.
    if not outcome.all_passed or outcome.cpu_seconds > MAX_CPU_SECONDS:
        return None
    description = docstring if "entry_point" in row else row["prompt"]
    return Exercise(family, (description or "").strip(), entry, code, cases)


def prepare() -> int:
    import pyarrow.parquet as pq

    rows = [row for path in sorted(RAW.glob("*/data/*.parquet")) for row in pq.read_table(path).to_pylist()]
    with ThreadPoolExecutor(4) as pool:
        found = [exercise for exercise in pool.map(_convert, rows) if exercise and exercise.description]
    with EXERCISES.open("w") as file:
        for e in found:
            cases = [[repr(c.args), repr(c.expected)] for c in e.cases]
            file.write(json.dumps([e.family, e.description, e.entry, e.code, cases]) + "\n")
    return len(found)


def load_exercises(path: Path = EXERCISES) -> list[Exercise]:
    exercises = []
    with path.open() as file:
        for line in file:
            family, description, entry, code, cases = json.loads(line)
            parsed = tuple(Case(ast.literal_eval(a), ast.literal_eval(b)) for a, b in cases)
            exercises.append(Exercise(family, description, entry, code, parsed))
    return exercises


if __name__ == "__main__":
    print(prepare(), "exercises ready")
