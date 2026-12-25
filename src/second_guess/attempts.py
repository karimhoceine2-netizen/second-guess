"""Turn a finished collection run into tables for the doubt meter."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .twins import TWINS, code_shape
from .verdict import extract_code

LAYERS = (4, 8, 12, 16, 20, 24)
SAVED = ("before", "last", "mean")
KINDS = (*SAVED, "change")  # change = last minus before: what writing did, without what the exercise is
CHEAP = ("prompt_length", "reply_length", "average_certainty", "lowest_certainty", "agreement", "says_correct")


@dataclass(frozen=True)
class Table:
    task: np.ndarray
    group: np.ndarray  # exercise, with twins counted as one
    split: np.ndarray
    label: np.ndarray
    cheap: np.ndarray  # one column per name in CHEAP
    states: dict[str, np.ndarray]  # kind -> attempts x LAYERS x width
    failing: np.ndarray | None = None  # share of hidden tests that fail, only for analysis and never for the meter

    @property
    def green(self) -> np.ndarray:
        return self.label != "visible_failed"

    @property
    def correct(self) -> np.ndarray:
        return self.label == "correct"

    def pick(self, rows: np.ndarray) -> Table:
        return Table(self.task[rows], self.group[rows], self.split[rows], self.label[rows], self.cheap[rows],
                     {kind: values[rows] for kind, values in self.states.items()},
                     None if self.failing is None else self.failing[rows])


def _shape(reply: str) -> str:
    code = extract_code(reply)
    try:
        return code_shape(code) if code else "no code: " + reply
    except (SyntaxError, ValueError, RecursionError):
        return "broken: " + code


def load_attempts(folder: Path, splits: tuple[str, ...]) -> Table:
    twins = json.loads(TWINS.read_text())
    extra = folder.with_name(folder.name + "_failing.json")
    shares = json.loads(extra.read_text()) if extra.exists() else None
    meta, cheap, failing, states = [], [], [], {kind: [] for kind in SAVED}
    for path in sorted(folder.glob("*.json")):
        record = json.loads(path.read_text())
        if record["split"] not in splits:
            continue
        shapes = [_shape(a["reply"]) for a in record["attempts"]]
        with np.load(path.with_suffix(".npz")) as saved:
            for number, attempt in enumerate(record["attempts"]):
                if not attempt["tokens"]:
                    continue  # An empty reply never passes the visible test, so the meter never sees it.
                said = attempt["says_correct"]
                if said is None:
                    said = np.nan  # Red attempts are never asked, and never reach the meter.
                certainty = saved[f"logprobs_{number}"]
                same = sum(shape == shapes[number] for shape in shapes) - 1
                meta.append((record["id"], twins.get(record["family"], record["family"]), record["split"], attempt["label"]))
                cheap.append((np.log(record["prompt_chars"]), np.log(attempt["tokens"]), certainty.mean(),
                              certainty.min(), same / max(1, len(shapes) - 1), said))
                if shares is not None:
                    failing.append(shares[f"{record['id']}#{number}"] if attempt["label"] == "green_but_wrong" else 0.0)
                for kind in SAVED:
                    states[kind].append(saved[kind if kind == "before" else f"{kind}_{number}"][list(LAYERS)])
    if not meta:
        raise ValueError(f"no attempts in {folder} for {splits}")
    columns = [np.array(column) for column in zip(*meta)]
    tables = {kind: np.stack(values) for kind, values in states.items()}
    tables["change"] = tables["last"].astype(np.float32) - tables["before"]
    return Table(*columns, np.array(cheap, dtype=np.float64), tables, None if shares is None else np.array(failing))
