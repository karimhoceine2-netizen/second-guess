"""The release gate: a new version only replaces the current one when it is demonstrably better."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .measure import draws
from .source import ROOT
from .twins import TWINS

NIGHTS = 3  # Three challengers get a chance, so each one must clear a stricter bar.
SLACK = 0.05  # Green-but-wrong fixes may not grow by more than five points. Less is within luck for 98 bugs.


def read(folder: Path) -> dict[str, dict]:
    records = (json.loads(path.read_text()) for path in sorted(folder.glob("*.json")))
    return {r["id"]: r for r in records if r["split"] == "gate"}


def share(record: dict, label: str) -> float:
    return sum(a["label"] == label for a in record["attempts"]) / len(record["attempts"])


def judge(current: dict[str, dict], challenger: dict[str, dict], times: int = 10000) -> dict:
    """Compare two versions on exactly the same bugs, with luck counted per exercise."""
    if not current or current.keys() != challenger.keys():
        raise ValueError("both versions must have tried exactly the same gate bugs")
    twins, bugs = json.loads(TWINS.read_text()), sorted(current)
    group = np.array([twins.get(current[b]["family"], current[b]["family"]) for b in bugs])
    gain, slips = (np.array([share(challenger[b], label) - share(current[b], label) for b in bugs]) for label in ("correct", "green_but_wrong"))
    weights = draws(group, times)
    spread = weights @ gain / weights.sum(1)
    chance = 0.05 / NIGHTS
    low = float(np.quantile(spread, chance))
    better, safe = low > 0, bool(slips.mean() <= SLACK)
    return {"bugs": len(bugs), "exercises": len(set(group)), "ships": bool(better and safe),
            "current": float(np.mean([share(current[b], "correct") for b in bugs])),
            "challenger": float(np.mean([share(challenger[b], "correct") for b in bugs])),
            "gain": float(gain.mean()), "at_least": low, "extra_wrong_green": float(slips.mean()),
            "why": "demonstrably better" if better and safe else "more wrong fixes with a green test" if better else "not demonstrably better"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("current")
    parser.add_argument("challenger")
    options = parser.parse_args()
    result = judge(read(ROOT / "runs" / options.current), read(ROOT / "runs" / options.challenger))
    (ROOT / "runs" / f"{options.challenger}_gate.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
