"""Divide the exercises over five groups that never overlap."""

import hashlib
import json
from functools import cache
from pathlib import Path

SPLITS = {
    "agent_train": 0.30,  # the agent learns from these
    "meter_train": 0.25,  # the doubt meter learns from these
    "meter_calibration": 0.10,  # makes "80% sure" really mean 80%
    "gate": 0.15,  # compares a new version with the current one
    "final": 0.20,  # the final exam, opened once
}


@cache
def _twins() -> dict[str, str]:
    return json.loads(Path(__file__).with_name("twins.json").read_text())


def assign_split(family: str) -> str:
    """Give an exercise its group. The same name always gets the same answer.

    Python's own hash() is a trap here: it changes for text every time Python starts.
    SHA-256 never changes, so it works as a fixed lottery number between 0 and 1.
    Twins use the number of the first of their group, so they always stay together.
    """
    name = _twins().get(family, family)
    ticket = int(hashlib.sha256(name.encode()).hexdigest(), 16) / 2**256
    for split, share in SPLITS.items():
        if ticket < share:
            return split
        ticket -= share
    return "final"  # Only reached through rounding at the very end.
