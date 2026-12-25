"""Load a trained doubt meter and give the chance that attempts are truly correct."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .attempts import LAYERS, Table
from .probe import Probe, sigmoid


class Meter:
    def __init__(self, path: Path):
        with np.load(path) as saved:
            data = {name: saved[name] for name in saved.files}
        self.kind, self.layer = str(data["kind"]), LAYERS.index(int(data["layer"]))
        self.slope, self.shift = float(data["slope"]), float(data["shift"])
        self.state, self.both = (
            Probe(*(data.get(f"{part}_{field}") for field in ("mean", "scale", "directions", "weights")), float(data[f"{part}_bias"]))
            for part in ("state", "both")
        )

    def chance(self, table: Table) -> np.ndarray:
        """A red visible test means certainly wrong, so those attempts get 0 without a look inside."""
        chance, green = np.zeros(len(table.task)), table.green
        if green.any():
            seen = table.pick(green)
            inside = self.state.score(seen.states[self.kind][:, self.layer].astype(np.float64))
            score = self.both.score(np.column_stack([seen.cheap, inside]))
            chance[green] = sigmoid(score * self.slope + self.shift)
        return chance
