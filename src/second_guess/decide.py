"""What the agent does with its doubt: accept a fix, pick a better attempt, or ask a human.

For each bug the agent has a few attempts. It drops the red ones, takes the attempt it trusts most,
and hands the least trusted bugs to a human. The question is how many wrong fixes still slip through.
Bugs without any green attempt always go to a human, for every method, so they are left out here.
"""

from __future__ import annotations

import numpy as np

from .attempts import CHEAP, Table

HUMAN = (0.0, 0.1, 0.2, 0.3, 0.5)
MAIN = 0.2  # The share used for the headline, fixed before any result was seen.


def pick_best(task: np.ndarray, trust: np.ndarray) -> np.ndarray:
    """The row of the most trusted attempt for every bug. The earliest attempt wins a tie."""
    names, where = np.unique(task, return_inverse=True)
    return np.array([(rows := np.flatnonzero(where == t))[np.argmax(trust[rows])] for t in range(len(names))])


def slipped_through(wrong: np.ndarray, trust: np.ndarray, human: float, weight: np.ndarray) -> float:
    """Share of wrong fixes among accepted ones when the least trusted share goes to a human.

    Bugs with equal trust are treated alike, so a method cannot win by the order of the file.
    """
    keep = (1 - human) * weight.sum()
    if keep <= 0:
        return float("nan")
    accepted = bad = 0.0
    for level in np.unique(trust)[::-1]:
        same = trust == level
        mass = weight[same].sum()
        part = min(1.0, (keep - accepted) / mass) if mass else 0.0
        accepted += part * mass
        bad += part * (weight[same] * wrong[same]).sum()
        if accepted >= keep - 1e-9:
            break
    return float(bad / accepted)


def decide(table: Table, chances: dict[str, np.ndarray], weights: np.ndarray) -> dict:
    """Compare ways to choose. `table` holds green attempts only; `weights` are bootstrap draws per row."""
    agreement = table.cheap[:, CHEAP.index("agreement")]
    trusts = {"first green": np.zeros(len(table.task)), "most common": agreement} | chances
    picked = {name: pick_best(table.task, trust) for name, trust in trusts.items()}

    def slip(name: str, human: float, weight: np.ndarray) -> float:
        rows = picked[name]
        return slipped_through(~table.correct[rows], trusts[name][rows], human, weight[rows])

    even = np.ones(len(table.task))
    gains = np.array([slip("cheap", MAIN, w) - slip("cheap + states", MAIN, w) for w in weights[:1000]])
    return {
        "bugs": len(set(table.task.tolist())),
        "table": {str(h): {name: slip(name, h, even) for name in trusts} for h in HUMAN},
        "gain": slip("cheap", MAIN, even) - slip("cheap + states", MAIN, even),
        "gain_margin": [float(v) for v in np.nanpercentile(gains, [2.5, 97.5])],
    }
