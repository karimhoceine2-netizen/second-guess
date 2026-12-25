"""Honest measuring: how good is a score, and how sure are we about that?

AUC is the chance that a correct attempt gets a higher score than a wrong one. 0.5 is guessing.
"""

from __future__ import annotations

import numpy as np


def pair_wins(score: np.ndarray, correct: np.ndarray, block: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compare every correct attempt with every wrong one that lies in the same block.

    Returns wins (1, 0.5 for a tie, 0) and which pairs count, as tables of correct x wrong.
    """
    good, bad = np.flatnonzero(correct), np.flatnonzero(~correct)
    gap = score[good][:, None] - score[bad][None, :]
    counts = (block[good][:, None] == block[bad][None, :]).astype(np.float64)
    return ((gap > 0) + 0.5 * (gap == 0)) * counts, counts


def auc(score: np.ndarray, correct: np.ndarray, block: np.ndarray | None = None) -> float:
    block = np.zeros(len(score)) if block is None else block
    wins, counts = pair_wins(score, correct, block)
    return float(wins.sum() / counts.sum()) if counts.sum() else float("nan")


def draws(group: np.ndarray, times: int, seed: int = 0) -> np.ndarray:
    """Bootstrap by exercise: attempts at the same exercise are not independent evidence."""
    names, where = np.unique(group, return_inverse=True)
    rng = np.random.default_rng(seed)
    return rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=times)[:, where].astype(np.float64)


def auc_draws(score: np.ndarray, correct: np.ndarray, block: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """The AUC for every bootstrap draw. The same draws allow a paired comparison of two scores."""
    wins, counts = pair_wins(score, correct, block)
    good, bad = weights[:, correct], weights[:, ~correct]
    top = np.einsum("ti,ij,tj->t", good, wins, bad, optimize=True)
    total = np.einsum("ti,ij,tj->t", good, counts, bad, optimize=True)
    return np.divide(top, total, out=np.full(len(top), np.nan), where=total > 0)


def margin(values: np.ndarray) -> list[float]:
    values = values[np.isfinite(values)]
    return [float(v) for v in np.percentile(values, [2.5, 97.5])] if len(values) else [float("nan")] * 2


def fold_margin(gains: list[float], folds: int) -> list[float]:
    """Margin over folds that also counts how much a retrained meter differs (Nadeau and Bengio, 2003).

    Folds share training rows, so the plain formula is far too sure of itself. The extra
    1 / (folds - 1), test size over training size, repairs that. 2.145 belongs to 14 degrees of freedom.
    """
    values = np.array(gains)[np.isfinite(gains)]
    if len(values) < 3:
        return [float("nan")] * 2
    reach = 2.145 * values.std(ddof=1) * np.sqrt(1 / len(values) + 1 / (folds - 1))
    return [float(values.mean() - reach), float(values.mean() + reach)]


def calibration_error(chance: np.ndarray, correct: np.ndarray, bins: int = 8) -> float:
    """Average gap between the promised chance and what really happened, in equally full bins."""
    order = np.argsort(chance, kind="stable")
    parts = [p for p in np.array_split(order, bins) if len(p)]
    return float(sum(len(p) * abs(chance[p].mean() - correct[p].mean()) for p in parts) / len(chance))
