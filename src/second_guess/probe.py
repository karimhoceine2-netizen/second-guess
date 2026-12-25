"""The doubt meter itself: a small model trained from scratch in numpy.

It reads numbers about an attempt and gives the chance that the attempt is truly correct.
Three steps: scale every number, keep the main directions (PCA), then logistic regression.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


def fit_logistic(x: np.ndarray, y: np.ndarray, penalty: float) -> tuple[np.ndarray, float]:
    """Logistic regression with Newton's method. The penalty keeps weights small; the bias is free."""
    design = np.column_stack([x, np.ones(len(x))])
    pull = np.full(design.shape[1], penalty)
    pull[-1] = 1e-6
    weights = np.zeros(design.shape[1])

    def loss(w: np.ndarray) -> float:
        z = design @ w
        return float(np.sum(np.logaddexp(0, z) - y * z) + 0.5 * np.sum(pull * w * w))

    current = loss(weights)
    for _ in range(50):
        chance = sigmoid(design @ weights)
        slope = design.T @ (chance - y) + pull * weights
        curve = (design * (chance * (1 - chance))[:, None]).T @ design + np.diag(pull)
        step = np.linalg.solve(curve, slope)
        size = 1.0
        while loss(weights - size * step) > current and size > 1e-6:
            size /= 2
        weights = weights - size * step
        previous, current = current, loss(weights)
        if previous - current < 1e-9:
            break
    return weights[:-1], float(weights[-1])


def main_directions(z: np.ndarray, parts: int) -> tuple[np.ndarray, np.ndarray]:
    """PCA through the smaller of the two square tables: much faster with 2048 numbers per row."""
    wide = z.shape[1] > len(z)
    values, vectors = np.linalg.eigh(z @ z.T if wide else z.T @ z)
    order = np.argsort(values)[::-1][:parts]
    order = order[values[order] > 1e-10 * values.max()]
    strength = np.sqrt(values[order])
    return (z.T @ vectors[:, order] / strength if wide else vectors[:, order]), strength


@dataclass(frozen=True)
class Probe:
    """Everything is learned from the training rows only, including the scaling."""

    mean: np.ndarray
    scale: np.ndarray
    directions: np.ndarray | None
    weights: np.ndarray
    bias: float

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray, penalty: float = 1.0, parts: int | None = None) -> Probe:
        if len(set(y.tolist())) < 2:
            raise ValueError("training rows need both correct and wrong attempts")
        x = x.astype(np.float64)
        mean, scale = x.mean(0), x.std(0)
        scale = np.where(scale < 1e-6, 1.0, scale)
        z, directions = (x - mean) / scale, None
        if parts is not None and parts < z.shape[1]:
            axes, strength = main_directions(z, parts)
            # One shared size for all directions, so weak (noisy) ones stay weak.
            directions = axes / (strength[0] / np.sqrt(len(z)))
            z = z @ directions
        return cls(mean, scale, directions, *fit_logistic(z, y.astype(np.float64), penalty))

    def score(self, x: np.ndarray) -> np.ndarray:
        """Log-odds: above zero means more likely correct than not."""
        z = (x - self.mean) / self.scale
        if self.directions is not None:
            z = z @ self.directions
        return z @ self.weights + self.bias
