"""Empirical probability-integral transform (PIT) and its inverse."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def empirical_pit(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map x -> u in (0,1) via ranks/(n+1); return u and sorted copy of x."""
    x = np.asarray(x, dtype=float).ravel()
    n = x.size
    u = rankdata(x, method="average") / (n + 1)
    x_sorted = np.sort(x)
    return u, x_sorted


def inverse_empirical_pit(u: np.ndarray, x_sorted: np.ndarray,
                          method: str = "linear") -> np.ndarray:
    """Invert the empirical PIT by quantile lookup against x_sorted."""
    u = np.asarray(u, dtype=float)
    x_sorted = np.asarray(x_sorted, dtype=float)
    return np.quantile(x_sorted, u, method=method)
