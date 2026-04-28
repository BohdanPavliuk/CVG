"""K-means with silhouette-based K selection."""

from __future__ import annotations

import logging

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

logger = logging.getLogger(__name__)


def fit_kmeans_with_silhouette(
    X_scaled: np.ndarray,
    k_range: range,
    random_state: int,
    silhouette_sample_size: int | None = None,
) -> dict:
    """Fit KMeans for each k in k_range and pick the K with max silhouette.

    Parameters
    ----------
    silhouette_sample_size :
        If set, silhouette is computed on a random subsample of this size
        rather than the full X_scaled. This is essential for n > ~20k where
        the O(n^2) pairwise distance matrix dominates runtime. The argmax
        over k is a consistent estimator of the full-data argmax, so this
        does not change which k gets chosen in practice.
    """
    n = len(X_scaled)
    effective_size = (
        min(silhouette_sample_size, n)
        if silhouette_sample_size is not None
        else n
    )

    silhouette_scores: dict[int, float] = {}
    models: dict[int, KMeans] = {}
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = km.fit_predict(X_scaled)
        score = float(silhouette_score(
            X_scaled, labels,
            sample_size=effective_size if effective_size < n else None,
            random_state=random_state,
        ))
        silhouette_scores[k] = score
        models[k] = km
        logger.info("KMeans k=%d silhouette=%.4f (n=%d, sil_n=%d)",
                    k, score, n, effective_size)
    best_k = max(silhouette_scores, key=silhouette_scores.get)
    best_model = models[best_k]
    labels = best_model.labels_.astype(int)
    logger.info("Best K by silhouette: %d (score=%.4f)",
                best_k, silhouette_scores[best_k])
    return {
        "best_k": int(best_k),
        "best_model": best_model,
        "silhouette_scores": silhouette_scores,
        "labels": labels,
    }
