"""Common training-fold k-means (Section 2.5.1).

Centroids are fitted to all eligible training-surgeon trials, including
intermediate-labelled trials, with 20 initializations and random state 42.
Training and held-out trials are then assigned to their nearest centroid
without refitting.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans

N_INIT = 20
RANDOM_STATE = 42


def fit_kmeans(Z, n_clusters: int, random_state: int = RANDOM_STATE, n_init: int = N_INIT) -> KMeans:
    return KMeans(n_clusters=n_clusters, random_state=random_state, n_init=n_init).fit(np.asarray(Z))


def nearest_centroid(model: KMeans, Z) -> np.ndarray:
    """Hard assignment to the nearest fitted centroid (ties go to the lower index)."""
    return model.predict(np.asarray(Z))


def centroid_distances(Z, centers) -> np.ndarray:
    """Euclidean distance (float64) from every row of ``Z`` to every centroid."""
    Z = np.asarray(Z, dtype=float)
    centers = np.asarray(centers, dtype=float)
    return np.linalg.norm(Z[:, None, :] - centers[None, :, :], axis=2)
