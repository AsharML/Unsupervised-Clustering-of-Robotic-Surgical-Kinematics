"""Training-fold cluster-to-category alignment with the Hungarian algorithm (Section 2.5.2).

Experience categories are coded 0 = novice, 1 = intermediate, 2 = expert.
The mapping maximizes the number of training trials whose cluster matches
their category and is fixed before held-out trials receive a meaning.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

NOVICE, INTERMEDIATE, EXPERT = 0, 1, 2


def align_k2(y_train, clusters_train) -> dict:
    """Map the two K = 2 clusters to novice (0) and expert (2).

    Only novice and expert training trials enter the contingency table;
    intermediate trials are ignored here.
    """
    y_train = np.asarray(y_train, dtype=int)
    clusters_train = np.asarray(clusters_train, dtype=int)
    categories = np.array([NOVICE, EXPERT])
    contingency = np.zeros((2, 2), dtype=int)
    for cluster, category in zip(clusters_train, y_train):
        if 0 <= cluster < 2 and category in (NOVICE, EXPERT):
            contingency[cluster, int(category == EXPERT)] += 1
    rows, cols = linear_sum_assignment(-contingency)
    return {int(r): int(categories[c]) for r, c in zip(rows, cols)}


def align_k3(y_train, clusters_train) -> dict:
    """One-to-one map of the three K = 3 clusters to the three categories."""
    y_train = np.asarray(y_train, dtype=int)
    clusters_train = np.asarray(clusters_train, dtype=int)
    contingency = np.zeros((3, 3), dtype=int)
    for cluster, category in zip(clusters_train, y_train):
        if 0 <= cluster < 3 and 0 <= category < 3:
            contingency[cluster, category] += 1
    rows, cols = linear_sum_assignment(-contingency)
    return {int(r): int(c) for r, c in zip(rows, cols)}


def apply_mapping(clusters, mapping: dict) -> np.ndarray:
    return np.array([mapping.get(int(c), -1) for c in clusters], dtype=int)
