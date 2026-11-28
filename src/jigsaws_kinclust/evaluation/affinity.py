"""Centroid-distance evidence (Section 2.5.3).

Eq. (11): a_ik = (1 / d_ik) / sum_j (1 / d_ij), with d_ik the Euclidean
distance from trial i to centroid k. A trial lying exactly on a centroid gets
affinity one for it (shared equally if it lies on several). For K = 2 the
novice-expert centroid-proximity score is the expert-aligned affinity,
s = d_novice / (d_novice + d_expert); s >= 0.5 is expert-aligned.
"""

from __future__ import annotations

import numpy as np

from .clustering import centroid_distances

EPS = 1e-12
THRESHOLD = 0.5


def inverse_distance_affinities(Z, centers, eps: float = EPS) -> np.ndarray:
    """Normalized inverse-distance affinities (Eq. 11); rows sum to one."""
    distances = centroid_distances(Z, centers)
    on_centroid = distances <= float(eps)
    weights = 1.0 / np.clip(distances, float(eps), None)
    rows = on_centroid.any(axis=1)
    if np.any(rows):
        weights[rows] = on_centroid[rows].astype(float)
    return weights / np.clip(weights.sum(axis=1, keepdims=True), float(eps), None)


def expert_score(d_novice, d_expert, eps: float = EPS) -> np.ndarray:
    """s = d_novice / (d_novice + d_expert): 0 on the novice-, 1 on the expert-aligned centroid.

    Equal to the expert-aligned affinity of Eq. (11) for K = 2; 0.5 when both
    distances are zero.
    """
    d_novice = np.asarray(d_novice, dtype=float)
    d_expert = np.asarray(d_expert, dtype=float)
    total = d_novice + d_expert
    score = np.divide(d_novice, total, out=np.full_like(d_novice, 0.5, dtype=float), where=total > eps)
    return np.clip(score, 0.0, 1.0)


def k2_expert_scores(Z, centers, mapping: dict) -> np.ndarray:
    """Score s of every row of ``Z`` for an aligned K = 2 solution (``mapping`` cluster -> 0/2)."""
    novice = [c for c, v in mapping.items() if v == 0]
    expert = [c for c, v in mapping.items() if v == 2]
    if not (novice and expert):
        return np.full(len(Z), np.nan)
    distances = centroid_distances(Z, centers)
    return expert_score(distances[:, novice[0]], distances[:, expert[0]])


def class_affinities(affinities, mapping: dict, n_classes: int = 3) -> np.ndarray:
    """Reorder K = 3 affinities into novice / intermediate / expert columns."""
    affinities = np.asarray(affinities, dtype=float)
    out = np.zeros((len(affinities), n_classes), dtype=float)
    for cluster, category in mapping.items():
        if 0 <= cluster < affinities.shape[1] and 0 <= category < n_classes:
            out[:, category] += affinities[:, cluster]
    totals = out.sum(axis=1, keepdims=True)
    valid = totals[:, 0] > EPS
    if np.any(valid):
        out[valid] = out[valid] / totals[valid]
    return out
