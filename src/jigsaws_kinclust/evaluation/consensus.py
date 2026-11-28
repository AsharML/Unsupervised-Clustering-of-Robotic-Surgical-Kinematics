"""Consensus and assignment stability across repetitions (Section 2.5.6).

A surgeon is expert-aligned in a repetition when its K = 2 profile is >= 0.5.
Stability (Eq. 14) is one minus the binary entropy of the assignment
proportions divided by ln 2: 1.000, 0.278 and 0.029 for 5/5, 4/5 and 3/5
agreeing repetitions. Consensus matrices (Eq. 15) give the share of
repetitions in which two trials received the same aligned assignment.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import entropy

from .affinity import THRESHOLD


def safe_mode(values):
    """Most frequent value (smallest on ties); NaN when empty."""
    s = pd.Series(list(values)).dropna()
    if s.empty:
        return np.nan
    return s.mode().iloc[0]


def stability(assignments, n_groups: int = 2) -> float:
    """Eq. (14) for binary assignments coded 0 / 2 (novice- / expert-aligned)."""
    vals = pd.Series(assignments).dropna().astype(int).values
    if len(vals) < 2:
        return np.nan
    if n_groups == 2:
        vals = np.where(vals == 2, 1, 0)
    counts = np.bincount(vals, minlength=n_groups).astype(float)
    probs = counts / np.clip(counts.sum(), 1e-12, None)
    return float(1.0 - entropy(probs, base=np.e) / np.log(n_groups))


def surgeon_stability(profiles: pd.DataFrame) -> pd.DataFrame:
    """Modal assignment, stability and mean profile per method, surgeon and evidence source."""
    rows = []
    if profiles.empty:
        return pd.DataFrame(rows)
    p = profiles.copy()
    p["Assignment"] = np.where(p["Profile"] >= THRESHOLD, 2, 0)
    for (method, subject, source), g in p.groupby(["Method", "Subject", "Evidence_Source"], sort=True):
        modal = safe_mode(g["Assignment"].values)
        rows.append({"Method": method, "Subject": subject, "Evidence_Source": source,
                     "Stability": stability(g["Assignment"].values),
                     "Modal_Assignment": int(modal) if not pd.isna(modal) else np.nan,
                     "Mean_Profile": g["Profile"].mean(), "n_runs": g["Run"].nunique()})
    return pd.DataFrame(rows)


def consensus_matrix(trials: pd.DataFrame, assign_col: str):
    """Eq. (15) over repetitions; returns ``(matrix, n_valid_repetitions)``.

    A repetition that does not cover every trial is left out.
    """
    unique_trials = sorted(trials["Trial_ID"].unique())
    runs = sorted(trials["Run"].unique())
    if len(unique_trials) < 2 or len(runs) < 2:
        return pd.DataFrame(), 0
    mat = np.zeros((len(unique_trials), len(unique_trials)), dtype=float)
    valid = 0
    for run in runs:
        per_trial = trials[trials["Run"] == run].groupby("Trial_ID")[assign_col].agg(safe_mode)
        if len(per_trial) != len(unique_trials):
            continue
        a = np.array([per_trial.loc[t] for t in unique_trials])
        mat += (a[:, None] == a[None, :]).astype(float)
        valid += 1
    if valid == 0:
        return pd.DataFrame(), 0
    mat /= valid
    return pd.DataFrame(mat, index=unique_trials, columns=unique_trials), valid


def modal_trial_assignment(trials: pd.DataFrame, assign_col: str) -> pd.Series:
    """Modal assignment of every trial over repetitions, each repetition weighted equally."""
    per_run = trials.groupby(["Trial_ID", "Run"])[assign_col].agg(safe_mode).dropna()
    return per_run.groupby(level="Trial_ID").agg(safe_mode)


def consensus_order(mat: pd.DataFrame) -> list:
    """Average-linkage (optimal leaf order) ordering of a consensus matrix; display only."""
    if mat.empty or len(mat) < 2:
        return list(mat.index)
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform

    values = np.nan_to_num(np.asarray(mat.values, dtype=float), nan=0.0, posinf=1.0, neginf=0.0)
    values = np.clip((values + values.T) / 2.0, 0.0, 1.0)
    distance = 1.0 - values
    np.fill_diagonal(distance, 0.0)
    condensed = squareform(distance, checks=False)
    if not np.any(condensed > 0):
        return list(mat.index)
    leaves = leaves_list(linkage(condensed, method="average", optimal_ordering=True))
    return list(mat.index[np.asarray(leaves, dtype=int)])


def shared_trial_order(mat_k2: pd.DataFrame, modal_k2: pd.Series) -> list:
    """Display order shared by the K = 2 and K = 3 matrices.

    Trials are grouped by their modal K = 2 assignment and ordered by
    :func:`consensus_order` within each group.
    """
    if mat_k2.empty:
        return []
    labels = modal_k2.reindex(mat_k2.index)
    order = []
    for label in sorted(labels.dropna().unique()):
        members = list(labels.index[labels == label])
        if members:
            order.extend(consensus_order(mat_k2.loc[members, members]))
    remaining = [t for t in mat_k2.index if t not in set(order)]
    if remaining:
        order.extend(consensus_order(mat_k2.loc[remaining, remaining]))
    return order
