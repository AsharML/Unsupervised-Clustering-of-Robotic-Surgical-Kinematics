"""Agreement between aligned clusters and experience categories (Section 2.5.4).

Within each repetition the aligned out-of-fold assignments of all folds are
pooled and each metric is computed once. K = 2 metrics use held-out novice and
expert trials only; K = 3 metrics use all three categories. Results are
summarized as mean and sample SD over repetitions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score, normalized_mutual_info_score

METRICS = ("K2_ARI", "K2_NMI", "K2_BACC", "K3_ARI", "K3_NMI", "K3_BACC")


def k2_agreement(true, pred) -> tuple:
    """ARI, NMI and balanced accuracy for novice (0) / expert (2) trials."""
    true = np.asarray(true, dtype=int)
    pred = np.asarray(pred, dtype=int)
    keep = np.isin(true, [0, 2]) & np.isin(pred, [0, 2])
    true, pred = true[keep], pred[keep]
    if len(true) <= 1 or len(np.unique(true)) != 2:
        return np.nan, np.nan, np.nan
    bacc = float(np.mean([np.mean(pred[true == c] == c) for c in (0, 2)]))
    return adjusted_rand_score(true, pred), normalized_mutual_info_score(true, pred), bacc


def k3_agreement(true, pred) -> tuple:
    """ARI, NMI and balanced accuracy over the three categories."""
    true = np.asarray(true, dtype=int)
    pred = np.asarray(pred, dtype=int)
    keep = np.isin(pred, [0, 1, 2])
    if len(true) <= 2 or len(np.unique(true)) < 2:
        return np.nan, np.nan, np.nan
    true, pred = true[keep], pred[keep]
    if len(true) <= 2 or len(np.unique(true)) < 2:
        return np.nan, np.nan, np.nan
    return (adjusted_rand_score(true, pred), normalized_mutual_info_score(true, pred),
            balanced_accuracy_score(true, pred))


def run_metrics(trials: pd.DataFrame) -> pd.DataFrame:
    """One row of K = 2 and K = 3 metrics per method, task and repetition.

    ``trials`` holds held-out rows with columns Method, Folder_Task, Run, Fold,
    Trial_ID, True_Skill, K2_Assignment and K3_Assignment.
    """
    rows = []
    for (method, task, run), group in trials.groupby(["Method", "Folder_Task", "Run"], sort=True):
        group = group.sort_values(["Trial_ID", "Fold"]).drop_duplicates(["Trial_ID"], keep="last")
        k2 = k2_agreement(group["True_Skill"], group["K2_Assignment"])
        k3 = k3_agreement(group["True_Skill"], group["K3_Assignment"])
        rows.append({"Method": method, "Folder_Task": task, "Run": run,
                     **dict(zip(METRICS, (*k2, *k3)))})
    return pd.DataFrame(rows, columns=["Method", "Folder_Task", "Run", *METRICS])


def summarize(run_table: pd.DataFrame) -> pd.DataFrame:
    """Mean and sample SD (ddof = 1) over repetitions; NaN repetitions are skipped."""
    rows = []
    for (method, task), group in run_table.groupby(["Method", "Folder_Task"], sort=True):
        row = {"Method": method, "Folder_Task": task, "n_runs": int(group["Run"].nunique())}
        for metric in METRICS:
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_sd"] = group[metric].std()
        rows.append(row)
    return pd.DataFrame(rows)
