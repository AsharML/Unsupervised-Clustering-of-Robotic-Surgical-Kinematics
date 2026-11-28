"""Cross-task surgeon profiles (Section 2.5.5).

Within each repetition, held-out scores s are averaged within surgeon and task
(Eq. 12), and these task means are averaged with equal weight over the tasks
required by the evidence source (Eq. 13). A profile is missing (not zero)
when any required task has no held-out trial for that surgeon.

Evidence sources:

* ``"<XX> only"``  task-specific model of task XX (KT, NP, SU);
* ``"All tasks"``  integrated model, all three tasks required;
* ``"All - <XX>"`` integrated model's out-of-fold scores with task XX omitted.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..paths import INTEGRATED_TASK

# Order of the source tasks used throughout the original analysis.
PROFILE_TASKS = ["Needle_PassingF", "SuturingF", "Knot_TyingF"]
TASK_SHORT = {"Needle_PassingF": "NP", "SuturingF": "SU", "Knot_TyingF": "KT"}
INTEGRATED_SOURCE = "All tasks"


def evidence_sources(tasks=PROFILE_TASKS) -> dict:
    """``{source name: required tasks}`` in display order."""
    sources = {f"{TASK_SHORT[t]} only": [t] for t in tasks}
    sources[INTEGRATED_SOURCE] = list(tasks)
    for task in tasks:
        sources[f"All - {TASK_SHORT[task]}"] = [t for t in tasks if t != task]
    return sources


def surgeon_profiles(trials: pd.DataFrame, method: str, tasks=PROFILE_TASKS) -> pd.DataFrame:
    """Profiles of one method: one row per surgeon, repetition and evidence source.

    ``trials`` holds held-out rows with columns Method, Folder_Task, Trial_Task,
    Subject, Run and Score.
    """
    rows = []
    d_method = trials[trials["Method"] == method]
    for task in tasks:
        d = d_method[d_method["Folder_Task"] == task]
        if d.empty:
            continue
        means = d.groupby(["Subject", "Run"], as_index=False)["Score"].mean()
        for r in means.itertuples(index=False):
            rows.append((method, r.Subject, r.Run, f"{TASK_SHORT[task]} only", float(r.Score)))

    d_all = d_method[(d_method["Folder_Task"] == INTEGRATED_TASK) & d_method["Trial_Task"].isin(tasks)]
    if not d_all.empty:
        task_means = d_all.groupby(["Subject", "Run", "Trial_Task"], as_index=False)["Score"].mean()  # Eq. 12
        for source, required in evidence_sources(tasks).items():
            if source.endswith(" only"):
                continue
            sub = task_means[task_means["Trial_Task"].isin(required)]
            agg = sub.groupby(["Subject", "Run"], as_index=False).agg(
                Score=("Score", "mean"), N_Tasks=("Trial_Task", "nunique"))  # Eq. 13
            agg = agg[agg["N_Tasks"] == len(required)]
            for r in agg.itertuples(index=False):
                rows.append((method, r.Subject, r.Run, source, float(r.Score)))
    return pd.DataFrame(rows, columns=["Method", "Subject", "Run", "Evidence_Source", "Profile"])


def k3_surgeon_assignments(trials: pd.DataFrame, method: str) -> pd.DataFrame:
    """Secondary K = 3 surgeon assignment from the integrated model.

    The three aligned affinities are averaged within surgeon and task, then
    across the tasks available for that surgeon; the surgeon is assigned to the
    category with the largest aggregated affinity (ties go to the lower code).
    """
    cols = ["P_Novice", "P_Intermediate", "P_Expert"]
    d = trials[(trials["Method"] == method) & (trials["Folder_Task"] == INTEGRATED_TASK)]
    if d.empty:
        return pd.DataFrame(columns=["Method", "Subject", "Run", *cols, "K3_Assignment"])
    task_means = d.groupby(["Subject", "Run", "Trial_Task"], as_index=False)[cols].mean()
    out = task_means.groupby(["Subject", "Run"], as_index=False)[cols].mean()
    out["K3_Assignment"] = out[cols].values.argmax(axis=1)
    out.insert(0, "Method", method)
    return out


def k3_assignment_frequencies(assignments: pd.DataFrame) -> pd.DataFrame:
    """Share of repetitions assigning each surgeon to each K = 3 category."""
    rows = []
    for (method, subject), g in assignments.groupby(["Method", "Subject"], sort=True):
        counts = np.bincount(g["K3_Assignment"].astype(int), minlength=3).astype(float)
        freqs = counts / max(counts.sum(), 1.0)
        rows.append({"Method": method, "Subject": subject, "Novice_frequency": freqs[0],
                     "Intermediate_frequency": freqs[1], "Expert_frequency": freqs[2],
                     "Modal_Assignment": int(np.argmax(freqs)), "Certainty": float(freqs.max()),
                     "n_runs": int(g["Run"].nunique())})
    return pd.DataFrame(rows)
