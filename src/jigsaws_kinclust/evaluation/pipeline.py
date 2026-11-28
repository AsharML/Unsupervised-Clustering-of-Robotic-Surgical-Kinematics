"""End-to-end evaluation of every method and task (Section 2.5), written as tidy CSV tables.

Output files in ``out_dir``:

``trial_assignments.csv``
    one row per held-out trial, method, task folder and repetition: K = 2
    raw cluster, aligned assignment (0 novice / 2 expert) and score s; K = 3
    raw cluster, aligned assignment (0/1/2) and aligned affinities.
``run_metrics.csv`` / ``metrics_summary.csv``
    K = 2 and K = 3 ARI, NMI and balanced accuracy per repetition, and their
    mean and sample SD.
``surgeon_profiles.csv`` / ``surgeon_stability.csv``
    K = 2 profiles per surgeon, repetition and evidence source; modal
    assignment, stability (Eq. 14) and mean profile.
``k3_surgeon_assignments.csv`` / ``k3_surgeon_frequencies.csv``
    secondary K = 3 surgeon assignments from the integrated model.
``subject_labels.csv``
    external experience category of every surgeon.
``consensus/<method>_K2.csv``, ``consensus/<method>_K3.csv``, ``consensus/<method>_order.csv``
    consensus matrices (Eq. 15) of the integrated model and the shared
    display order with per-trial modal assignments, category and task.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..metadata import load_task_metadata
from ..paths import ALL_TASKS, INTEGRATED_TASK
from . import metrics as metrics_mod
from .affinity import class_affinities, inverse_distance_affinities, k2_expert_scores
from .alignment import align_k2, align_k3, apply_mapping
from .clustering import fit_kmeans, nearest_centroid
from .consensus import (consensus_matrix, modal_trial_assignment, safe_mode,
                        shared_trial_order, surgeon_stability)
from .io import EXCLUDED_TRIAL_IDS, SKILL_NAMES, load_folds
from .profiles import k3_assignment_frequencies, k3_surgeon_assignments, surgeon_profiles

TRIAL_COLUMNS = ["Method", "Folder", "Folder_Task", "Run", "Fold", "Trial_ID", "Source_Trial_ID",
                 "Subject", "Trial_Task", "True_Skill", "True_Skill_Name",
                 "K2_Raw_Cluster", "K2_Assignment", "Score",
                 "K3_Raw_Cluster", "K3_Assignment", "P_Novice", "P_Intermediate", "P_Expert", "Source_File"]


def evaluate_fold(fold) -> pd.DataFrame:
    """Fit K = 2 and K = 3 on the training fold, align, and score the held-out trials."""
    Ztr, Zte = fold.Z_train, fold.Z_test
    ytr = fold.meta_train["Skill"].to_numpy(dtype=int)
    if len(Ztr) < 3 or len(np.unique(ytr)) < 2 or len(Zte) == 0:
        return pd.DataFrame(columns=TRIAL_COLUMNS)
    n = len(Zte)

    # K = 2, fitted directly to all training trials; aligned on novice/expert only.
    k2_raw = np.full(n, -1)
    k2_assign = np.full(n, -1)
    score = np.full(n, np.nan)
    ne = np.isin(ytr, [0, 2])
    if ne.sum() >= 2 and set(np.unique(ytr[ne])) == {0, 2}:
        km2 = fit_kmeans(Ztr, 2)
        mapping2 = align_k2(ytr[ne], nearest_centroid(km2, np.asarray(Ztr)[ne]))
        k2_raw = nearest_centroid(km2, Zte)
        k2_assign = apply_mapping(k2_raw, mapping2)
        score = k2_expert_scores(Zte, km2.cluster_centers_, mapping2)

    # K = 3, fitted to the same training trials; aligned on all three categories.
    km3 = fit_kmeans(Ztr, 3)
    mapping3 = align_k3(ytr, nearest_centroid(km3, Ztr))
    k3_raw = nearest_centroid(km3, Zte)
    k3_assign = apply_mapping(k3_raw, mapping3)
    p3 = class_affinities(inverse_distance_affinities(Zte, km3.cluster_centers_), mapping3)

    out = fold.meta_test.rename(columns={"Skill": "True_Skill"}).copy()
    out["True_Skill_Name"] = out["True_Skill"].map(SKILL_NAMES)
    out["Run"], out["Fold"], out["Source_File"] = fold.run, fold.fold, fold.source
    out["K2_Raw_Cluster"], out["K2_Assignment"], out["Score"] = k2_raw.astype(int), k2_assign.astype(int), score
    out["K3_Raw_Cluster"], out["K3_Assignment"] = k3_raw.astype(int), k3_assign.astype(int)
    out["P_Novice"], out["P_Intermediate"], out["P_Expert"] = p3[:, 0], p3[:, 1], p3[:, 2]
    return out


def evaluate_methods(paths, methods: dict, tasks=ALL_TASKS, verbose: bool = True) -> pd.DataFrame:
    """Held-out trial table for every method (``{display name: folder}``) and task."""
    frames = []
    for task in tasks:
        metadata = None
        for name, folder in methods.items():
            method_dir = paths.method_dir(task, folder)
            if not method_dir.is_dir():
                if verbose:
                    print(f"[missing] {task}/{folder} ({name})")
                continue
            if metadata is None:
                metadata = load_task_metadata(paths.metadata, task)
            n_files = 0
            for fold in load_folds(method_dir, task, metadata):
                rows = evaluate_fold(fold)
                rows.insert(0, "Method", name)
                rows.insert(1, "Folder", folder)
                rows.insert(2, "Folder_Task", task)
                frames.append(rows)
                n_files += 1
            if verbose:
                print(f"[done] {task} | {name} ({folder}): {n_files} fold files")
    if not frames:
        return pd.DataFrame(columns=TRIAL_COLUMNS)
    return pd.concat(frames, ignore_index=True)[TRIAL_COLUMNS]


def exclude_trials(trials: pd.DataFrame, excluded=EXCLUDED_TRIAL_IDS) -> pd.DataFrame:
    """Drop excluded trials after clustering (they still shaped the training-fold centroids)."""
    return trials[~trials["Trial_ID"].astype(str).isin(list(excluded))].reset_index(drop=True)


def subject_labels(trials: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for subject, g in trials.groupby("Subject"):
        skill = int(safe_mode(g["True_Skill"].values))
        rows.append({"Subject": subject, "External_Skill": skill, "External_Skill_Name": SKILL_NAMES[skill]})
    return pd.DataFrame(rows)


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")


def summarize_trials(trials: pd.DataFrame, out_dir=None) -> dict:
    """All tables of Section 2.5 from the held-out trial table (after exclusion)."""
    run_table = metrics_mod.run_metrics(trials)
    tables = {"run_metrics": run_table, "metrics_summary": metrics_mod.summarize(run_table)}

    methods = list(dict.fromkeys(trials["Method"]))
    profiles = [surgeon_profiles(trials, m) for m in methods]
    profiles = pd.concat([p for p in profiles if not p.empty], ignore_index=True) if any(
        not p.empty for p in profiles) else pd.DataFrame(columns=["Method", "Subject", "Run", "Evidence_Source", "Profile"])
    labels = subject_labels(trials)
    stab = surgeon_stability(profiles)
    if not stab.empty:
        stab = stab.merge(labels, on="Subject", how="left")
    tables.update(surgeon_profiles=profiles, surgeon_stability=stab, subject_labels=labels)

    k3 = [k3_surgeon_assignments(trials, m) for m in methods]
    k3 = pd.concat([k for k in k3 if not k.empty], ignore_index=True) if any(not k.empty for k in k3) else pd.DataFrame()
    tables["k3_surgeon_assignments"] = k3
    tables["k3_surgeon_frequencies"] = k3_assignment_frequencies(k3) if not k3.empty else pd.DataFrame()

    consensus = {}
    for method in methods:
        d = trials[(trials["Method"] == method) & (trials["Folder_Task"] == INTEGRATED_TASK)]
        if d.empty:
            continue
        mat2, n2 = consensus_matrix(d, "K2_Assignment")
        mat3, n3 = consensus_matrix(d, "K3_Assignment")
        if mat2.empty:
            continue
        modal2 = modal_trial_assignment(d, "K2_Assignment")
        modal3 = modal_trial_assignment(d, "K3_Assignment")
        order = shared_trial_order(mat2, modal2)
        info = d.groupby("Trial_ID", sort=False).agg(
            Subject=("Subject", "first"), Trial_Task=("Trial_Task", "first"),
            Experience=("True_Skill_Name", lambda v: safe_mode(v.values)))
        order_table = pd.DataFrame({"Trial_ID": order, "Position": range(len(order))})
        order_table = order_table.join(info, on="Trial_ID")
        order_table["Modal_K2"] = order_table["Trial_ID"].map(modal2)
        order_table["Modal_K3"] = order_table["Trial_ID"].map(modal3)
        order_table["Runs_K2"], order_table["Runs_K3"] = n2, n3
        consensus[method] = {"K2": mat2.loc[order, order],
                             "K3": mat3.loc[order, order] if not mat3.empty else mat3,
                             "order": order_table}
    tables["consensus"] = consensus

    if out_dir is not None:
        write_tables(tables, out_dir)
    return tables


def write_tables(tables: dict, out_dir) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if name == "consensus":
            cdir = out_dir / "consensus"
            cdir.mkdir(exist_ok=True)
            for method, parts in table.items():
                slug = _slug(method)
                parts["K2"].to_csv(cdir / f"{slug}_K2.csv")
                if not parts["K3"].empty:
                    parts["K3"].to_csv(cdir / f"{slug}_K3.csv")
                parts["order"].to_csv(cdir / f"{slug}_order.csv", index=False)
        else:
            table.to_csv(out_dir / f"{name}.csv", index=False)


def run_evaluation(paths, methods: dict, out_dir, tasks=ALL_TASKS, excluded=EXCLUDED_TRIAL_IDS,
                   verbose: bool = True) -> dict:
    """Evaluate ``methods`` on ``tasks`` and write every table to ``out_dir``."""
    trials = evaluate_methods(paths, methods, tasks=tasks, verbose=verbose)
    trials = exclude_trials(trials, excluded)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trials.to_csv(out_dir / "trial_assignments.csv", index=False)
    tables = summarize_trials(trials, out_dir)
    tables["trial_assignments"] = trials
    return tables
