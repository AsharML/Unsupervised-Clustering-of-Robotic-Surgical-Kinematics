"""Shared pieces of the comparators: projections, whole-trial loading, LOUO output.

Section 2.4 (comparators) and 2.5.1 (LOUO folds = sorted unique surgeons).
"""

from __future__ import annotations

import json
import math
import os
import pickle
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from ..paths import TASKS, base_task_name
from ..windowing import FRAME_RATE_HZ, INTEGRATED_TRIAL_OFFSETS, has_transcription

LATENT_DIM = 32  # matches the neural window embedding (Section 2.4.1)
UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST = 0.1
UMAP_METRIC = "euclidean"
NON_FEATURE_COLUMNS = ["Timestamp", "par", "label", "trial", "Trial"]


# --------------------------------------------------------------------------- projections

def make_pca(n_components: int, seed: int) -> PCA:
    return PCA(n_components=n_components, random_state=seed)


def make_umap(n_components: int, seed: int, n_neighbors: int = UMAP_N_NEIGHBORS):
    """UMAP with every setting of Section 2.4.1 given explicitly."""
    import umap  # imported lazily: slow to import and only needed here
    return umap.UMAP(n_components=n_components, n_neighbors=n_neighbors, min_dist=UMAP_MIN_DIST,
                     metric=UMAP_METRIC, random_state=seed)


def pca_components(n_train: int, n_features: int, target: int = LATENT_DIM) -> int:
    """PCA returns at most ``n_train - 1`` components (Section 2.4.2)."""
    return min(target, n_train - 1, n_features)


def umap_components(n_train: int, n_features: int, target: int = LATENT_DIM) -> int:
    """UMAP capped at two fewer than the training-trial count, minimum two (Section 2.4.2)."""
    return max(2, min(target, n_train - 2, n_features))


def custom_umap_neighbours(n_train: int) -> int:
    """``ceil(sqrt(N_train))`` clipped to ``[2, N_train - 1]`` (Stat UMAP custom neighbours)."""
    return max(2, min(int(n_train) - 1, int(math.ceil(math.sqrt(n_train)))))


# --------------------------------------------------------------------------- whole-trial data

@dataclass
class TrialTable:
    """One complete (unwindowed) trial: kinematic channels plus identifiers."""
    person: str
    trial: int          # integrated-set trial number for ConcatF (offsets 0/5/10)
    task: str           # source task, e.g. "SuturingF"
    features: pd.DataFrame

    @property
    def duration_seconds(self) -> float:
        return len(self.features) / FRAME_RATE_HZ


def load_trial_tables(paths, task: str) -> list[TrialTable]:
    """All transcribed trials of ``task`` (all three tasks for ``ConcatF``), sorted by surgeon and trial.

    Trials without a usable JIGSAWS transcription are dropped, as in the
    windowing (Section 2.1).
    """
    sources = TASKS if task.startswith("Concat") else (task,)
    tables = []
    for source in sources:
        offset = INTEGRATED_TRIAL_OFFSETS[source] if task.startswith("Concat") else 0
        transcription_dir = str(paths.transcription_dir(source))
        with open(paths.kinematics / f"{source}.pkl", "rb") as handle:
            trial_frames = pickle.load(handle)
        for frame in trial_frames:
            groups = frame.groupby("Trial") if "Trial" in frame.columns else [("0", frame)]
            for trial_id, trial_df in groups:
                person = str(trial_df["par"].iloc[0])
                features = trial_df.drop(columns=NON_FEATURE_COLUMNS, errors="ignore")
                if not has_transcription(transcription_dir, base_task_name(source), person,
                                          trial_id, len(features)):
                    continue
                tables.append(TrialTable(person, int(float(trial_id)) + offset, source,
                                         features.reset_index(drop=True)))
    if not tables:
        raise FileNotFoundError(f"No transcribed trials found for {task}")
    tables.sort(key=lambda t: (t.person, t.trial))
    keys = [(t.person, t.trial) for t in tables]
    if len(set(keys)) != len(keys):
        raise ValueError(f"Duplicate (surgeon, trial) identifiers in {task}")
    return tables


def grs_totals(tables, metadata) -> np.ndarray:
    """GRS total per trial (NaN when missing); stored for evaluation only."""
    if metadata is None:
        return np.full(len(tables), np.nan)
    lookup = {(str(r["Participant"]).strip().lower(), int(r["Trail"])): float(r["osat"])
              for _, r in metadata.iterrows()}
    return np.array([lookup.get((t.person.strip().lower(), t.trial), np.nan) for t in tables])


# --------------------------------------------------------------------------- LOUO output

def save_fold(out_dir, run_index, train, test, repetition, seed, fold_index, held_out):
    """Write one fold in the ``training.py`` npz format.

    ``train`` / ``test`` are ``(feats, osats, persons, trials)`` tuples.
    """
    os.makedirs(out_dir, exist_ok=True)
    np.savez(
        os.path.join(out_dir, f"clustering_outputs_run{run_index}.npz"),
        post_train_feats=np.asarray(train[0]), train_osats=np.asarray(train[1], dtype=float),
        train_persons=np.asarray(train[2]), train_trials=np.asarray(train[3]),
        post_test_feats=np.asarray(test[0]), test_osats=np.asarray(test[1], dtype=float),
        test_persons=np.asarray(test[2]), test_trials=np.asarray(test[3]),
        repetition=np.int64(repetition), seed=np.int64(seed), fold_index=np.int64(fold_index),
        held_out_entity=np.asarray(str(held_out)),
    )


def write_config(out_dir, record: dict) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as handle:
        json.dump(record, handle, indent=2)


def run_trial_level_louo(out_dir, X, persons, trials, osats, seeds, fit_transform, log=print):
    """Repeated LOUO over one-vector-per-trial inputs.

    ``fit_transform(X_train, X_test, seed) -> (Z_train, Z_test)`` must fit all
    data-dependent steps on ``X_train`` only. One file is written per
    repetition x fold, even for deterministic methods, so the evaluation treats
    every method alike. Returns the per-fold output dimensionalities.
    """
    X, persons, trials, osats = map(np.asarray, (X, persons, trials, osats))
    held_out_persons = np.unique(persons)
    dims, run_index = [], 0
    for rep, seed in enumerate(seeds):
        for fold, held_out in enumerate(held_out_persons):
            tr, te = persons != held_out, persons == held_out
            Z_tr, Z_te = fit_transform(X[tr], X[te], seed)
            save_fold(out_dir, run_index, (Z_tr, osats[tr], persons[tr], trials[tr]),
                      (Z_te, osats[te], persons[te], trials[te]), rep, seed, fold, held_out)
            dims.append(int(Z_tr.shape[1]))
            run_index += 1
        log(f"  repetition {rep + 1}/{len(seeds)} (seed {seed}) done")
    return dims
