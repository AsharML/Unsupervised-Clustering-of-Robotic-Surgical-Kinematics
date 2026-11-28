"""Window PCA / Window UMAP comparators (Section 2.4.1).

The same per-fold robust-scaled windows supplied to the neural model (Section
2.1) are flattened in fixed time-by-channel order (``[T, C] -> T*C``, time
major), projected to 32 dimensions by PCA or UMAP fitted on the training-fold
windows, and averaged within each trial (as in Section 2.2.3).
"""

from __future__ import annotations

import numpy as np

from ..dataset import TrialWindowDataset, louo_split_and_scale
from ..metadata import load_task_metadata
from .common import LATENT_DIM, make_pca, make_umap, save_fold, write_config


def flatten_windows(windows) -> np.ndarray:
    """``[n_windows, T, C] -> [n_windows, T*C]`` keeping time-major order."""
    windows = np.asarray(windows)
    return windows.reshape(windows.shape[0], -1)


def make_window_reducer(projection: str, seed: int, n_components: int = LATENT_DIM):
    if projection == "pca":
        return make_pca(n_components, seed)
    if projection == "umap":
        return make_umap(n_components, seed)
    raise ValueError(f"Unknown projection {projection!r}")


def trial_embeddings(reducer, dataset, indices):
    """Mean projected window per trial, plus GRS, surgeon and trial number."""
    feats, grs, persons, trials = [], [], [], []
    for i in indices:
        trial = dataset.trials_data[i]
        feats.append(reducer.transform(flatten_windows(trial["kin_clips"])).mean(axis=0))
        grs.append(trial["osats"])
        persons.append(trial["person"])
        trials.append(trial["trial_num"])
    return np.vstack(feats), np.array(grs, dtype=float), np.array(persons), np.array(trials)


def run_window_projection(paths, task: str, name: str, projection: str, seconds: int, seeds,
                          log=print):
    window_dir = paths.window_dir(task, seconds)
    if not window_dir.is_dir():
        raise FileNotFoundError(f"Window folder not found: {window_dir} (run windowing first)")
    dataset = TrialWindowDataset(window_dir, metadata=load_task_metadata(paths.metadata, task))
    out_dir = paths.method_dir(task, name)
    log(f"=== {task} {name}: {len(dataset)} trials, windows {dataset.context_len} x {dataset.n_features} ===")

    run_index = 0
    for rep, seed in enumerate(seeds):
        for fold, held_out in enumerate(np.unique(np.array(dataset.get_persons()))):
            train_idx, test_idx = louo_split_and_scale(dataset, held_out)
            X_train = np.concatenate([flatten_windows(dataset.trials_data[i]["kin_clips"])
                                      for i in train_idx], axis=0)
            reducer = make_window_reducer(projection, seed).fit(X_train)
            save_fold(out_dir, run_index, trial_embeddings(reducer, dataset, train_idx),
                      trial_embeddings(reducer, dataset, test_idx), rep, seed, fold, held_out)
            run_index += 1
        log(f"  repetition {rep + 1}/{len(seeds)} (seed {seed}) done")
    write_config(out_dir, {"task": task, "method": name, "projection": projection,
                           "window_seconds": seconds, "context_len": int(dataset.context_len),
                           "latent_dim": LATENT_DIM, "seeds": list(seeds)})
    return out_dir
