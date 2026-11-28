"""Duration-only comparator (Section 2.4).

Each trial is represented by one scalar, its complete duration in seconds
(samples / 30 Hz), standardised with the training-fold mean and SD (ddof=0).
No projection is applied. It tests whether the other representations capture
experience-related structure beyond trial duration.
"""

from __future__ import annotations

import numpy as np

from ..metadata import load_task_metadata
from .common import grs_totals, load_trial_tables, run_trial_level_louo, write_config


def standardise_with_train(X_tr, X_te):
    """z-score both sets with training-fold mean and population SD."""
    mean, sd = X_tr.mean(axis=0), X_tr.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    return (X_tr - mean) / sd, (X_te - mean) / sd


def run_duration(paths, task: str, name: str, seeds, log=print):
    tables = load_trial_tables(paths, task)
    X = np.array([[t.duration_seconds] for t in tables])
    out_dir = paths.method_dir(task, name)
    log(f"=== {task} {name}: {len(tables)} trials ===")
    run_trial_level_louo(out_dir, X, [t.person for t in tables], [t.trial for t in tables],
                         grs_totals(tables, load_task_metadata(paths.metadata, task)), seeds,
                         lambda X_tr, X_te, seed: standardise_with_train(X_tr, X_te), log=log)
    write_config(out_dir, {"task": task, "method": name, "feature": "duration_seconds",
                           "n_trials": len(tables), "seeds": list(seeds)})
    return out_dir
