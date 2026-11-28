"""Whole-trial statistical comparators: Stat PCA / Stat UMAP (+ LDLJ, custom neighbours).

Section 2.4.2 and Supplementary Section S3. Each complete trial is summarised by
the mean, population SD and 95th-minus-5th percentile span of every channel,
after replacing each manipulator's quaternion with a rotation vector. The LDLJ
variants append one whole-trial translational LDLJ per manipulator. Within each
LOUO fold the descriptors are z-scored with training-fold statistics and
projected with PCA or UMAP fitted on the training trials.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from sklearn.preprocessing import StandardScaler

from ..metadata import load_task_metadata
from ..windowing import FRAME_RATE_HZ
from .common import (LATENT_DIM, UMAP_N_NEIGHBORS, custom_umap_neighbours, grs_totals,
                     load_trial_tables, make_pca, make_umap, pca_components,
                     run_trial_level_louo, umap_components, write_config)

QUAT_SUFFIXES = ("quat_x", "quat_y", "quat_z", "quat_w")  # SciPy scalar-last order
LDLJ_MIN_VALUE = 1e-6


def quaternions_to_rotvec(feature_df: pd.DataFrame) -> pd.DataFrame:
    """Replace every ``<prefix>_quat_{x,y,z,w}`` group with ``<prefix>_rotvec_{x,y,z}``.

    The rotation vector (axis x angle, angle in [0, pi]) does not depend on the
    quaternion sign. Rotation-vector columns are appended after the remaining
    channels in sorted prefix order.
    """
    out = feature_df.copy()
    prefixes = sorted({str(c).split("_quat_")[0] for c in out.columns if "_quat_" in str(c)})
    for prefix in prefixes:
        q_cols = [f"{prefix}_{s}" for s in QUAT_SUFFIXES]
        if not all(c in out.columns for c in q_cols):
            raise ValueError(f"Incomplete quaternion columns for {prefix!r}")
        rotvec = Rotation.from_quat(out[q_cols].to_numpy(dtype=float)).as_rotvec()
        out = out.drop(columns=q_cols)
        for axis, column in zip("xyz", rotvec.T):
            out[f"{prefix}_rotvec_{axis}"] = column
    return out


def trial_descriptor(feature_df: pd.DataFrame) -> np.ndarray:
    """``[means, SDs (ddof=0), P95 - P5]`` over all channels of one complete trial."""
    values = feature_df.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite values in trial kinematics.")
    p05, p95 = np.percentile(values, [5.0, 95.0], axis=0)
    return np.concatenate([values.mean(axis=0), values.std(axis=0, ddof=0), p95 - p05])


def ldlj_prefixes(columns) -> list[str]:
    """Manipulators with both ``<p>_Vel_Mag`` and ``<p>_Jerk_Mag`` columns, sorted."""
    columns = set(map(str, columns))
    return sorted(c[: -len("_Vel_Mag")] for c in columns
                  if c.endswith("_Vel_Mag") and c[: -len("_Vel_Mag")] + "_Jerk_Mag" in columns)


def translational_ldlj(vel_mag, jerk_mag, rate_hz: float = FRAME_RATE_HZ) -> float:
    """LDLJ = -ln((T^3 / v_peak^2) * sum(|j|^2) dt), T = complete trial duration [46,61].

    Returns 0.0 when ``v_peak`` or the integrated squared jerk is at most
    ``LDLJ_MIN_VALUE`` (degenerate movement), as in the original analysis.
    """
    dt = 1.0 / float(rate_hz)
    duration = len(vel_mag) * dt
    v_peak = float(np.max(vel_mag))
    jerk_integral = float(np.sum(np.asarray(jerk_mag, dtype=float) ** 2) * dt)
    if v_peak > LDLJ_MIN_VALUE and jerk_integral > LDLJ_MIN_VALUE and duration > 0:
        return -math.log(duration ** 3 / v_peak ** 2 * jerk_integral)
    return 0.0


def trial_ldlj(feature_df: pd.DataFrame, rate_hz: float = FRAME_RATE_HZ) -> np.ndarray:
    """One translational LDLJ value per manipulator, in ``ldlj_prefixes`` order."""
    return np.array([translational_ldlj(feature_df[f"{p}_Vel_Mag"].to_numpy(dtype=float),
                                        feature_df[f"{p}_Jerk_Mag"].to_numpy(dtype=float), rate_hz)
                     for p in ldlj_prefixes(feature_df.columns)])


def build_stat_features(tables, include_ldlj: bool = False) -> np.ndarray:
    """Descriptor matrix ``[n_trials, n_features]`` (390, or 394 with LDLJ, for the F tables)."""
    rows, layout = [], None
    for table in tables:
        features = quaternions_to_rotvec(table.features)
        row = trial_descriptor(features)
        if include_ldlj:
            if layout is None:
                layout = ldlj_prefixes(features.columns)
            elif ldlj_prefixes(features.columns) != layout:
                raise ValueError("LDLJ manipulators differ between trials.")
            row = np.concatenate([row, trial_ldlj(features)])
        rows.append(row)
    if len({r.size for r in rows}) != 1:
        raise ValueError("Descriptor length differs between trials.")
    return np.vstack(rows)


def stat_projector(projection: str, custom_neighbours: bool = False, target: int = LATENT_DIM):
    """``fit_transform(X_train, X_test, seed)``: train-fold z-score, then PCA or UMAP."""
    def fit_transform(X_tr, X_te, seed):
        scaler = StandardScaler().fit(X_tr)
        S_tr, S_te = scaler.transform(X_tr), scaler.transform(X_te)
        n_train, n_features = S_tr.shape
        if projection == "pca":
            reducer = make_pca(pca_components(n_train, n_features, target), seed)
        elif projection == "umap":
            neighbours = custom_umap_neighbours(n_train) if custom_neighbours else UMAP_N_NEIGHBORS
            reducer = make_umap(umap_components(n_train, n_features, target), seed, neighbours)
        else:
            raise ValueError(f"Unknown projection {projection!r}")
        return reducer.fit_transform(S_tr), reducer.transform(S_te)
    return fit_transform


def run_stat_projection(paths, task: str, name: str, projection: str, seeds,
                        include_ldlj: bool = False, custom_neighbours: bool = False, log=print):
    tables = load_trial_tables(paths, task)
    X = build_stat_features(tables, include_ldlj)
    out_dir = paths.method_dir(task, name)
    log(f"=== {task} {name}: {len(tables)} trials x {X.shape[1]} features ===")
    dims = run_trial_level_louo(
        out_dir, X, [t.person for t in tables], [t.trial for t in tables],
        grs_totals(tables, load_task_metadata(paths.metadata, task)), seeds,
        stat_projector(projection, custom_neighbours), log=log)
    write_config(out_dir, {"task": task, "method": name, "projection": projection,
                           "include_ldlj": include_ldlj, "custom_neighbours": custom_neighbours,
                           "n_trials": len(tables), "n_features": int(X.shape[1]),
                           "seeds": list(seeds), "output_dims_per_run": dims})
    return out_dir
