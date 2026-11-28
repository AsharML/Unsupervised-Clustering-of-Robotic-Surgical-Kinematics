"""Exploratory cluster-number diagnostics on Stage-1 trial embeddings (Section 2.5.2).

For every fold file and K = 2..8, k-means (20 initializations) is fitted to the
training-fold embeddings, with a seed derived from the embedding set and K
(``crc32("<seed key>|<file stem>")``), not the fixed evaluation random state.
Folds are never stacked, because their latent spaces are not aligned.

Criteria (Supplementary Section S2): within-cluster dispersion, silhouette
coefficient, gap statistic (with K = 1 also evaluated as a candidate),
resampling stability, and Gaussian-mixture BIC and AIC.
"""

from __future__ import annotations

import json
import math
import warnings
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture


@dataclass
class DiagnosticConfig:
    k_min: int = 2
    k_max: int = 8
    random_seed: int = 42
    kmeans_n_init: int = 20
    gmm_n_init: int = 5
    gmm_covariance_type: str = "diag"
    bootstrap_repeats: int = 20
    bootstrap_fraction: float = 0.80
    gap_reference_repeats: int = 10
    stability_tolerance: float = 0.02


# Supplementary S2 settings, given explicitly so they do not depend on library defaults.
_KMEANS_KW = dict(algorithm="lloyd", tol=1e-4, max_iter=300)


def seed_offset(seed_key: str, file_key: str, k: int) -> int:
    """Seed offset fixed by the embedding set (method folder and fold file) and K."""
    identity = zlib.crc32(f"{seed_key}|{file_key}".encode("utf-8")) % 100_000
    return identity * 1000 + int(k) * 100


def _silhouette(X, labels) -> float:
    n_unique = len(np.unique(labels))
    if len(X) < 3 or n_unique < 2 or n_unique >= len(X):
        return np.nan
    try:
        return float(silhouette_score(X, labels))
    except Exception:
        return np.nan


def _distortion(X, centers) -> float:
    """Mean squared distance to the nearest centroid (within-cluster dispersion per trial)."""
    if len(X) == 0:
        return np.nan
    return float(np.mean(np.sort(cdist(X, centers), axis=1)[:, 0] ** 2))


def resampling_stability(X, base_labels, k: int, cfg: DiagnosticConfig, offset: int) -> tuple:
    """Mean and SD of ARI between the full-data partition and k-means refitted on 80 % subsamples."""
    if cfg.bootstrap_repeats <= 0:
        return np.nan, np.nan
    n = len(X)
    size = min(max(k + 1, int(round(cfg.bootstrap_fraction * n))), n)
    if size <= k:
        return np.nan, np.nan
    rng = np.random.default_rng(cfg.random_seed + offset)
    values = []
    for repeat in range(cfg.bootstrap_repeats):
        idx = rng.choice(n, size=size, replace=False)
        model = KMeans(n_clusters=k, random_state=cfg.random_seed + offset + repeat + 1, n_init=cfg.kmeans_n_init, **_KMEANS_KW)
        try:
            model.fit(X[idx])
            values.append(adjusted_rand_score(base_labels, model.predict(X)))
        except Exception:
            continue
    mean = float(np.mean(values)) if values else np.nan
    sd = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return mean, sd


def single_cluster_inertia(X) -> float:
    return float(np.sum((X - X.mean(axis=0, keepdims=True)) ** 2))


def gap_statistic(X, observed_inertia: float, k: int, cfg: DiagnosticConfig, offset: int) -> tuple:
    """Gap and its standard error (Tibshirani et al.) with a principal-axis-aligned uniform reference."""
    repeats = int(cfg.gap_reference_repeats)
    if repeats <= 0 or len(X) <= k:
        return np.nan, np.nan
    mean = X.mean(axis=0, keepdims=True)
    centered = X - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    rotated = centered @ vt.T
    lower, upper = rotated.min(axis=0), rotated.max(axis=0)
    rng = np.random.default_rng(cfg.random_seed + 10_000 + offset)
    logs = []
    for repeat in range(repeats):
        reference = rng.uniform(lower, upper, size=rotated.shape) @ vt + mean
        if k == 1:
            logs.append(math.log(max(single_cluster_inertia(reference), 1e-12)))
            continue
        try:
            model = KMeans(n_clusters=k, random_state=cfg.random_seed + offset + repeat,
                           n_init=cfg.kmeans_n_init, **_KMEANS_KW).fit(reference)
            logs.append(math.log(max(float(model.inertia_), 1e-12)))
        except Exception:
            continue
    if not logs:
        return np.nan, np.nan
    gap = float(np.mean(logs) - math.log(max(float(observed_inertia), 1e-12)))
    se = float(np.std(logs, ddof=1) * math.sqrt(1.0 + 1.0 / len(logs))) if len(logs) > 1 else 0.0
    return gap, se


def evaluate_k(Ztr, Zte, k: int, cfg: DiagnosticConfig, offset: int):
    if len(Ztr) <= k:
        return None
    model = KMeans(n_clusters=k, random_state=cfg.random_seed + offset, n_init=cfg.kmeans_n_init, **_KMEANS_KW)
    try:
        labels_train = model.fit_predict(Ztr)
        labels_test = model.predict(Zte) if len(Zte) else np.array([], dtype=int)
    except Exception as exc:
        warnings.warn(f"KMeans failed for K={k}: {exc}")
        return None
    stab_mean, stab_sd = resampling_stability(Ztr, labels_train, k, cfg, offset)
    gap, gap_se = gap_statistic(Ztr, float(model.inertia_), k, cfg, offset)
    bic = aic = ll_train = ll_test = np.nan
    try:
        gmm = GaussianMixture(n_components=k, covariance_type=cfg.gmm_covariance_type,
                              random_state=cfg.random_seed + offset, n_init=cfg.gmm_n_init, reg_covar=1e-6,
                              tol=1e-3, max_iter=100).fit(Ztr)
        bic, aic, ll_train = float(gmm.bic(Ztr)), float(gmm.aic(Ztr)), float(gmm.score(Ztr))
        if len(Zte):
            ll_test = float(gmm.score(Zte))
    except Exception:
        pass
    return {"K": int(k), "N_Train": int(len(Ztr)), "N_Test": int(len(Zte)),
            "Train_Inertia": float(model.inertia_),
            "Train_Distortion": _distortion(Ztr, model.cluster_centers_),
            "Test_Distortion": _distortion(Zte, model.cluster_centers_),
            "Train_Silhouette": _silhouette(Ztr, labels_train),
            "Test_Silhouette": _silhouette(Zte, labels_test),
            "Stability_ARI_Mean": stab_mean, "Stability_ARI_SD": stab_sd,
            "Gap": gap, "Gap_SE": gap_se,
            "GMM_BIC": bic, "GMM_AIC": aic,
            "GMM_Train_LogLikelihood": ll_train, "GMM_Test_LogLikelihood": ll_test}


# ---------------------------------------------------------------- per-fold choice of K

def _argbest_k(frame, column: str, maximize: bool):
    valid = frame.dropna(subset=[column])
    if valid.empty:
        return None
    target = valid[column].max() if maximize else valid[column].min()
    return int(valid.loc[np.isclose(valid[column], target), "K"].astype(int).min())


def gap_one_se_k(frame):
    """Smallest K with Gap(K) >= Gap(K+1) - SE(K+1); largest gap if none."""
    valid = frame.dropna(subset=["Gap", "Gap_SE"]).sort_values("K")
    if valid.empty:
        return None
    rows = list(valid.itertuples(index=False))
    for current, nxt in zip(rows[:-1], rows[1:]):
        if float(current.Gap) >= float(nxt.Gap) - float(nxt.Gap_SE):
            return int(current.K)
    return int(valid.loc[valid["Gap"].idxmax(), "K"])


def gap_one_se_k_incl_k1(frame):
    """Same rule with K = 1 (no cluster structure) as the first candidate."""
    if "Gap_K1" not in frame.columns:
        return None
    gap_k1 = frame["Gap_K1"].iloc[0]
    valid = frame.dropna(subset=["Gap", "Gap_SE"]).sort_values("K")
    if valid.empty or not np.isfinite(gap_k1):
        return None
    first = valid.iloc[0]
    if int(first["K"]) == 2 and float(gap_k1) >= float(first["Gap"]) - float(first["Gap_SE"]):
        return 1
    return gap_one_se_k(frame)


def stable_smallest_k(frame, tolerance: float):
    valid = frame.dropna(subset=["Stability_ARI_Mean"])
    if valid.empty:
        return None
    best = float(valid["Stability_ARI_Mean"].max())
    return int(valid[valid["Stability_ARI_Mean"] >= best - float(tolerance)]["K"].min())


def recommendations(frame, cfg: DiagnosticConfig) -> dict:
    frame = frame.sort_values("K")
    return {"Silhouette_K": _argbest_k(frame, "Train_Silhouette", maximize=True),
            "Gap_1SE_K": gap_one_se_k(frame),
            "Gap_1SE_incl_K1": gap_one_se_k_incl_k1(frame),
            "GMM_BIC_K": _argbest_k(frame, "GMM_BIC", maximize=False),
            "GMM_AIC_K": _argbest_k(frame, "GMM_AIC", maximize=False),
            "Stability_K": stable_smallest_k(frame, cfg.stability_tolerance)}


def summarize_votes(votes: pd.DataFrame) -> pd.DataFrame:
    """Vote counts of each criterion across folds and repetitions."""
    rows = []
    for (task, method), group in votes.groupby(["Folder_Task", "Method"]):
        row = {"Folder_Task": task, "Method": method, "N_Folds_Runs": int(len(group))}
        for col in [c for c in votes.columns if c.endswith("_K") or c == "Gap_1SE_incl_K1"]:
            values = group[col].dropna().astype(int)
            counts = values.value_counts().sort_index()
            row[f"{col}_Mode"] = int(counts[counts == counts.max()].index.min()) if not values.empty else np.nan
            row[f"{col}_Vote_Counts"] = json.dumps({str(int(k)): int(v) for k, v in counts.items()})
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- driver

def _finite(Z):
    Z = np.asarray(Z, dtype=float)
    keep = np.isfinite(Z).all(axis=1)
    if (~keep).any():
        warnings.warn(f"Dropped {int((~keep).sum())} non-finite embedding rows")
    return Z[keep]


def diagnose_file(npz_path, cfg: DiagnosticConfig, seed_key: str) -> list:
    """Diagnostic rows (one per K) for one fold file."""
    npz_path = Path(npz_path)
    with np.load(npz_path, allow_pickle=True) as npz:
        Ztr = _finite(npz["post_train_feats"])
        Zte = _finite(npz["post_test_feats"])
        run = int(np.asarray(npz["repetition"])) if "repetition" in npz.files else None
    if len(Ztr) < cfg.k_min + 1:
        return []
    rows = []
    file_key = npz_path.stem
    for k in range(cfg.k_min, min(cfg.k_max, len(Ztr) - 1) + 1):
        result = evaluate_k(Ztr, Zte, k, cfg, seed_offset(seed_key, file_key, k))
        if result:
            rows.append({"File": file_key, "Run": run, **result})
    if rows:
        gap_k1, se_k1 = gap_statistic(Ztr, single_cluster_inertia(Ztr), 1, cfg, seed_offset(seed_key, file_key, 1))
        for row in rows:
            row["Gap_K1"], row["Gap_SE_K1"] = gap_k1, se_k1
    return rows


def run_diagnostics(method_dir, out_dir, cfg: DiagnosticConfig | None = None, task: str = "",
                    method: str = "", seed_key: str | None = None) -> dict:
    """Diagnostics for every fold file of one method folder; writes CSVs to ``out_dir``.

    ``seed_key`` defaults to the folder name, which fixes the per-fit seeds.
    """
    cfg = cfg or DiagnosticConfig()
    method_dir = Path(method_dir)
    seed_key = seed_key or method_dir.name
    paths = sorted(p for p in method_dir.rglob("*.npz") if p.name.startswith("clustering_outputs"))
    if not paths:
        raise FileNotFoundError(f"No clustering_outputs_run*.npz under {method_dir}")
    raw_rows = []
    for i, path in enumerate(paths):
        rows = diagnose_file(path, cfg, seed_key)
        raw_rows.extend(rows)
        print(f"[{i + 1}/{len(paths)}] {path.name}: {len(rows)} K values")
    raw = pd.DataFrame(raw_rows)
    raw.insert(0, "Method", method or method_dir.name)
    raw.insert(0, "Folder_Task", task or method_dir.parent.name)

    numeric = [c for c in raw.select_dtypes(include=[np.number]).columns if c not in {"K", "Run"}]
    summary = raw.groupby(["Folder_Task", "Method", "K"])[numeric].agg(["mean", "std", "median"])
    summary.columns = [f"{c}_{s}" for c, s in summary.columns]
    summary = summary.reset_index()

    votes = pd.DataFrame([{"Folder_Task": key[0], "Method": key[1], "File": key[2], **recommendations(g, cfg)}
                          for key, g in raw.groupby(["Folder_Task", "Method", "File"])])
    vote_summary = summarize_votes(votes)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw.to_csv(out_dir / "cluster_diagnostics_raw.csv", index=False)
    summary.to_csv(out_dir / "cluster_diagnostics_summary.csv", index=False)
    votes.to_csv(out_dir / "k_recommendations_by_fold.csv", index=False)
    vote_summary.to_csv(out_dir / "k_recommendation_summary.csv", index=False)
    with open(out_dir / "run_settings.json", "w") as handle:
        json.dump({**asdict(cfg), "method_dir": str(method_dir), "seed_key": seed_key}, handle, indent=2)
    return {"raw": raw, "summary": summary, "votes": votes, "vote_summary": vote_summary}
