"""Two-stage training under leave-one-user-out evaluation (Sections 2.3 and 2.5.1).

For every repetition seed and every held-out surgeon:

1. reset all RNGs to the repetition seed;
2. robust-scale with training-surgeon statistics;
3. Stage 1: reconstruction + temporal consistency + variance (100 epochs);
4. export trial embeddings (masking and dropout off) to ``<method>_stage1``;
5. initialise 3 DEC centroids with k-means (20 inits, random_state = seed);
6. Stage 2: Stage 1 losses + DEC (200 epochs), DEC targets refreshed every
   5 epochs over all training trials;
7. export final trial embeddings to ``<method>``.

Held-out losses are recorded for monitoring only (Supplementary Fig. S2); no
early stopping or checkpoint selection is used.

Each fold writes ``clustering_outputs_run<i>.npz`` with keys
``post_train_feats``, ``train_osats``, ``train_persons``, ``train_trials``,
``post_test_feats``, ``test_osats``, ``test_persons``, ``test_trials``,
``repetition``, ``seed``, ``fold_index`` and ``held_out_entity``; ``i`` runs
over repetitions x folds in that order. ``config.json`` holds the settings and
per-fold loss histories.
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass, field, replace

import numpy as np
import torch
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader, Subset

from .dataset import TrialWindowDataset, louo_split_and_scale, trial_list_collate
from .losses import (dec_loss, dec_targets, reconstruction_loss,
                     temporal_consistency_loss, variance_loss)
from .model import KinematicPatchModel, ModelConfig, trial_means

# Required for deterministic CUDA matrix multiplications.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

SEEDS = (139, 358, 605, 123, 999)


@dataclass(frozen=True)
class TrainConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    stage1_epochs: int = 100
    stage2_epochs: int = 200
    trials_per_batch: int = 8
    learning_rate: float = 1e-3
    weight_decay: float = 0.1
    lambda_reconstruction: float = 1.0
    lambda_temporal: float = 100.0
    lambda_variance: float = 100.0
    lambda_dec: float = 100.0
    variance_target_std: float = 1.0
    variance_eps: float = 1e-4
    dec_update_interval: int = 5
    dec_kmeans_inits: int = 20
    seeds: tuple = SEEDS


def variant_config(variant: str, base: TrainConfig | None = None) -> TrainConfig:
    """Full model or one of the four ablations (Section 2.4.3)."""
    base = base or TrainConfig()
    if variant == "full":
        return base
    if variant == "no_dec":
        return replace(base, lambda_dec=0.0)
    if variant == "no_tcl":
        return replace(base, lambda_temporal=0.0)
    if variant == "no_vcreg":
        return replace(base, lambda_variance=0.0)
    if variant == "no_mask":
        return replace(base, model=replace(base.model, mask_ratio=0.0))
    raise ValueError(f"Unknown variant {variant!r}; choose full, no_dec, no_tcl, no_vcreg or no_mask.")


VARIANTS = ("full", "no_dec", "no_tcl", "no_vcreg", "no_mask")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def _batch_losses(model, cfg, batch, device):
    windows = [k.to(device) for k in batch["kin_clips"]]
    counts = [int(w.size(0)) for w in windows]
    x = torch.cat(windows, dim=0)
    z, recon = model(x)
    losses = {
        "mse": reconstruction_loss(recon, x),
        "tcl": temporal_consistency_loss(z, counts),
        "var": variance_loss(z, cfg.variance_target_std, cfg.variance_eps),
    }
    return z, counts, losses


def _stage1_total(cfg, losses):
    return (cfg.lambda_reconstruction * losses["mse"]
            + cfg.lambda_temporal * losses["tcl"]
            + cfg.lambda_variance * losses["var"])


@torch.no_grad()
def _trial_embeddings(model, loader, device):
    model.eval()
    chunks = []
    for batch in loader:
        windows = [k.to(device) for k in batch["kin_clips"]]
        z, _ = model(torch.cat(windows, dim=0))
        chunks.append(trial_means(z, [int(w.size(0)) for w in windows]))
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def _export(model, dataset, indices, device):
    """Unmasked eval-mode trial embeddings, one trial at a time."""
    model.eval()
    loader = DataLoader(Subset(dataset, indices), batch_size=1, shuffle=False, collate_fn=trial_list_collate)
    feats, grs, persons, trials = [], [], [], []
    for position, batch in enumerate(loader):
        z, _ = model(batch["kin_clips"][0].to(device))
        feats.append(z.mean(dim=0).cpu().numpy())
        grs.append(batch["osats_score"][0].item())
        persons.append(dataset.trials_data[indices[position]]["person"])
        trials.append(dataset.trials_data[indices[position]]["trial_num"])
    return np.vstack(feats), np.array(grs), np.array(persons), np.array(trials)


def _save_fold(out_dir, run_index, model, dataset, train_idx, test_idx, device, rep, seed, fold, held_out):
    os.makedirs(out_dir, exist_ok=True)
    tr = _export(model, dataset, train_idx, device)
    te = _export(model, dataset, test_idx, device)
    np.savez(
        os.path.join(out_dir, f"clustering_outputs_run{run_index}.npz"),
        post_train_feats=tr[0], train_osats=tr[1], train_persons=tr[2], train_trials=tr[3],
        post_test_feats=te[0], test_osats=te[1], test_persons=te[2], test_trials=te[3],
        repetition=np.int64(rep), seed=np.int64(seed), fold_index=np.int64(fold),
        held_out_entity=np.asarray(str(held_out)),
    )


def _empty_history():
    return {
        "warmup": {k: [] for k in ("train_total", "train_mse", "train_tcl", "train_var",
                                   "val_total", "val_mse", "val_tcl", "val_var")},
        "joint": {k: [] for k in ("train_total", "train_mse", "train_kl", "train_tcl", "train_var",
                                  "val_total", "val_mse", "val_kl", "val_tcl", "val_var",
                                  "dec_update_epoch", "dec_cluster_counts")},
    }


def run_louo(paths, task: str, seconds: int, method: str, cfg: TrainConfig,
             metadata=None, device=None, resume: bool = True, log=print):
    """Run every repetition and fold for one task and write the npz outputs."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = TrialWindowDataset(paths.window_dir(task, seconds), metadata=metadata)
    model_cfg = replace(cfg.model, n_features=int(dataset.n_features))
    cfg = replace(cfg, model=model_cfg)

    out_dir = str(paths.method_dir(task, method))
    stage1_dir = out_dir + "_stage1"
    os.makedirs(out_dir, exist_ok=True)
    config_path = os.path.join(out_dir, "config.json")
    record = {"task": task, "window_seconds": seconds, "context_len": int(dataset.context_len),
              "method": method, **asdict(cfg), "loss_histories": {}}
    if resume and os.path.isfile(config_path):
        with open(config_path) as handle:
            record["loss_histories"] = json.load(handle).get("loss_histories", {})

    held_out_persons = np.unique(np.array(dataset.get_persons()))
    run_index = 0
    for rep, seed in enumerate(cfg.seeds):
        for fold, held_out in enumerate(held_out_persons):
            npz = os.path.join(out_dir, f"clustering_outputs_run{run_index}.npz")
            if resume and os.path.isfile(npz):
                log(f"[resume] run {run_index} (seed {seed}, held out {held_out}) already saved")
                run_index += 1
                continue
            log(f"=== {task} {method} | rep {rep + 1}/{len(cfg.seeds)} seed {seed} | held out {held_out} ===")
            history = _train_and_export(dataset, cfg, seed, held_out, device, out_dir, stage1_dir,
                                        run_index, rep, fold, log)
            record["loss_histories"][f"rep_{rep}_run_{fold}"] = history
            with open(config_path, "w") as handle:
                json.dump(record, handle, indent=2)
            run_index += 1
    return out_dir


def _train_and_export(dataset, cfg, seed, held_out, device, out_dir, stage1_dir,
                      run_index, rep, fold, log):
    # The RNG is reset before every fold so a fold can be rerun on its own.
    set_seed(seed)
    train_idx, test_idx = louo_split_and_scale(dataset, held_out)
    train_ds, test_ds = Subset(dataset, train_idx), Subset(dataset, test_idx)

    generator = torch.Generator()
    generator.manual_seed(seed)
    bs = cfg.trials_per_batch
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, collate_fn=trial_list_collate,
                              generator=generator)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, collate_fn=trial_list_collate)
    target_loader = DataLoader(train_ds, batch_size=bs, shuffle=False, collate_fn=trial_list_collate)

    model = KinematicPatchModel(cfg.model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    history = _empty_history()

    # ---- Stage 1 ----------------------------------------------------------
    for epoch in range(cfg.stage1_epochs):
        model.train()
        sums = dict(total=0.0, mse=0.0, tcl=0.0, var=0.0)
        for batch in train_loader:
            _, _, losses = _batch_losses(model, cfg, batch, device)
            loss = _stage1_total(cfg, losses)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            sums["total"] += loss.item()
            for key in ("mse", "tcl", "var"):
                sums[key] += losses[key].item()

        model.eval()
        val = dict(total=0.0, mse=0.0, tcl=0.0, var=0.0)
        with torch.no_grad():
            for batch in test_loader:
                _, _, losses = _batch_losses(model, cfg, batch, device)
                val["total"] += (cfg.lambda_reconstruction * losses["mse"].item()
                                 + cfg.lambda_temporal * losses["tcl"].item()
                                 + cfg.lambda_variance * losses["var"].item())
                for key in ("mse", "tcl", "var"):
                    val[key] += losses[key].item()
        for key in sums:
            history["warmup"][f"train_{key}"].append(sums[key] / max(1, len(train_loader)))
            history["warmup"][f"val_{key}"].append(val[key] / max(1, len(test_loader)))
        if (epoch + 1) % 10 == 0:
            log(f"stage 1 epoch {epoch + 1}: train {sums['total'] / max(1, len(train_loader)):.4f} "
                f"held-out {val['total'] / max(1, len(test_loader)):.4f}")

    if cfg.stage2_epochs <= 0:
        _save_fold(out_dir, run_index, model, dataset, train_idx, test_idx, device, rep, seed, fold, held_out)
        return history

    # ---- DEC initialisation ----------------------------------------------
    z_train = _trial_embeddings(model, target_loader, device).cpu().numpy()
    kmeans = KMeans(n_clusters=cfg.model.n_clusters, n_init=cfg.dec_kmeans_inits, random_state=seed)
    kmeans.fit(z_train)
    model.cluster_head.centroids.data.copy_(torch.tensor(kmeans.cluster_centers_, device=device))

    # Stage-1 embeddings (used by the cluster diagnostics, Section 2.5.2).
    _save_fold(stage1_dir, run_index, model, dataset, train_idx, test_idx, device, rep, seed, fold, held_out)

    # ---- Stage 2 ----------------------------------------------------------
    targets, frequency = None, None
    for epoch in range(cfg.stage2_epochs):
        if targets is None or epoch % cfg.dec_update_interval == 0:
            targets, frequency, counts = _refresh_targets(model, target_loader, device, cfg.model.n_clusters)
            history["joint"]["dec_update_epoch"].append(epoch + 1)
            history["joint"]["dec_cluster_counts"].append(counts)

        model.train()
        sums = dict(total=0.0, mse=0.0, kl=0.0, tcl=0.0, var=0.0)
        for batch in train_loader:
            # Losses are built in this order (MSE, DEC, TCL, variance) because
            # autograd accumulates gradients in graph order; changing it alters
            # results at floating-point precision.
            windows = [k.to(device) for k in batch["kin_clips"]]
            counts_per_trial = [int(w.size(0)) for w in windows]
            x = torch.cat(windows, dim=0)
            z, recon = model(x)
            losses = {"mse": reconstruction_loss(recon, x)}
            q = model.cluster_head(trial_means(z, counts_per_trial))
            p = torch.stack([targets[key] for key in _trial_keys(batch)]).to(device=q.device, dtype=q.dtype)
            losses["kl"] = dec_loss(q, p)
            losses["tcl"] = temporal_consistency_loss(z, counts_per_trial)
            losses["var"] = variance_loss(z, cfg.variance_target_std, cfg.variance_eps)
            loss = (cfg.lambda_reconstruction * losses["mse"]       # Eq. 10
                    + cfg.lambda_dec * losses["kl"]
                    + cfg.lambda_temporal * losses["tcl"]
                    + cfg.lambda_variance * losses["var"])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            sums["total"] += loss.item()
            for key in ("mse", "kl", "tcl", "var"):
                sums[key] += losses[key].item()

        model.eval()
        val = dict(total=0.0, mse=0.0, kl=0.0, tcl=0.0, var=0.0)
        with torch.no_grad():
            for batch in test_loader:
                z, counts_per_trial, losses = _batch_losses(model, cfg, batch, device)
                q = model.cluster_head(trial_means(z, counts_per_trial))
                losses["kl"] = dec_loss(q, dec_targets(q, frequency))
                val["total"] += (cfg.lambda_reconstruction * losses["mse"].item()
                                 + cfg.lambda_dec * losses["kl"].item()
                                 + cfg.lambda_temporal * losses["tcl"].item()
                                 + cfg.lambda_variance * losses["var"].item())
                for key in ("mse", "kl", "tcl", "var"):
                    val[key] += losses[key].item()
        for key in sums:
            history["joint"][f"train_{key}"].append(sums[key] / max(1, len(train_loader)))
            history["joint"][f"val_{key}"].append(val[key] / max(1, len(test_loader)))
        if (epoch + 1) % 10 == 0:
            log(f"stage 2 epoch {epoch + 1}: train {sums['total'] / max(1, len(train_loader)):.4f} "
                f"held-out {val['total'] / max(1, len(test_loader)):.4f}")

    _save_fold(out_dir, run_index, model, dataset, train_idx, test_idx, device, rep, seed, fold, held_out)
    return history


def _trial_keys(batch):
    return [(str(p), int(t)) for p, t in zip(batch["persons"], batch["trials"])]


@torch.no_grad()
def _refresh_targets(model, loader, device, n_clusters):
    """Eq. 8 over all training trials; returns per-trial targets, frequencies and hard counts."""
    model.eval()
    q_chunks, keys = [], []
    for batch in loader:
        windows = [k.to(device) for k in batch["kin_clips"]]
        z, _ = model(torch.cat(windows, dim=0))
        q_chunks.append(model.cluster_head(trial_means(z, [int(w.size(0)) for w in windows])).cpu())
        keys.extend(_trial_keys(batch))
    q = torch.cat(q_chunks, dim=0)
    frequency = q.sum(dim=0).clamp_min(1e-12)
    p = dec_targets(q, frequency)
    targets = {key: p[i].clone() for i, key in enumerate(keys)}
    counts = torch.bincount(q.argmax(dim=1), minlength=n_clusters).tolist()
    return targets, frequency, counts
