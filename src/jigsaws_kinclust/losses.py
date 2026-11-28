"""Training losses (Section 2.3)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def reconstruction_loss(recon, x):
    """Eq. 3: MSE over every sample and channel, masked and visible patches alike."""
    return F.mse_loss(recon, x)


def temporal_consistency_loss(z, windows_per_trial):
    """Eq. 4: mean squared difference of adjacent window embeddings.

    Averaged within each trial with at least two windows, then across those
    trials; zero when no trial qualifies.
    """
    total, n_trials, start = 0.0, 0, 0
    for n in windows_per_trial:
        if n > 1:
            seq = z[start:start + n]
            total += F.mse_loss(seq[:-1], seq[1:])
            n_trials += 1
        start += n
    if n_trials == 0:
        return torch.tensor(0.0, device=z.device)
    return total / n_trials


def variance_loss(z, target_std=1.0, eps=1e-4):
    """Eq. 5: one-sided hinge on each dimension's population standard deviation."""
    if z.size(0) < 2:
        return z.sum() * 0.0
    std = torch.sqrt(z.var(dim=0, unbiased=False) + eps)
    return F.relu(target_std - std).mean()


def dec_targets(q, cluster_frequency, eps=1e-12):
    """Eq. 8: sharpened targets ``q^2 / f`` normalised per trial."""
    frequency = cluster_frequency.to(device=q.device, dtype=q.dtype).clamp_min(eps)
    weight = q.pow(2) / frequency.unsqueeze(0)
    return weight / weight.sum(dim=1, keepdim=True).clamp_min(eps)


def dec_loss(q, p):
    """Eq. 9: KL(P || Q) averaged over trials."""
    return F.kl_div(q.log(), p, reduction="batchmean")
