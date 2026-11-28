"""Channel-independent patch Transformer with cross-channel integration (Section 2.2).

Window ``[T, C]`` -> C univariate sequences -> T/8 patches of 8 samples ->
(masking, training only) -> shared Linear+ReLU patch embedding + sinusoidal
positions -> one Transformer encoder layer. A shared linear decoder maps each
token back to 8 samples (reconstruction branch). The embedding branch averages
each channel's tokens, applies LayerNorm, a kernel-1 Conv1d over channels
(C -> 8), GELU and dropout, flattens to 8 x 32 = 256, applies LayerNorm and a
linear map to the 32-D window embedding. ``ClusteringLayer`` holds the
trainable DEC centroids (Section 2.3.2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ModelConfig:
    n_features: int = 134
    patch_len: int = 8
    d_model: int = 32
    n_heads: int = 4
    ff_dim: int = 128
    num_layers: int = 1
    dropout: float = 0.1
    n_mixed_channels: int = 8
    latent_dim: int = 32
    n_clusters: int = 3
    mask_ratio: float = 0.2


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return self.dropout(x + self.pe[:, : x.size(1), :])


class PatchEncoder(nn.Module):
    """Shared patch embedding and bidirectional Transformer, applied to every channel."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.feature_proj = nn.Linear(cfg.patch_len, cfg.d_model)
        self.pos_encoder = PositionalEncoding(cfg.d_model, dropout=cfg.dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.ff_dim,
            dropout=cfg.dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=cfg.num_layers)

    def forward(self, patches):
        return self.transformer(self.pos_encoder(F.relu(self.feature_proj(patches))))


class PatchDecoder(nn.Module):
    """Maps each encoded token back to ``patch_len`` samples."""

    def __init__(self, d_model, patch_len):
        super().__init__()
        self.out_proj = nn.Linear(d_model, patch_len)

    def forward(self, tokens):
        return self.out_proj(tokens)


class ClusteringLayer(nn.Module):
    """Student's t soft assignment to trainable centroids (Eq. 7, alpha = 1)."""

    def __init__(self, n_clusters, latent_dim, alpha=1.0):
        super().__init__()
        self.alpha = alpha
        self.centroids = nn.Parameter(torch.Tensor(n_clusters, latent_dim))
        nn.init.xavier_uniform_(self.centroids)

    def forward(self, z):
        norm_x = (z ** 2).sum(1).view(-1, 1)
        norm_c = (self.centroids ** 2).sum(1).view(1, -1)
        dist = norm_x + norm_c - 2 * torch.matmul(z, self.centroids.t())
        q = 1.0 / (1.0 + dist / self.alpha)
        q = q.pow((self.alpha + 1.0) / 2.0)
        return (q.t() / torch.sum(q, dim=1)).t()


class KinematicPatchModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")
        if not 0.0 <= cfg.mask_ratio < 1.0:
            raise ValueError("mask_ratio must satisfy 0 <= mask_ratio < 1.")
        self.cfg = cfg
        # Module creation order fixes the parameter initialization sequence
        # under a given seed; keep it unchanged.
        if cfg.mask_ratio > 0.0:
            self.mask_token = nn.Parameter(torch.zeros(1, 1, cfg.patch_len))
        self.encoder = PatchEncoder(cfg)
        self.decoder = PatchDecoder(cfg.d_model, cfg.patch_len)
        self.cluster_head = ClusteringLayer(cfg.n_clusters, cfg.latent_dim)
        self.feature_norm = nn.LayerNorm(cfg.d_model)
        self.feature_mixer = nn.Sequential(
            nn.Conv1d(cfg.n_features, cfg.n_mixed_channels, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        mixed_width = cfg.n_mixed_channels * cfg.d_model
        self.latent_proj = nn.Sequential(
            nn.LayerNorm(mixed_width),
            nn.Linear(mixed_width, cfg.latent_dim),
        )

    def forward(self, x):
        """``x``: ``[B, T, C]`` windows. Returns ``(z, recon)``: ``[B, latent]`` and ``[B, T, C]``."""
        B, T, C = x.shape
        P = self.cfg.patch_len
        if C != self.cfg.n_features:
            raise ValueError(f"Expected {self.cfg.n_features} channels, received {C}.")
        if T % P != 0:
            raise ValueError(f"Window length {T} is not a multiple of patch length {P}.")
        n_patches = T // P

        patches = x.permute(0, 2, 1).reshape(B * C, n_patches, P)
        if self.training and self.cfg.mask_ratio > 0.0:
            # The same patch positions are masked in every channel of a window.
            mask = torch.rand((B, n_patches), device=x.device) < self.cfg.mask_ratio
            mask = mask.unsqueeze(1).expand(B, C, n_patches).reshape(B * C, n_patches)
            patches = torch.where(mask.unsqueeze(-1), self.mask_token, patches)

        tokens = self.encoder(patches)                                   # [B*C, N, D]
        recon = self.decoder(tokens).reshape(B, C, T).permute(0, 2, 1)   # [B, T, C]

        channel_summary = tokens.reshape(B, C, n_patches, -1).mean(dim=2)   # Eq. 1, [B, C, D]
        mixed = self.feature_mixer(self.feature_norm(channel_summary))      # [B, 8, D]
        z = self.latent_proj(mixed.flatten(start_dim=1))                    # [B, latent]
        return z, recon


def trial_means(z_windows, windows_per_trial):
    """Average consecutive window embeddings into one embedding per trial (Eq. 2)."""
    out, start = [], 0
    for n in windows_per_trial:
        out.append(z_windows[start:start + n].mean(dim=0))
        start += n
    if start != z_windows.size(0):
        raise ValueError("Window counts do not match the number of embeddings.")
    return torch.stack(out, dim=0)
