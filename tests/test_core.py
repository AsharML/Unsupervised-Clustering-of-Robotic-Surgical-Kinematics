import math

import numpy as np
import pytest
import torch

from jigsaws_kinclust.losses import (dec_loss, dec_targets, temporal_consistency_loss,
                                     variance_loss)
from jigsaws_kinclust.model import KinematicPatchModel, ModelConfig, trial_means
from jigsaws_kinclust.training import VARIANTS, variant_config
from jigsaws_kinclust.windowing import trial_windows, window_samples


def test_window_lengths_match_methods():
    assert window_samples(20) == 608
    assert window_samples(10) == 304


def test_terminal_window_rule():
    channels = 3
    # 2 full windows of 16 plus a remainder of 15 (>= int(0.9 * 16) = 14): one extra window.
    values = np.arange(47 * channels, dtype=float).reshape(47, channels)
    clips = trial_windows(values, None, 16, frac=0.9)
    assert clips.shape == (3, 16, channels)
    np.testing.assert_array_equal(clips[-1], values[-16:].astype(np.float32))
    # A remainder of 5 is discarded.
    assert trial_windows(values[:37], None, 16, frac=0.9).shape[0] == 2
    # Shorter than one window: no windows.
    assert trial_windows(values[:10], None, 16) is None


def test_model_shapes_and_eval_mode_is_deterministic():
    torch.manual_seed(0)
    cfg = ModelConfig(n_features=5)
    model = KinematicPatchModel(cfg)
    x = torch.randn(4, 64, 5)
    z, recon = model(x)
    assert z.shape == (4, 32) and recon.shape == x.shape
    model.eval()
    z1, _ = model(x)
    z2, _ = model(x)
    torch.testing.assert_close(z1, z2)


def test_channel_independence_of_tokens():
    """Changing one channel must not change another channel's encoded tokens."""
    torch.manual_seed(0)
    model = KinematicPatchModel(ModelConfig(n_features=3, mask_ratio=0.0)).eval()
    x = torch.randn(1, 32, 3)
    y = x.clone()
    y[..., 2] += 5.0
    tok = lambda t: model.encoder(t.permute(0, 2, 1).reshape(3, 4, 8))
    torch.testing.assert_close(tok(x)[0], tok(y)[0])


def test_trial_means():
    z = torch.arange(10.0).reshape(5, 2)
    out = trial_means(z, [2, 3])
    torch.testing.assert_close(out, torch.tensor([[1.0, 2.0], [6.0, 7.0]]))
    with pytest.raises(ValueError):
        trial_means(z, [2, 2])


def test_temporal_consistency_weights_trials_equally():
    z = torch.tensor([[0.0], [1.0], [5.0], [5.0], [5.0], [9.0]])
    # Trial 1: mean sq diff 1.0; trial 2: 0.0; trial 3 has one window and is ignored.
    assert temporal_consistency_loss(z, [2, 3, 1]).item() == pytest.approx(0.5)
    assert temporal_consistency_loss(z[:1], [1]).item() == 0.0


def test_variance_loss_hinge():
    z = torch.tensor([[0.0, 0.0], [2.0, 0.0]])
    std = math.sqrt(1.0 + 1e-4), math.sqrt(1e-4)
    expected = (max(0.0, 1 - std[0]) + (1 - std[1])) / 2
    assert variance_loss(z).item() == pytest.approx(expected)
    assert variance_loss(z[:1]).item() == 0.0


def test_dec_targets_rows_sum_to_one_and_loss_zero_at_target():
    q = torch.tensor([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]])
    p = dec_targets(q, q.sum(0))
    torch.testing.assert_close(p.sum(1), torch.ones(2))
    assert dec_loss(p, p).item() == pytest.approx(0.0, abs=1e-7)


def test_variants():
    assert set(VARIANTS) == {"full", "no_dec", "no_tcl", "no_vcreg", "no_mask"}
    full = variant_config("full")
    assert (full.lambda_reconstruction, full.lambda_temporal, full.lambda_variance, full.lambda_dec) == (1, 100, 100, 100)
    assert (full.stage1_epochs, full.stage2_epochs, full.learning_rate, full.weight_decay) == (100, 200, 1e-3, 0.1)
    assert full.model.mask_ratio == 0.2
    assert variant_config("no_dec").lambda_dec == 0
    assert variant_config("no_tcl").lambda_temporal == 0
    assert variant_config("no_vcreg").lambda_variance == 0
    assert variant_config("no_mask").model.mask_ratio == 0
