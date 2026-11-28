"""Unit tests for the comparators on small synthetic data."""

import math
import pickle
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from jigsaws_kinclust.comparators import (DURATION, STAT_PCA, STAT_UMAP_CUSTOM_NN,  # noqa: E402
                                          WINDOW_PCA_20S, run_comparator)
from jigsaws_kinclust.comparators.common import (custom_umap_neighbours, pca_components,  # noqa: E402
                                                 umap_components)
from jigsaws_kinclust.comparators.duration import standardise_with_train  # noqa: E402
from jigsaws_kinclust.comparators.stat_features import (build_stat_features,  # noqa: E402
                                                        quaternions_to_rotvec, trial_descriptor,
                                                        translational_ldlj)
from jigsaws_kinclust.comparators.window_projection import flatten_windows  # noqa: E402
from jigsaws_kinclust.metadata import GRS_ITEMS  # noqa: E402
from jigsaws_kinclust.paths import Paths  # noqa: E402

NPZ_KEYS = {"post_train_feats", "train_osats", "train_persons", "train_trials", "post_test_feats",
            "test_osats", "test_persons", "test_trials", "repetition", "seed", "fold_index",
            "held_out_entity"}
PERSONS = ("B", "C", "D", "E")
TRIALS = (1, 2, 3)


# --------------------------------------------------------------------------- descriptors

def test_descriptor_values():
    values = np.arange(1, 101, dtype=float)
    frame = pd.DataFrame({"a": values, "b": 2 * values})
    d = trial_descriptor(frame)
    assert d.shape == (6,)
    np.testing.assert_allclose(d[:2], [50.5, 101.0])
    np.testing.assert_allclose(d[2:4], [np.std(values), 2 * np.std(values)])  # ddof=0
    span = np.percentile(values, 95) - np.percentile(values, 5)
    np.testing.assert_allclose(d[4:], [span, 2 * span])


def test_descriptor_rejects_non_finite():
    with pytest.raises(ValueError):
        trial_descriptor(pd.DataFrame({"a": [1.0, np.nan]}))


def test_rotvec_is_quaternion_sign_invariant():
    rng = np.random.default_rng(0)
    q = rng.normal(size=(20, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    cols = ["L_quat_x", "L_quat_y", "L_quat_z", "L_quat_w"]
    a = quaternions_to_rotvec(pd.DataFrame(q, columns=cols).assign(other=1.0))
    b = quaternions_to_rotvec(pd.DataFrame(-q, columns=cols).assign(other=1.0))
    assert list(a.columns) == ["other", "L_rotvec_x", "L_rotvec_y", "L_rotvec_z"]
    np.testing.assert_allclose(a.values, b.values, atol=1e-12)
    assert np.linalg.norm(a[["L_rotvec_x", "L_rotvec_y", "L_rotvec_z"]].values, axis=1).max() <= math.pi + 1e-12


def test_ldlj_known_signal():
    # Constant jerk magnitude j over T = 10 s with peak speed v:
    # LDLJ = -ln(T^3 / v^2 * j^2 * T).
    n, rate, v, j = 300, 30.0, 2.0, 0.5
    vel = np.full(n, v)
    jerk = np.full(n, j)
    T = n / rate
    assert translational_ldlj(vel, jerk, rate) == pytest.approx(-math.log(T ** 4 * j ** 2 / v ** 2))
    assert translational_ldlj(np.zeros(n), jerk, rate) == 0.0  # degenerate fallback


def test_dimension_caps():
    assert pca_components(34, 390) == 32
    assert pca_components(10, 390) == 9
    assert pca_components(100, 5) == 5
    assert umap_components(34, 390) == 32
    assert umap_components(20, 390) == 18
    assert umap_components(3, 390) == 2
    assert custom_umap_neighbours(34) == 6
    assert custom_umap_neighbours(90) == 10
    assert custom_umap_neighbours(3) == 2


def test_duration_uses_train_statistics_only():
    X_tr = np.array([[10.0], [20.0], [30.0]])
    X_te = np.array([[1000.0]])
    Z_tr, Z_te = standardise_with_train(X_tr, X_te)
    np.testing.assert_allclose(Z_tr.mean(), 0.0, atol=1e-12)
    np.testing.assert_allclose(Z_tr.std(), 1.0)
    np.testing.assert_allclose(Z_te, (1000.0 - 20.0) / np.std([10.0, 20.0, 30.0]))


def test_flatten_is_time_major():
    w = np.arange(2 * 3 * 4).reshape(2, 3, 4)
    np.testing.assert_array_equal(flatten_windows(w)[0, :4], w[0, 0])


# --------------------------------------------------------------------------- end to end

def _quat(n, rng):
    q = rng.normal(size=(n, 4))
    return q / np.linalg.norm(q, axis=1, keepdims=True)


@pytest.fixture
def synthetic_root(tmp_path):
    rng = np.random.default_rng(1)
    paths = Paths.from_root(tmp_path)
    paths.kinematics.mkdir(parents=True)
    trans = paths.transcription_dir("SuturingF")
    trans.mkdir(parents=True)
    paths.metadata.mkdir(parents=True)
    frames, meta = [], []
    for p_i, person in enumerate(PERSONS):
        parts = []
        for trial in TRIALS:
            n = 60 + 30 * p_i + 10 * trial
            q = _quat(n, rng)
            parts.append(pd.DataFrame({
                "x": rng.normal(size=n), "y": rng.normal(size=n) * (1 + p_i),
                "L_quat_x": q[:, 0], "L_quat_y": q[:, 1], "L_quat_z": q[:, 2], "L_quat_w": q[:, 3],
                "L_Vel_Mag": rng.random(n) + 0.1, "L_Jerk_Mag": rng.random(n) + 0.1,
                "par": person, "label": "0", "Trial": trial}))
            if not (person == "E" and trial == 3):  # one untranscribed trial is dropped
                (trans / f"Suturing_{person}{trial:03d}.txt").write_text("0 10 G1\n")
            meta.append({"Participant": person, "Trail": trial, "Labels": "Novice",
                         **{k: 1.0 + p_i for k in GRS_ITEMS}})
        frames.append(pd.concat(parts, ignore_index=True))
    with open(paths.kinematics / "SuturingF.pkl", "wb") as handle:
        pickle.dump(frames, handle)
    pd.DataFrame(meta).to_csv(paths.metadata / "C_Suturing.csv")

    window_dir = paths.window_dir("SuturingF", 20)
    window_dir.mkdir(parents=True)
    for person in PERSONS:
        for trial in TRIALS:
            with h5py.File(window_dir / f"{person}_0_trial{trial}_logs.h5", "w") as out:
                out.create_dataset("logs", data=rng.normal(size=(5, 8, 6)).astype("float32"))
                out.attrs["person"] = person
                out.attrs["trial"] = str(trial)
    return paths


def _load_runs(out_dir):
    return [np.load(out_dir / f"clustering_outputs_run{i}.npz") for i in range(len(list(out_dir.glob("*.npz"))))]


@pytest.mark.parametrize("method", [STAT_PCA, DURATION])
def test_trial_level_outputs(synthetic_root, method):
    out_dir = Path(run_comparator(synthetic_root, "SuturingF", method, seeds=(7, 8), log=lambda *a: None))
    runs = _load_runs(out_dir)
    assert len(runs) == 2 * len(PERSONS)
    for i, run in enumerate(runs):
        assert set(run.files) == NPZ_KEYS
        assert int(run["repetition"]) == i // len(PERSONS)
        assert int(run["seed"]) == (7, 8)[i // len(PERSONS)]
        assert str(run["held_out_entity"]) == PERSONS[i % len(PERSONS)]
        assert set(run["test_persons"]) == {PERSONS[i % len(PERSONS)]}
        n_train = len(run["train_trials"])
        assert n_train + len(run["test_trials"]) == 11  # E003 has no transcription
        if method == DURATION:
            assert run["post_train_feats"].shape == (n_train, 1)
            np.testing.assert_allclose(run["post_train_feats"].mean(), 0.0, atol=1e-12)
            np.testing.assert_allclose(run["post_train_feats"].std(), 1.0)
        else:
            # 4 channels after quaternion -> rotvec: x, y, 2 Mag + 3 rotvec = 7 x 3 = 21 features
            assert run["post_train_feats"].shape == (n_train, pca_components(n_train, 21))
    # Deterministic: repetitions are identical.
    np.testing.assert_allclose(runs[0]["post_test_feats"], runs[len(PERSONS)]["post_test_feats"])


def test_stat_ldlj_adds_one_value_per_manipulator(synthetic_root):
    from jigsaws_kinclust.comparators.common import load_trial_tables
    tables = load_trial_tables(synthetic_root, "SuturingF")
    assert build_stat_features(tables).shape == (11, 21)
    assert build_stat_features(tables, include_ldlj=True).shape == (11, 22)


def test_stat_umap_custom_nn_runs(synthetic_root):
    pytest.importorskip("umap")
    out_dir = Path(run_comparator(synthetic_root, "SuturingF", STAT_UMAP_CUSTOM_NN, seeds=(3,),
                                  log=lambda *a: None))
    run = np.load(out_dir / "clustering_outputs_run0.npz")
    n_train = len(run["train_trials"])
    assert run["post_train_feats"].shape == (n_train, umap_components(n_train, 21))


def test_window_pca_outputs(synthetic_root):
    out_dir = Path(run_comparator(synthetic_root, "SuturingF", WINDOW_PCA_20S, seeds=(5,),
                                  log=lambda *a: None))
    runs = _load_runs(out_dir)
    assert len(runs) == len(PERSONS)
    for run in runs:
        assert set(run.files) == NPZ_KEYS
        assert run["post_train_feats"].shape == (9, 32)  # 9 train trials x 45 windows >= 32
        assert run["post_test_feats"].shape == (3, 32)
        assert np.isfinite(run["train_osats"]).all()
