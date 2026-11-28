"""Small synthetic checks of the common evaluation (Section 2.5)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from jigsaws_kinclust.evaluation.affinity import (expert_score, inverse_distance_affinities,  # noqa: E402
                                                  k2_expert_scores)
from jigsaws_kinclust.evaluation.alignment import align_k2, align_k3, apply_mapping  # noqa: E402
from jigsaws_kinclust.evaluation.consensus import consensus_matrix, stability, surgeon_stability  # noqa: E402
from jigsaws_kinclust.evaluation.io import Fold, canonical_task  # noqa: E402
from jigsaws_kinclust.evaluation.metrics import k2_agreement, run_metrics  # noqa: E402
from jigsaws_kinclust.evaluation.pipeline import evaluate_fold  # noqa: E402
from jigsaws_kinclust.evaluation.profiles import surgeon_profiles  # noqa: E402


# ---------------------------------------------------------------- alignment

def test_align_k2_ignores_intermediates():
    y = np.array([0, 0, 0, 2, 2, 1, 1, 1, 1, 1])
    clusters = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])  # intermediates would favour another mapping
    assert align_k2(y, clusters) == {1: 0, 0: 2}


def test_align_k3_is_one_to_one():
    y = np.array([0, 0, 1, 1, 2, 2, 2])
    clusters = np.array([2, 2, 0, 0, 1, 1, 0])
    mapping = align_k3(y, clusters)
    assert mapping == {2: 0, 0: 1, 1: 2}
    assert list(apply_mapping([0, 1, 2, 5], mapping)) == [1, 2, 0, -1]


# ---------------------------------------------------------------- affinity

def test_affinity_eq11_and_exact_match():
    centers = np.array([[0.0, 0.0], [3.0, 0.0]])
    Z = np.array([[1.0, 0.0], [0.0, 0.0], [1.5, 0.0]])
    a = inverse_distance_affinities(Z, centers)
    np.testing.assert_allclose(a.sum(axis=1), 1.0)
    np.testing.assert_allclose(a[0], [(1 / 1) / (1 / 1 + 1 / 2), (1 / 2) / (1 / 1 + 1 / 2)])
    np.testing.assert_allclose(a[1], [1.0, 0.0])  # exact centroid match
    np.testing.assert_allclose(a[2], [0.5, 0.5])


def test_expert_score_equals_expert_affinity():
    centers = np.array([[0.0, 0.0], [4.0, 0.0]])
    mapping = {0: 2, 1: 0}  # cluster 0 is expert-aligned
    Z = np.array([[1.0, 0.0], [0.0, 0.0], [4.0, 0.0], [2.0, 0.0]])
    s = k2_expert_scores(Z, centers, mapping)
    a = inverse_distance_affinities(Z, centers)
    np.testing.assert_allclose(s, a[:, 0])
    assert s[1] == 1.0 and s[2] == 0.0 and s[3] == 0.5
    assert (s >= 0.5).tolist() == [True, True, False, True]
    assert expert_score(np.array([0.0]), np.array([0.0]))[0] == 0.5


# ---------------------------------------------------------------- stability / consensus

def test_stability_values():
    assert stability([2, 2, 2, 2, 2]) == pytest.approx(1.0)
    assert round(stability([2, 2, 2, 2, 0]), 3) == 0.278
    assert round(stability([2, 2, 2, 0, 0]), 3) == 0.029
    assert np.isnan(stability([2]))


def test_surgeon_stability_modal_and_mean_can_disagree():
    profiles = pd.DataFrame({"Method": "m", "Subject": "B", "Run": range(5),
                             "Evidence_Source": "All tasks", "Profile": [0.51, 0.52, 0.55, 0.1, 0.1]})
    row = surgeon_stability(profiles).iloc[0]
    assert row["Modal_Assignment"] == 2 and row["Mean_Profile"] < 0.5
    assert round(row["Stability"], 3) == 0.029


def test_consensus_matrix():
    trials = pd.DataFrame({"Trial_ID": ["a", "b", "c"] * 2, "Run": [0, 0, 0, 1, 1, 1],
                           "K2_Assignment": [0, 0, 2, 0, 2, 2]})
    mat, n = consensus_matrix(trials, "K2_Assignment")
    assert n == 2
    np.testing.assert_allclose(mat.values, [[1, 0.5, 0], [0.5, 1, 0.5], [0, 0.5, 1]])


# ---------------------------------------------------------------- profiles

def _trial_rows(subject, task, folder, run, scores):
    return [{"Method": "m", "Folder_Task": folder, "Trial_Task": task, "Subject": subject,
             "Run": run, "Score": s} for s in scores]


def test_profiles_two_step_average_and_missing_task():
    rows = (_trial_rows("B", "SuturingF", "ConcatF", 0, [0.9, 0.9, 0.9, 0.9])
            + _trial_rows("B", "Knot_TyingF", "ConcatF", 0, [0.1])
            + _trial_rows("B", "Needle_PassingF", "ConcatF", 0, [0.5])
            + _trial_rows("G", "SuturingF", "ConcatF", 0, [0.8])
            + _trial_rows("G", "Knot_TyingF", "ConcatF", 0, [0.6])
            + _trial_rows("G", "SuturingF", "SuturingF", 0, [0.7, 0.9]))
    p = surgeon_profiles(pd.DataFrame(rows), "m").set_index(["Subject", "Evidence_Source"])["Profile"]
    assert p[("B", "All tasks")] == pytest.approx((0.9 + 0.1 + 0.5) / 3)  # equal task weights
    assert p[("B", "All - NP")] == pytest.approx((0.9 + 0.1) / 2)
    assert ("G", "All tasks") not in p.index            # needle passing missing -> no profile
    assert ("G", "All - SU") not in p.index
    assert p[("G", "All - NP")] == pytest.approx(0.7)
    assert p[("G", "SU only")] == pytest.approx(0.8)


# ---------------------------------------------------------------- metrics and one fold end to end

def test_k2_agreement_perfect_and_inverted():
    true = np.array([0, 0, 2, 2, 1])
    assert k2_agreement(true, [0, 0, 2, 2, 0]) == pytest.approx((1.0, 1.0, 1.0))
    ari, nmi, bacc = k2_agreement(true, [2, 2, 0, 0, 0])
    assert ari == pytest.approx(1.0) and bacc == 0.0


def test_evaluate_fold_and_run_metrics():
    rng = np.random.default_rng(0)
    centres = {0: [0.0, 0.0], 1: [5.0, 0.0], 2: [10.0, 0.0]}

    def make(subjects):
        Z, rows = [], []
        for subject, skill in subjects:
            for t in range(4):
                Z.append(np.array(centres[skill]) + rng.normal(0, 0.3, 2))
                rows.append({"Trial_ID": f"SuturingF::{subject}::{t}", "Source_Trial_ID": str(t),
                             "Subject": subject, "Trial_Task": "SuturingF", "Skill": skill})
        return np.array(Z, dtype=np.float32), pd.DataFrame(rows)

    Ztr, mtr = make([("B", 0), ("C", 1), ("D", 2), ("G", 0), ("E", 2)])
    Zte, mte = make([("H", 0), ("I", 2)])
    out = evaluate_fold(Fold(Ztr, mtr, Zte, mte, run=0, fold="fold0", source="x"))
    assert (out["K3_Assignment"] == out["True_Skill"]).all()
    assert (out.loc[out.True_Skill == 0, "K2_Assignment"] == 0).all()
    assert (out.loc[out.True_Skill == 2, "K2_Assignment"] == 2).all()
    assert ((out["Score"] >= 0.5) == (out["K2_Assignment"] == 2)).all()
    out.insert(0, "Method", "m")
    out.insert(1, "Folder_Task", "SuturingF")
    m = run_metrics(out).iloc[0]
    assert m["K2_ARI"] == pytest.approx(1.0) and m["K2_BACC"] == pytest.approx(1.0)


def test_canonical_task():
    assert canonical_task("Needle passing") == "Needle_PassingF"
    assert canonical_task("Knot_Tying") == "Knot_TyingF"
    assert canonical_task("SU") == "SuturingF"
    assert canonical_task("ConcatF") == "ConcatF"
    assert canonical_task("") is None
