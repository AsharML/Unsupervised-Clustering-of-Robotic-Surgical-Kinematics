import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from jigsaws_kinclust import kinematics as K


def _raw_trial(n=50, seed=0):
    rng = np.random.default_rng(seed)
    blocks = []
    for _ in K.MANIPULATORS:
        pos = rng.normal(size=(n, 3))
        rot = Rotation.from_rotvec(np.cumsum(rng.normal(scale=0.05, size=(n, 3)), axis=0)).as_matrix()
        vel = rng.normal(size=(n, 3))
        rot_vel = rng.normal(size=(n, 3))
        grip = rng.normal(size=(n, 1))
        blocks.append(np.hstack([pos, rot.reshape(n, 9), vel, rot_vel, grip]))
    frame = pd.DataFrame(np.hstack(blocks), columns=K.raw_column_names())
    frame["par"], frame["Trial"], frame["label"] = "D", 1, 2
    return frame, rot


def test_column_counts():
    assert len(K.raw_column_names()) == 76
    cols = K.feature_columns()
    assert len(cols) == 134 and len(set(cols)) == 134


def test_raw_order_follows_jigsaws_readme():
    names = K.raw_column_names()
    assert names[3:12] == [f"L_R_{r}{c}" for r in range(1, 4) for c in range(1, 4)]
    assert names[12:15] == ["L_Vel_x", "L_Vel_y", "L_Vel_z"]
    assert names[18] == "L_AngV" and names[19] == "R_pos_x" and names[38] == "PSM1_pos_x"


def test_derive_features_values():
    raw, last_rot = _raw_trial()
    out = K.derive_features(raw)
    assert list(out.columns) == K.feature_columns() + list(K.METADATA_COLUMNS)
    assert len(out) == len(raw) - 2
    # Velocity is copied through; acceleration is the 30 Hz difference.
    np.testing.assert_allclose(out["L_Vel_x"], raw["L_Vel_x"].iloc[2:])
    np.testing.assert_allclose(out["L_Acc_x"], np.diff(raw["L_Vel_x"])[1:] * 30)
    # Quaternions reproduce the stored rotation (PSM2 is the last block generated).
    q = out[[f"PSM2_quat_{c}" for c in "xyzw"]].to_numpy()
    np.testing.assert_allclose(Rotation.from_quat(q).as_matrix(), last_rot[2:], atol=1e-10)
    assert (np.einsum("ij,ij->i", q[1:], q[:-1]) >= 0).all()
    assert (out["label"] == 2).all()


def test_turn_angle_zero_speed():
    v = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 0], [0, 0, 1.0]])
    a = K.turn_angles(v)
    assert np.isnan(a[0]) and np.isclose(a[1], np.pi / 2) and a[2] == 0 and a[3] == 0
