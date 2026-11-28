"""Derived kinematic channels from the raw JIGSAWS kinematics (Table 1, Supplementary S1).

Each JIGSAWS kinematics file has 76 columns: four 19-value manipulator blocks
(master left, master right, slave left = PSM1, slave right = PSM2). Within a block
the order is position (3), rotation matrix (9, row-major), linear velocity (3),
rotational velocity (3) and gripper angle (1), as given in the JIGSAWS readme.

Per manipulator, 33 channels are derived:

* position (3), linear velocity (3), rotational velocity (3), gripper angle (1)
* sign-continuous unit quaternion (4) and turn angle between consecutive velocities (1)
* linear acceleration and jerk (3 + 3) with velocity/acceleration/jerk magnitudes (3)
* rotational acceleration and jerk (3 + 3) with their magnitudes (3)

Two inter-tool distances (master L-R, slave PSM1-PSM2) complete the 134 channels.
Accelerations and jerks are first and second differences at 30 Hz, so the first
two samples of every trial are dropped.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

AXES = ("x", "y", "z")
MANIPULATORS = ("L", "R", "PSM1", "PSM2")
PERSONS = ("B", "C", "D", "E", "F", "G", "H", "I")
TRIALS = range(1, 6)
# Self-reported experience: D, E expert (2); C, F intermediate (1); others novice (0).
EXPERIENCE_LABELS = {"D": 2, "E": 2, "C": 1, "F": 1}
SAMPLE_RATE_HZ = 30.0
SPEED_EPSILON = 1e-10
METADATA_COLUMNS = ("par", "Trial", "label")


def raw_column_names() -> list[str]:
    """The 76 JIGSAWS kinematic column names in file order."""
    names = []
    for m in MANIPULATORS:
        names += [f"{m}_pos_{a}" for a in AXES]
        names += [f"{m}_R_{r}{c}" for r in range(1, 4) for c in range(1, 4)]
        names += [f"{m}_Vel_{a}" for a in AXES]
        names += [f"{m}_RotV_{a}" for a in AXES]
        names.append(f"{m}_AngV")  # gripper angle (historical column name)
    return names


def feature_columns() -> list[str]:
    """The 134 derived channel names, in the order stored in ``<Task>F.pkl``."""
    columns = []
    for m in MANIPULATORS:
        columns += [f"{m}_pos_{a}" for a in AXES]
        columns += [f"{m}_Vel_{a}" for a in AXES]
        columns += [f"{m}_RotV_{a}" for a in AXES]
        columns.append(f"{m}_AngV")
        columns += [f"{m}_quat_{c}" for c in ("x", "y", "z", "w")]
        columns.append(f"{m}_Turn_Angle")
        columns += [f"{m}_Acc_{a}" for a in AXES]
        columns += [f"{m}_Jerk_{a}" for a in AXES]
        columns += [f"{m}_Vel_Mag", f"{m}_Acc_Mag", f"{m}_Jerk_Mag"]
        columns += [f"{m}_RotAcc_{a}" for a in AXES]
        columns += [f"{m}_RotJerk_{a}" for a in AXES]
        columns += [f"{m}_RotV_Mag", f"{m}_RotAcc_Mag", f"{m}_RotJerk_Mag"]
    columns += ["Master_Relative_Dist", "Slave_Relative_Dist"]
    return columns


def load_raw_trial(path, person: str, trial: int) -> pd.DataFrame:
    """Read one JIGSAWS kinematics file and attach ``par``, ``Trial`` and ``label``."""
    frame = pd.read_csv(path, sep=r"\s+", header=None, names=raw_column_names())
    frame["par"] = person
    frame["Trial"] = trial
    frame["label"] = EXPERIENCE_LABELS.get(person, 0)
    return frame


def load_raw_task(jigsaws_dir, task: str) -> list[pd.DataFrame]:
    """Load every available trial of ``task`` (e.g. ``"Suturing"``), ordered by person and trial."""
    folder = Path(jigsaws_dir) / task / task / "kinematics" / "AllGestures"
    trials = []
    for person in PERSONS:
        for trial in TRIALS:
            path = folder / f"{task}_{person}{trial:03d}.txt"
            if path.exists():
                trials.append(load_raw_trial(path, person, trial))
    if not trials:
        raise FileNotFoundError(f"No kinematics files found in {folder}")
    return trials


def continuous_quaternions(matrices: np.ndarray) -> np.ndarray:
    """Nearest proper rotations (SVD projection) as sign-continuous ``(x, y, z, w)`` quaternions."""
    u, _, vh = np.linalg.svd(matrices)
    rotations = u @ vh
    reflected = np.linalg.det(rotations) < 0.0
    if reflected.any():
        u = u.copy()
        u[reflected, :, -1] *= -1.0
        rotations[reflected] = u[reflected] @ vh[reflected]
    quaternions = Rotation.from_matrix(rotations).as_quat()
    for i in range(1, len(quaternions)):
        if np.dot(quaternions[i - 1], quaternions[i]) < 0.0:
            quaternions[i] *= -1.0
    return quaternions


def turn_angles(velocity: np.ndarray, eps: float = SPEED_EPSILON) -> np.ndarray:
    """Angle between consecutive velocity vectors; 0 when either speed is ~0, NaN at sample 0."""
    angles = np.full(len(velocity), np.nan)
    if len(velocity) < 2:
        return angles
    current, previous = velocity[1:], velocity[:-1]
    n_cur, n_prev = np.linalg.norm(current, axis=1), np.linalg.norm(previous, axis=1)
    valid = (n_cur > eps) & (n_prev > eps)
    tail = np.zeros(len(velocity) - 1)
    cosine = np.einsum("ij,ij->i", current[valid], previous[valid]) / (n_cur[valid] * n_prev[valid])
    tail[valid] = np.arccos(np.clip(cosine, -1.0, 1.0))
    angles[1:] = tail
    return angles


def derive_features(raw: pd.DataFrame, rate_hz: float = SAMPLE_RATE_HZ) -> pd.DataFrame:
    """Compute the 134 derived channels for one raw trial; metadata columns are kept."""
    dt = 1.0 / rate_hz
    out = {}
    for m in MANIPULATORS:
        pos = raw[[f"{m}_pos_{a}" for a in AXES]].to_numpy(np.float64)
        vel = raw[[f"{m}_Vel_{a}" for a in AXES]].to_numpy(np.float64)
        rot_vel = raw[[f"{m}_RotV_{a}" for a in AXES]].to_numpy(np.float64)
        matrices = raw[[f"{m}_R_{r}{c}" for r in range(1, 4) for c in range(1, 4)]] \
            .to_numpy(np.float64).reshape(-1, 3, 3)
        quat = continuous_quaternions(matrices)

        for i, a in enumerate(AXES):
            out[f"{m}_pos_{a}"] = pos[:, i]
        for i, a in enumerate(AXES):
            out[f"{m}_Vel_{a}"] = vel[:, i]
        for i, a in enumerate(AXES):
            out[f"{m}_RotV_{a}"] = rot_vel[:, i]
        out[f"{m}_AngV"] = raw[f"{m}_AngV"].to_numpy(np.float64)
        for i, c in enumerate(("x", "y", "z", "w")):
            out[f"{m}_quat_{c}"] = quat[:, i]
        out[f"{m}_Turn_Angle"] = turn_angles(vel)

        for v, name_v, name_a, name_j in ((vel, "Vel", "Acc", "Jerk"), (rot_vel, "RotV", "RotAcc", "RotJerk")):
            acc = np.full_like(v, np.nan)
            acc[1:] = np.diff(v, axis=0) / dt
            jerk = np.full_like(v, np.nan)
            jerk[1:] = np.diff(acc, axis=0) / dt
            for i, a in enumerate(AXES):
                out[f"{m}_{name_a}_{a}"] = acc[:, i]
                out[f"{m}_{name_j}_{a}"] = jerk[:, i]
            out[f"{m}_{name_v}_Mag"] = np.linalg.norm(v, axis=1)
            out[f"{m}_{name_a}_Mag"] = np.linalg.norm(acc, axis=1)
            out[f"{m}_{name_j}_Mag"] = np.linalg.norm(jerk, axis=1)

    def distance(a, b):
        return np.linalg.norm(raw[[f"{a}_pos_{x}" for x in AXES]].to_numpy(np.float64)
                              - raw[[f"{b}_pos_{x}" for x in AXES]].to_numpy(np.float64), axis=1)

    out["Master_Relative_Dist"] = distance("L", "R")
    out["Slave_Relative_Dist"] = distance("PSM1", "PSM2")

    columns = feature_columns()
    frame = pd.DataFrame({c: out[c] for c in columns}, index=raw.index)
    for c in METADATA_COLUMNS:
        if c in raw.columns:
            frame[c] = raw[c].to_numpy()
    frame = frame.dropna(subset=columns).reset_index(drop=True)
    if not np.isfinite(frame[columns].to_numpy()).all():
        raise ValueError("Derived features contain non-finite values.")
    return frame


def build_task_tables(jigsaws_dir, task: str) -> list[pd.DataFrame]:
    """Raw JIGSAWS trials of ``task`` -> list of 134-channel tables (one per trial)."""
    return [derive_features(raw) for raw in load_raw_task(jigsaws_dir, task)]
