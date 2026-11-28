"""Trial dataset, batching of complete trials, and per-fold robust scaling.

Sections 2.1 (scaling), 2.2.3 (complete-trial mini-batches) and 2.5.1 (LOUO).
"""

from __future__ import annotations

import glob
import os

import h5py
import numpy as np
import torch
from sklearn.preprocessing import RobustScaler
from torch.utils.data import Dataset

# Channel indices left unscaled by the robust scaler.
UNSCALED_CHANNELS = (10, 11, 12, 13, 43, 44, 45, 46, 76, 77, 78, 79, 109, 110, 111, 112)


def _normalise_person(value) -> str:
    return str(value).replace("_", "-").strip().lower()


class TrialWindowDataset(Dataset):
    """All windows of one trial per item, read from ``*_logs.h5`` files.

    ``metadata`` (optional) supplies a GRS total per (participant, trial); it is
    stored alongside the embeddings but never used for training.
    """

    def __init__(self, window_dir, metadata=None, metadata_cols=("Participant", "Trail", "osat")):
        self.trials_data = []
        self.persons = []

        grs_lookup = {}
        if metadata is not None:
            person_col, trial_col, score_col = metadata_cols
            for _, row in metadata.iterrows():
                grs_lookup[(_normalise_person(row[person_col]), int(row[trial_col]))] = float(row[score_col])

        files = {}
        for path in sorted(glob.glob(os.path.join(str(window_dir), "*_logs.h5"))):
            with h5py.File(path, "r") as handle:
                key = (_normalise_person(handle.attrs.get("person", "")), int(handle.attrs.get("trial", 0)))
            files[key] = path
        if not files:
            raise FileNotFoundError(f"No *_logs.h5 window files in {window_dir}")

        with h5py.File(next(iter(files.values())), "r") as handle:
            _, self.context_len, self.n_features = handle["logs"].shape

        for key in sorted(files):
            with h5py.File(files[key], "r") as handle:
                person = str(handle.attrs.get("person", ""))
                trial_num = int(handle.attrs.get("trial", 0))
                windows = handle["logs"][:]
            self.trials_data.append({
                "kin_clips": windows,
                "person": person,
                "osats": grs_lookup.get(key, np.nan),
                "trial_num": trial_num,
            })
            self.persons.append(person)
        self._raw_windows = [np.copy(trial["kin_clips"]) for trial in self.trials_data]

    def __len__(self):
        return len(self.trials_data)

    def get_persons(self):
        return self.persons

    def __getitem__(self, idx):
        trial = self.trials_data[idx]
        return {
            "kin_clips": torch.from_numpy(trial["kin_clips"]).float(),
            "osats_score": torch.tensor(trial["osats"], dtype=torch.float),
            "person": trial["person"],
            "trial_num": trial["trial_num"],
        }


def trial_list_collate(batch):
    """Keep each trial's windows as a separate tensor so trial membership is preserved."""
    return {
        "kin_clips": [item["kin_clips"] for item in batch],
        "osats_score": torch.stack([item["osats_score"] for item in batch]),
        "persons": [item["person"] for item in batch],
        "trials": [item["trial_num"] for item in batch],
    }


def louo_split_and_scale(dataset: TrialWindowDataset, held_out_person):
    """Split by surgeon and robust-scale every trial with training-surgeon statistics.

    The scaler (median / IQR) is fitted on the pooled window samples of the
    training surgeons and applied unchanged to training and held-out trials.
    The scaled windows replace ``dataset.trials_data[i]["kin_clips"]``; the raw
    windows are kept so each fold starts from unscaled data.
    """
    persons = np.array(dataset.get_persons())
    n_features = dataset.n_features
    train_idx = [i for i, p in enumerate(persons) if p != held_out_person]
    test_idx = [i for i, p in enumerate(persons) if p == held_out_person]
    scaled_cols = [c for c in range(n_features) if c not in UNSCALED_CHANNELS]

    scaler = RobustScaler()
    pooled = np.concatenate([dataset._raw_windows[i] for i in train_idx], axis=0).reshape(-1, n_features)
    scaler.fit(pooled[:, scaled_cols])

    for i in train_idx + test_idx:
        shape = dataset._raw_windows[i].shape
        flat = np.copy(dataset._raw_windows[i]).reshape(-1, n_features)
        flat[:, scaled_cols] = scaler.transform(flat[:, scaled_cols])
        dataset.trials_data[i]["kin_clips"] = flat.reshape(shape)
    return train_idx, test_idx
