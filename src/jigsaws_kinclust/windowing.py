"""Fixed-length window extraction (Section 2.1, Data Preprocessing).

Each trial's 134-channel table is resampled onto a uniform 30 Hz grid and cut
into consecutive non-overlapping windows. A terminal remainder of at least
``frac`` x window samples adds one more window taken from the trial's final
samples. Windows are written to one HDF5 file per trial.

The ``<Task>F.pkl`` tables are written by ``kinematics.py`` (scripts/build_kinematics.py).
"""

from __future__ import annotations

import glob
import math
import os
import pickle
import re
import shutil

import h5py
import numpy as np
from tqdm import tqdm

from .paths import TASKS, Paths, base_task_name

PERSONS = ("B", "C", "D", "E", "F", "G", "H", "I")
EXPERIENCE_CATEGORIES = ("0", "1", "2")  # novice, intermediate, expert
METADATA_COLUMNS = ["Timestamp", "par", "label", "Trial", "Task"]
FRAME_RATE_HZ = 30.0
SAMPLES_MULTIPLE = 16
TERMINAL_WINDOW_FRACTION = 0.99
# Trial-number offsets that keep trial ids unique in the integrated task set.
INTEGRATED_TRIAL_OFFSETS = {"Knot_TyingF": 0, "Needle_PassingF": 5, "SuturingF": 10}


def window_samples(seconds: float, rate_hz: float = FRAME_RATE_HZ) -> int:
    """Window length in samples, rounded up to a multiple of 16 (20 s -> 608, 10 s -> 304)."""
    return int(math.ceil(seconds * rate_hz / SAMPLES_MULTIPLE) * SAMPLES_MULTIPLE)


def has_transcription(transcription_dir, task_name, person, trial_id, total_samples) -> bool:
    """True if the trial's JIGSAWS transcription file holds at least one valid gesture line."""
    try:
        filename = f"{task_name}_{person}{int(float(trial_id)):03d}.txt"
    except ValueError:
        filename = f"{task_name}_{person}{trial_id}.txt"
    path = os.path.join(transcription_dir, filename)
    if not os.path.exists(path):
        return False
    with open(path, "r") as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) >= 3:
                try:
                    int(parts[0])
                    int(parts[1])
                    float(parts[2].upper().replace("G", ""))
                    return True
                except ValueError:
                    continue
    return False


def trial_windows(feature_values, timestamps, window_len, frac=TERMINAL_WINDOW_FRACTION,
                  rate_hz=FRAME_RATE_HZ):
    """Resample one trial to ``rate_hz`` and return its windows ``[n_windows, window_len, C]``.

    Returns ``None`` when the trial is shorter than one window.
    """
    total_samples = len(feature_values)
    if timestamps is not None and len(timestamps) > 1:
        duration = timestamps[-1] - timestamps[0]
        n_samples = int(np.floor(duration * rate_hz)) + 1
    else:
        timestamps = np.arange(total_samples) / float(rate_hz)
        n_samples = round(total_samples / rate_hz * rate_hz)
    if n_samples == 0 or n_samples < window_len:
        return None

    grid = np.linspace(timestamps[0], timestamps[-1], n_samples)
    resampled = np.zeros((n_samples, feature_values.shape[1]), dtype=np.float32)
    for column in range(feature_values.shape[1]):
        resampled[:, column] = np.interp(grid, timestamps, feature_values[:, column])

    starts = list(range(0, n_samples - window_len + 1, window_len))
    windows = [resampled[s:s + window_len] for s in starts]
    leftover = n_samples - (starts[-1] + window_len)
    if leftover >= int(frac * window_len):
        windows.append(resampled[-window_len:])

    clips = np.stack(windows)
    return np.where(np.isnan(clips), 0, clips)


def write_task_windows(paths: Paths, task: str, seconds: float) -> int:
    """Window every transcribed trial of ``task`` into ``paths.window_dir(task, seconds)``.

    Returns the number of trials written.
    """
    window_len = window_samples(seconds)
    output_dir = paths.window_dir(task, seconds)
    os.makedirs(output_dir, exist_ok=True)
    gesture_task = base_task_name(task)
    transcription_dir = str(paths.transcription_dir(task))

    with open(paths.kinematics / f"{task}.pkl", "rb") as handle:
        trial_tables = pickle.load(handle)

    n_written = 0
    for person in tqdm(PERSONS, desc=f"Windowing {task}"):
        for category in EXPERIENCE_CATEGORIES:
            for table in trial_tables:
                table_person = str(table["par"].iloc[0])
                table_label = str(table["label"].iloc[0])
                if person not in table_person or category != table_label:
                    continue
                groups = table.groupby("Trial") if "Trial" in table.columns else [("0", table)]
                for trial_id, trial_df in groups:
                    timestamps = (trial_df["Timestamp"].values.astype(float)
                                  if "Timestamp" in trial_df.columns else None)
                    features = trial_df.drop(columns=METADATA_COLUMNS, errors="ignore").values
                    # Trials without gesture transcriptions are not windowed.
                    if not has_transcription(transcription_dir, gesture_task, person,
                                              trial_id, len(features)):
                        tqdm.write(f"[skip] {person} {category} trial {trial_id}: no transcription")
                        continue
                    clips = trial_windows(features, timestamps, window_len)
                    if clips is None:
                        continue
                    h5_path = os.path.join(output_dir, f"{person}_{category}_trial{trial_id}_logs.h5")
                    with h5py.File(h5_path, "w") as out:
                        out.create_dataset("logs", data=clips, dtype="float32")
                        out.attrs["task_name"] = task
                        out.attrs["person"] = person
                        out.attrs["category"] = category
                        out.attrs["trial"] = str(trial_id)
                        out.attrs["num_windows"] = clips.shape[0]
                        out.attrs["samples_per_window"] = window_len
                    n_written += 1
    return n_written


def write_integrated_windows(paths: Paths, seconds: float, target_task: str = "ConcatF") -> int:
    """Copy the three task folders into one, shifting trial numbers by 0/5/10."""
    target_dir = paths.window_dir(target_task, seconds)
    os.makedirs(target_dir, exist_ok=True)
    n_copied = 0
    for task in TASKS:
        offset = INTEGRATED_TRIAL_OFFSETS[task]
        for path in sorted(glob.glob(os.path.join(paths.window_dir(task, seconds), "*.h5"))):
            match = re.match(r"([A-Za-z0-9]+)_([A-Za-z0-9]+)_trial(\d+)_logs\.h5", os.path.basename(path))
            if not match:
                continue
            person, category, trial = match.group(1), match.group(2), int(match.group(3))
            new_path = os.path.join(target_dir, f"{person}_{category}_trial{trial + offset}_logs.h5")
            shutil.copy2(path, new_path)
            with h5py.File(new_path, "r+") as handle:
                handle.attrs["trial"] = str(trial + offset)
            n_copied += 1
    return n_copied


def prepare_windows(paths: Paths, task: str, seconds: float, overwrite: bool = False) -> None:
    """Create the window files for ``task`` (or all three tasks for ``ConcatF``) if missing."""
    sources = TASKS if task.startswith("Concat") else (task,)
    for source in sources:
        if overwrite or not paths.window_dir(source, seconds).exists():
            write_task_windows(paths, source, seconds)
    if task.startswith("Concat") and (overwrite or not paths.window_dir(task, seconds).exists()):
        write_integrated_windows(paths, seconds, task)
