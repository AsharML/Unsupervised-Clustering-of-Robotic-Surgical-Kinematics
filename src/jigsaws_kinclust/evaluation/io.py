"""Read fold outputs and attach experience labels and source tasks.

Experience labels come from the metadata tables (:func:`load_task_metadata`)
and are used only after clustering, for alignment and agreement (Section 2.5).
For the integrated (all-task) model the source task of each trial is taken
from the ``<split>_tasks`` array when present, otherwise from the ``Task``
column of the integrated metadata table (trial numbers are unique per
participant there).
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..paths import INTEGRATED_TASK, TASKS

SKILL_NAMES = {0: "Novice", 1: "Intermediate", 2: "Expert"}

# Fallback experience category per JIGSAWS surgeon, used only when a trial is
# missing from the metadata table.
SKILL_BY_SUBJECT = {"B": 0, "G": 0, "H": 0, "I": 0, "C": 1, "F": 1, "D": 2, "E": 2}

# Trials removed from every table after clustering (they still contribute to
# training-fold centroid fitting, as in the original analysis).
EXCLUDED_TRIAL_IDS = ["SuturingF::H::12"]

REQUIRED_ARRAYS = {"post_train_feats", "post_test_feats", "train_persons",
                   "test_persons", "train_trials", "test_trials"}

_SHORT = {"Knot_TyingF": "kt", "Needle_PassingF": "np", "SuturingF": "su"}
_INTEGRATED_ALIASES = {"concat", "all", "alltasks", "allgestures"}


def _compact(value) -> str:
    return re.sub(r"[^a-z0-9]", "", _as_text(value).lower())


def _as_text(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.generic):
        value = value.item()
    return str(value)


def canonical_task(name) -> str | None:
    """Map any spelling of a task (``"Needle passing"``, ``"SuturingF"``, ``"KT"``) to its folder name."""
    key = _compact(name)
    if not key:
        return None
    for task in TASKS:
        stem = _compact(task[:-1])
        if key in {stem, stem + "f", stem + "n", stem + "p", _SHORT[task]}:
            return task
    if key in _INTEGRATED_ALIASES or key in {a + s for a in _INTEGRATED_ALIASES for s in "fnp"}:
        return INTEGRATED_TASK
    return None


def trial_key(value) -> str:
    """Trial number as text (``3``, ``"3"`` and ``"3.0"`` all give ``"3"``)."""
    return re.sub(r"\.0$", "", _as_text(value).strip())


def subject_code(value) -> str:
    """Surgeon letter (``"B"``) from a participant identifier."""
    text = _as_text(value).strip().replace("-", "_").upper()
    if text in SKILL_BY_SUBJECT:
        return text
    for token in re.split(r"[^A-Z0-9]+", text):
        if token in SKILL_BY_SUBJECT:
            return token
    match = re.search(r"(?:^|_)([B-I])\d{3}(?:$|_)", text)
    if match:
        return match.group(1)
    return text


def skill_to_int(value) -> int:
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)) and not np.isnan(value):
        return int(value)
    text = str(value).strip().lower()
    for code, words in ((0, {"0", "novice", "n", "low"}),
                        (1, {"1", "intermediate", "inter", "i", "mid", "middle"}),
                        (2, {"2", "expert", "e", "high"})):
        if text in words:
            return code
    raise ValueError(f"Unknown experience label: {value!r}")


@dataclass
class LabelLookup:
    """Experience label and source task of each (surgeon, trial) in one metadata table."""

    exact: dict
    by_pair: dict
    tasks_by_pair: dict

    @classmethod
    def from_metadata(cls, metadata: pd.DataFrame, task: str) -> "LabelLookup":
        exact, by_pair, tasks_by_pair = {}, {}, {}
        person_col = next(c for c in ("par", "Participant", "Subject", "Person", "person") if c in metadata.columns)
        trial_col = next(c for c in ("Trail", "Trial") if c in metadata.columns)
        label_col = next(c for c in ("Label", "Labels", "Skill", "skill") if c in metadata.columns)
        task_col = next((c for c in ("Task", "task", "Task_Name", "Trial_Task") if c in metadata.columns), None)
        for _, row in metadata.iterrows():
            if pd.isna(row[label_col]):
                continue
            skill = skill_to_int(row[label_col])
            subject = subject_code(row[person_col])
            trial = trial_key(row[trial_col])
            row_task = None
            if task_col is not None and pd.notna(row[task_col]) and _as_text(row[task_col]).strip():
                row_task = canonical_task(row[task_col])
            row_task = row_task or task
            exact[(subject, trial, row_task)] = skill
            by_pair.setdefault((subject, trial), set()).add(skill)
            if row_task in TASKS:
                tasks_by_pair.setdefault((subject, trial), set()).add(row_task)
        return cls(exact, by_pair, tasks_by_pair)

    def resolve(self, subject: str, trial: str, folder_task: str, explicit_task=None) -> tuple:
        """Return ``(trial_task, skill)`` for one trial in ``folder_task``."""
        trial_task = None
        if explicit_task is not None and _as_text(explicit_task).strip():
            candidate = canonical_task(explicit_task)
            trial_task = candidate if candidate in TASKS else None
        if trial_task is None:
            trial_task = folder_task
            if folder_task == INTEGRATED_TASK:
                tasks = self.tasks_by_pair.get((subject, trial), set())
                if len(tasks) == 1:
                    trial_task = next(iter(tasks))
        skill = self.exact.get((subject, trial, trial_task))
        if skill is None:
            candidates = self.by_pair.get((subject, trial), set())
            if len(candidates) == 1:
                skill = next(iter(candidates))
        if skill is None:
            skill = SKILL_BY_SUBJECT.get(subject)
        return trial_task, skill


@dataclass
class Fold:
    """Trial representations and identities of one fold of one repetition."""

    Z_train: np.ndarray
    meta_train: pd.DataFrame
    Z_test: np.ndarray
    meta_test: pd.DataFrame
    run: int
    fold: str
    source: str


def _split_meta(npz, split: str, folder_task: str, lookup: LabelLookup) -> pd.DataFrame:
    persons = np.asarray(npz[f"{split}_persons"]).reshape(-1)
    trials = np.asarray(npz[f"{split}_trials"]).reshape(-1)
    explicit = None
    for key in (f"{split}_tasks", f"{split}_task", f"{split}_task_names"):
        if key in npz.files:
            explicit = np.asarray(npz[key]).reshape(-1)
            break
    rows, missing = [], []
    for i, (person, trial) in enumerate(zip(persons, trials)):
        subject = subject_code(person)
        source_trial = trial_key(trial)
        trial_task, skill = lookup.resolve(subject, source_trial, folder_task,
                                           explicit[i] if explicit is not None else None)
        if skill is None:
            missing.append((subject, source_trial))
            continue
        rows.append({"Trial_ID": f"{trial_task}::{subject}::{source_trial}", "Source_Trial_ID": source_trial,
                     "Subject": subject, "Trial_Task": trial_task, "Skill": int(skill)})
    if missing:
        raise ValueError(f"No experience label for {len(missing)} {split} trials, e.g. {missing[:3]}")
    meta = pd.DataFrame(rows)
    if meta["Trial_ID"].duplicated().any():
        raise ValueError(f"Duplicate trials in {split}: {meta.loc[meta['Trial_ID'].duplicated(), 'Trial_ID'].head(3).tolist()}")
    return meta


def _features(npz, split: str) -> np.ndarray:
    # The dtype stored in the file is kept (k-means results depend on it).
    features = np.asarray(npz[f"post_{split}_feats"])
    if features.ndim > 2:
        features = features.reshape(len(features), -1)
    if not np.isfinite(features).all():
        raise ValueError(f"post_{split}_feats contains NaN or infinite values")
    return features


def _run_index(path: Path):
    match = re.search(r"(?:^|[_-])run[-_]?(\d+)(?:$|[_-])", path.stem, re.IGNORECASE)
    return int(match.group(1)) if match else None


def fold_files(method_dir) -> list:
    return sorted(Path(method_dir).rglob("*.npz"))


def count_folds(paths) -> int:
    """Number of distinct held-out surgeons over a method folder (folds per repetition)."""
    held_out = set()
    for path in paths:
        with np.load(path, allow_pickle=True) as npz:
            if REQUIRED_ARRAYS.issubset(npz.files):
                held_out.update(subject_code(p) for p in np.asarray(npz["test_persons"]).reshape(-1))
    return len(held_out)


def load_folds(method_dir, folder_task: str, metadata: pd.DataFrame):
    """Yield :class:`Fold` objects for every fold file of one method and task.

    The repetition comes from the ``repetition`` array when present, otherwise
    from the file index ``i`` as ``i // n_folds``. Files with non-finite
    representations are skipped with a warning.
    """
    paths = fold_files(method_dir)
    if not paths:
        return
    lookup = LabelLookup.from_metadata(metadata, folder_task)
    n_folds = None
    for path in paths:
        try:
            with np.load(path, allow_pickle=True) as npz:
                if not REQUIRED_ARRAYS.issubset(npz.files):
                    continue
                if "repetition" in npz.files:
                    run = int(np.asarray(npz["repetition"]))
                    fold = f"fold{int(np.asarray(npz['fold_index']))}" if "fold_index" in npz.files else path.stem
                else:
                    index = _run_index(path)
                    if index is None:
                        run, fold = 0, path.stem
                    else:
                        if n_folds is None:
                            n_folds = count_folds(paths)
                        run, fold = index // n_folds, f"fold{index % n_folds}"
                Z_train, Z_test = _features(npz, "train"), _features(npz, "test")
                meta_train = _split_meta(npz, "train", folder_task, lookup)
                meta_test = _split_meta(npz, "test", folder_task, lookup)
        except ValueError as exc:
            warnings.warn(f"Skipping {path}: {exc}")
            continue
        if len(meta_train) == 0 or len(meta_test) == 0:
            continue
        held_out = sorted(meta_test["Subject"].unique())
        if len(held_out) == 1:
            fold = f"Subj{held_out[0]}"
        yield Fold(Z_train, meta_train, Z_test, meta_test, run, fold, str(path))
