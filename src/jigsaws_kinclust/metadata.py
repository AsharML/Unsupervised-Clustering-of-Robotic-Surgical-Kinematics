"""Trial metadata: participant, trial number, GRS total and experience label.

Experience labels are never used for model fitting; they are used only to align
clusters and assess agreement (Section 2.5).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .paths import base_task_name

GRS_ITEMS = ["osat1", "osat2", "osat3", "osat4", "osat5", "osat6"]
EXPERIENCE_CODES = {"Novice": 0, "Intermediate": 1, "Expert": 2}


def load_task_metadata(metadata_dir, task: str) -> pd.DataFrame:
    """Read ``C_<Task>.csv`` and add the GRS total ``osat`` and integer ``Label``."""
    path = Path(metadata_dir) / f"C_{base_task_name(task)}.csv"
    frame = pd.read_csv(path, index_col=0)
    frame["osat"] = frame[GRS_ITEMS].sum(axis=1, min_count=1)
    frame["Label"] = frame["Labels"].map(EXPERIENCE_CODES)
    return frame
