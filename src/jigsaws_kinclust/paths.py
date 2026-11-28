"""Locations of inputs and outputs.

Every script takes ``--root``; the folders below are resolved under it unless
given explicitly. The expected layout is::

    <root>/
        JIGSAWS/<Task>/<Task>/kinematics/AllGestures/   raw JIGSAWS kinematics
        JIGSAWS/<Task>/<Task>/transcriptions/   JIGSAWS gesture transcriptions
        kinematics/<Task>F.pkl          134-channel trial tables (build_kinematics.py)
        metadata/C_<Task>.csv           participant, trial, GRS items, experience label
        windows/<Task>F/<seconds>/      HDF5 windows written by windowing.py
        results/<Task>F/<method>/       clustering_outputs_run<i>.npz per fold
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

# Source tasks and the integrated (all-task) set. The "F" suffix marks the
# 134-channel feature tables.
TASKS = ("Knot_TyingF", "Needle_PassingF", "SuturingF")
INTEGRATED_TASK = "ConcatF"
ALL_TASKS = (*TASKS, INTEGRATED_TASK)


def base_task_name(task: str) -> str:
    """``"SuturingF"`` -> ``"Suturing"``; ``"ConcatF"`` -> ``"Concat"``."""
    return task[:-1] if task.endswith("F") else task


@dataclass(frozen=True)
class Paths:
    kinematics: Path
    transcriptions: Path
    metadata: Path
    windows: Path
    results: Path

    @classmethod
    def from_root(cls, root, **overrides) -> "Paths":
        root = Path(root)
        defaults = {
            "kinematics": root / "kinematics",
            "transcriptions": root / "JIGSAWS",
            "metadata": root / "metadata",
            "windows": root / "windows",
            "results": root / "results",
        }
        for key, value in overrides.items():
            if value is not None:
                defaults[key] = Path(value)
        return cls(**defaults)

    def window_dir(self, task: str, seconds) -> Path:
        return self.windows / task / str(seconds)

    def method_dir(self, task: str, method: str) -> Path:
        return self.results / task / method

    def transcription_dir(self, task: str) -> Path:
        name = base_task_name(task)
        return self.transcriptions / name / name / "transcriptions"


def add_path_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--root", required=True, help="Folder holding the layout described in paths.py.")
    for name in ("kinematics", "transcriptions", "metadata", "windows", "results"):
        parser.add_argument(f"--{name}-dir", default=None, help=f"Override <root>/{name}.")


def paths_from_args(args) -> Paths:
    return Paths.from_root(
        args.root,
        kinematics=args.kinematics_dir,
        transcriptions=args.transcriptions_dir,
        metadata=args.metadata_dir,
        windows=args.windows_dir,
        results=args.results_dir,
    )
