"""Derive the 134-channel kinematic tables from the raw JIGSAWS release (Section 2.1, Table 1).

Reads ``<root>/JIGSAWS/<Task>/<Task>/kinematics/AllGestures/<Task>_<P>00<n>.txt``
and writes ``<root>/kinematics/<Task>F.pkl`` (a list of one DataFrame per trial).

Example::

    python scripts/build_kinematics.py --root D:/jigsaws
"""

import argparse
import pickle
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from jigsaws_kinclust.kinematics import build_task_tables  # noqa: E402
from jigsaws_kinclust.paths import TASKS, add_path_arguments, base_task_name, paths_from_args  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_path_arguments(parser)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    args = parser.parse_args(argv)

    paths = paths_from_args(args)
    paths.kinematics.mkdir(parents=True, exist_ok=True)
    for task in args.tasks:
        tables = build_task_tables(paths.transcriptions, base_task_name(task))
        out = paths.kinematics / f"{task}.pkl"
        with open(out, "wb") as handle:
            pickle.dump(tables, handle)
        print(f"[done] {task}: {len(tables)} trials -> {out}")


if __name__ == "__main__":
    main()
