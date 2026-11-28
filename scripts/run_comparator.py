"""Run the comparator representations under repeated LOUO (Section 2.4).

Examples::

    python scripts/run_comparator.py --root D:/jigsaws --method Stat_PCA
    python scripts/run_comparator.py --root D:/jigsaws --method all --tasks SuturingF

Outputs go to ``<root>/results/<task>/<method>/clustering_outputs_run<i>.npz``.
Window comparators create the window files first if they are missing.
"""

import argparse
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from jigsaws_kinclust.comparators import COMPARATORS, WINDOW_METHODS, run_comparator  # noqa: E402
from jigsaws_kinclust.paths import ALL_TASKS, add_path_arguments, paths_from_args  # noqa: E402
from jigsaws_kinclust.windowing import prepare_windows  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_path_arguments(parser)
    parser.add_argument("--method", choices=(*COMPARATORS, "all"), required=True)
    parser.add_argument("--tasks", nargs="+", choices=ALL_TASKS, default=list(ALL_TASKS))
    args = parser.parse_args(argv)

    paths = paths_from_args(args)
    methods = COMPARATORS if args.method == "all" else (args.method,)
    for task in args.tasks:
        for method in methods:
            if method in WINDOW_METHODS:
                prepare_windows(paths, task, WINDOW_METHODS[method][1])
            out = run_comparator(paths, task, method)
            print(f"[done] {task} {method}: {out}")


if __name__ == "__main__":
    main()
