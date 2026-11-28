"""Common evaluation of all methods (Section 2.5): K = 2 / K = 3 agreement, surgeon profiles,
stability and consensus matrices, written as CSV tables.

Examples::

    python scripts/run_evaluation.py --root D:/jigsaws --out D:/jigsaws/evaluation
    python scripts/run_evaluation.py --root D:/jigsaws --out eval --methods "Proposed framework" Duration
    python scripts/run_evaluation.py --root X --results-dir D:/old/log_clustering --metadata-dir E:/Reduced \\
        --out eval --folders legacy_folders.json   # {"Proposed framework": "Run_full_...", ...}

Reads ``<results>/<task>/<folder>/clustering_outputs_run*.npz``; see
``jigsaws_kinclust.evaluation.pipeline`` for the output tables.
"""

import argparse
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from jigsaws_kinclust.evaluation.pipeline import run_evaluation  # noqa: E402
from jigsaws_kinclust.evaluation.registry import load_overrides, resolve_methods  # noqa: E402
from jigsaws_kinclust.paths import ALL_TASKS, add_path_arguments, paths_from_args  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_path_arguments(parser)
    parser.add_argument("--out", required=True, help="Folder for the CSV tables.")
    parser.add_argument("--methods", nargs="+", default=None, help="Display names to evaluate (default: all).")
    parser.add_argument("--folders", default=None, help="JSON file {display name: folder} overriding the registry.")
    parser.add_argument("--tasks", nargs="+", choices=ALL_TASKS, default=list(ALL_TASKS))
    args = parser.parse_args(argv)

    overrides = load_overrides(args.folders) if args.folders else None
    methods = resolve_methods(overrides, args.methods)
    tables = run_evaluation(paths_from_args(args), methods, args.out, tasks=args.tasks)
    summary = tables["metrics_summary"]
    if not summary.empty:
        cols = ["Method", "Folder_Task", "n_runs", "K2_ARI_mean", "K2_NMI_mean", "K2_BACC_mean"]
        print(summary[cols].to_string(index=False))
    print(f"[done] tables in {args.out}")


if __name__ == "__main__":
    main()
