"""Cluster-number diagnostics (K = 2..8) on Stage-1 trial embeddings (Section 2.5.2).

Example::

    python scripts/run_diagnostics.py --root D:/jigsaws --out D:/jigsaws/diagnostics

Defaults to the integrated task and the folder ``PatchTST_full_20s_stage1``;
``--folder`` points it at another (for example legacy) folder. Per-fit seeds
are derived from the folder name unless ``--seed-key`` is given.
"""

import argparse
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from jigsaws_kinclust.evaluation.diagnostics import DiagnosticConfig, run_diagnostics  # noqa: E402
from jigsaws_kinclust.evaluation.registry import METHODS, STAGE1  # noqa: E402
from jigsaws_kinclust.paths import ALL_TASKS, INTEGRATED_TASK, add_path_arguments, paths_from_args  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_path_arguments(parser)
    parser.add_argument("--out", required=True, help="Folder for the CSV tables.")
    parser.add_argument("--task", choices=ALL_TASKS, default=INTEGRATED_TASK)
    parser.add_argument("--folder", default=METHODS[STAGE1], help="Method folder holding Stage-1 embeddings.")
    parser.add_argument("--seed-key", default=None, help="Text that fixes the per-fit seeds (default: folder name).")
    parser.add_argument("--k-min", type=int, default=2)
    parser.add_argument("--k-max", type=int, default=8)
    parser.add_argument("--bootstrap-repeats", type=int, default=20)
    parser.add_argument("--gap-reference-repeats", type=int, default=10)
    args = parser.parse_args(argv)

    cfg = DiagnosticConfig(k_min=args.k_min, k_max=args.k_max, bootstrap_repeats=args.bootstrap_repeats,
                           gap_reference_repeats=args.gap_reference_repeats)
    paths = paths_from_args(args)
    result = run_diagnostics(paths.method_dir(args.task, args.folder), args.out, cfg,
                             task=args.task, method=args.folder, seed_key=args.seed_key)
    print(result["vote_summary"].T.to_string())


if __name__ == "__main__":
    main()
