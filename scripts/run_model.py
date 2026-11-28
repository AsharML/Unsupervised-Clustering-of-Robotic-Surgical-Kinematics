"""Train the proposed model (or an ablation) under repeated LOUO (Sections 2.2-2.4).

Examples::

    python scripts/run_model.py --root D:/jigsaws --variant full --seconds 20
    python scripts/run_model.py --root D:/jigsaws --variant no_dec --seconds 20
    python scripts/run_model.py --root D:/jigsaws --variant full --seconds 10   # window-length sensitivity

Outputs go to ``<root>/results/<task>/PatchTST_<variant>_<seconds>s`` (final
embeddings) and ``..._stage1`` (Stage-1 embeddings).
"""

import argparse
import dataclasses
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from jigsaws_kinclust.metadata import load_task_metadata  # noqa: E402
from jigsaws_kinclust.paths import ALL_TASKS, add_path_arguments, paths_from_args  # noqa: E402
from jigsaws_kinclust.training import VARIANTS, run_louo, variant_config  # noqa: E402
from jigsaws_kinclust.windowing import prepare_windows  # noqa: E402


def method_name(variant: str, seconds: int) -> str:
    return f"PatchTST_{variant}_{seconds}s"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_path_arguments(parser)
    parser.add_argument("--variant", choices=VARIANTS, default="full")
    parser.add_argument("--seconds", type=int, choices=(10, 20), default=20)
    parser.add_argument("--tasks", nargs="+", choices=ALL_TASKS, default=list(ALL_TASKS))
    parser.add_argument("--n-seeds", type=int, default=None,
                        help="Use only the first N repetition seeds (quick runs; rerun without it to finish).")
    parser.add_argument("--no-resume", action="store_true", help="Retrain folds whose outputs already exist.")
    args = parser.parse_args(argv)

    paths = paths_from_args(args)
    cfg = variant_config(args.variant)
    if args.n_seeds is not None:
        cfg = dataclasses.replace(cfg, seeds=tuple(cfg.seeds)[:args.n_seeds])
    for task in args.tasks:
        prepare_windows(paths, task, args.seconds)
        out = run_louo(paths, task, args.seconds, method_name(args.variant, args.seconds), cfg,
                       metadata=load_task_metadata(paths.metadata, task), resume=not args.no_resume)
        print(f"[done] {task}: {out}")


if __name__ == "__main__":
    main()
