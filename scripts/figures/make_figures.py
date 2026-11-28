"""Build the manuscript figures from the evaluation tables.

Examples::

    python scripts/figures/make_figures.py --tables D:/jigsaws/evaluation --out D:/jigsaws/figures
    python scripts/figures/make_figures.py --tables eval --results D:/old/log_clustering \\
        --folders legacy_folders.json --out figs --figures 2 S2

``--results`` is the folder holding ``<task>/<method folder>/config.json`` (needed for S2 only).
"""

import argparse
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from jigsaws_kinclust.evaluation.registry import load_overrides, resolve_methods  # noqa: E402
from jigsaws_kinclust.figures import build_fig2, build_fig3, build_fig4, build_figS2, build_figS4  # noqa: E402
from jigsaws_kinclust.figures.figS2 import METHODS as S2_METHODS  # noqa: E402

ALL = ["2", "3", "4", "S2", "S4"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tables", help="Evaluation output folder (run_evaluation.py --out).")
    parser.add_argument("--results", help="Results root with <task>/<folder>/config.json (Fig. S2).")
    parser.add_argument("--folders", default=None, help="JSON {display name: folder} overriding the registry (S2).")
    parser.add_argument("--out", required=True, help="Output folder for the figures.")
    parser.add_argument("--figures", nargs="+", choices=ALL, default=ALL)
    args = parser.parse_args(argv)

    if any(f != "S2" for f in args.figures) and not args.tables:
        parser.error("--tables is required for Figs. 2, 3, 4 and S4")
    if "S2" in args.figures and not args.results:
        parser.error("--results is required for Fig. S2")
    builders = {"2": build_fig2, "3": build_fig3, "4": build_fig4, "S4": build_figS4}
    for f in args.figures:
        if f == "S2":
            overrides = load_overrides(args.folders) if args.folders else None
            files = build_figS2(args.results, args.out, resolve_methods(overrides, S2_METHODS))
        else:
            files = builders[f](args.tables, args.out)
        print(f"Fig. {f}:", *files, sep="\n   ")


if __name__ == "__main__":
    main()
