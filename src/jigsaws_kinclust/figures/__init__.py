"""Manuscript figures built from the evaluation tables (scripts/run_evaluation.py output).

* :func:`build_fig2`  Fig. 2  novice-expert clustering (trial_assignments.csv, run_metrics.csv)
* :func:`build_fig3`  Fig. 3  evidence-source profiles (surgeon_profiles.csv, subject_labels.csv)
* :func:`build_fig4`  Fig. 4  consensus matrices and surgeon K = 3 assignments (consensus/, k3_surgeon_frequencies.csv)
* :func:`build_figS4` Fig. S4 the same for the ablations
* :func:`build_figS2` Fig. S2 loss trajectories (config.json loss_histories in the result folders)

Each ``build_*`` writes SVG, PDF and 600 dpi PNG (Figs. 2-4 and S4 also an LZW TIF).
"""

from .fig2 import build_fig2
from .fig3 import build_fig3
from .fig4 import build_fig4
from .figS2 import build_figS2
from .figS4 import build_figS4

__all__ = ["build_fig2", "build_fig3", "build_fig4", "build_figS2", "build_figS4"]
