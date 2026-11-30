"""GitHub social preview card (1280 x 640 px) built from the Fig. 4A consensus matrix.

Example::

    python scripts/figures/make_social_preview.py --tables D:/jigsaws/tables

Writes two cards to ``assets/``:

* ``social_preview.png`` -- the repository thumbnail, quoting the published
  manuscript's numbers (Table 2A: ARI 0.989, balanced accuracy 99.8 %,
  strongest comparator Stat UMAP ARI 0.738);
* ``social_preview_current_results.png`` -- the same card with the numbers read
  from the evaluation tables of the current run.

The consensus matrix on both cards is drawn from the evaluation tables.
"""

import argparse
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

from jigsaws_kinclust.evaluation.registry import PROPOSED  # noqa: E402
from jigsaws_kinclust.figures.fig4 import collect, level_colors  # noqa: E402
from jigsaws_kinclust.figures.style import MS_TASK_ORDER_SHORT, SKILL_COLOR_MAP, ms_task_style  # noqa: E402
from jigsaws_kinclust.paths import INTEGRATED_TASK  # noqa: E402

W, H = 1280, 640
BG, CARD, TEXT, MUTED, KICKER = "#0F1A2B", "#16273F", "#FFFFFF", "#AFBACB", "#4FC3A1"
ACCENTS = ("#2E7EC2", "#1FA67A", "#E0A030")
FONT = ["Arial", "Helvetica", "DejaVu Sans"]


def headline(tables_dir: Path) -> dict:
    m = pd.read_csv(tables_dir / "metrics_summary.csv")
    m = m[m["Folder_Task"] == INTEGRATED_TASK].set_index("Method")
    proposed = m.loc[PROPOSED, "K2_ARI_mean"]
    others = m.drop(index=[i for i in m.index if i.startswith(PROPOSED) or i.startswith("No ")], errors="ignore")
    comparators = others[~others.index.isin(["Proposed framework (10 s)"])]
    bacc = m.loc[PROPOSED, "K2_BACC_mean"]
    return {"ari": proposed, "best_comp": comparators["K2_ARI_mean"].max(),
            "bacc": bacc * 100 if bacc <= 1.0 else bacc}


def px(fig, x, y, w, h):
    """Axes in pixel coordinates, origin top-left."""
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def draw_matrix_card(fig, data):
    x0, y0, w, h = 798, 52, 402, 328
    card = px(fig, x0, y0, w, h)
    card.axis("off")
    card.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.045",
                                  transform=card.transAxes, facecolor="white", edgecolor="none"))
    fig.text((x0 + w / 2) / W, 1 - (y0 + 30) / H, "Trial consensus, K = 2", ha="center", va="center",
             fontsize=15, fontweight="bold", color="#111111")
    fig.text((x0 + w / 2) / W, 1 - (y0 + 52) / H, "103 trials · 5 repetitions · held-out surgeons",
             ha="center", va="center", fontsize=10.5, color="#555555")

    side, mx, my = 228, x0 + 26, y0 + 92
    task_col = {t: ms_task_style(t)[0] for t in MS_TASK_ORDER_SHORT}
    n = len(data["order"])
    for k, (vals, cmap) in enumerate([(data["exp"], SKILL_COLOR_MAP), (data["task"], task_col)]):
        ax = px(fig, mx, my - 26 + k * 12, side, 10)
        ax.axis("off")
        ax.set_xlim(0, n)
        ax.set_ylim(0, 1)
        for i, v in enumerate(vals):
            ax.add_patch(Rectangle((i, 0), 1, 1, facecolor=cmap.get(str(v), "#FFFFFF"), edgecolor="none"))
    ax = px(fig, mx, my, side, side)
    mat = data["mat2"].loc[data["order"], data["order"]].to_numpy(dtype=float)
    idx = np.clip(np.round(mat * 5), 0, 5)
    ax.pcolormesh(np.arange(n + 1), np.arange(n + 1), idx, cmap=ListedColormap(level_colors()),
                  vmin=-0.5, vmax=5.5, edgecolors="face", linewidth=0, rasterized=True)
    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.8)

    lx, ly = mx + side + 16, my + 4
    rows = [("Experience", [(e, SKILL_COLOR_MAP[e]) for e in ("Novice", "Intermediate", "Expert")]),
            ("Task", [(t, task_col[t]) for t in MS_TASK_ORDER_SHORT])]
    names = {"SU": "Suturing", "NP": "Needle passing", "KT": "Knot tying"}
    for title, items in rows:
        fig.text(lx / W, 1 - ly / H, title, fontsize=10.5, fontweight="bold", color="#222222", va="center")
        ly += 20
        for label, col in items:
            sw = px(fig, lx, ly - 6, 12, 12)
            sw.axis("off")
            sw.add_patch(Rectangle((0, 0), 1, 1, facecolor=col, edgecolor="none"))
            fig.text((lx + 18) / W, 1 - ly / H, names.get(label, label), fontsize=10, color="#333333", va="center")
            ly += 19
        ly += 10


def draw_stat(fig, x, accent, value, label):
    y, w, h = 400, 361, 150
    ax = px(fig, x, y, w, h)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.06",
                                transform=ax.transAxes, facecolor=CARD, edgecolor="none"))
    bar = px(fig, x, y + 20, 5, h - 40)
    bar.axis("off")
    bar.add_patch(Rectangle((0, 0), 1, 1, facecolor=accent, edgecolor="none"))
    fig.text((x + 30) / W, 1 - (y + 52) / H, value, fontsize=40, fontweight="bold", color=TEXT, va="center")
    fig.text((x + 30) / W, 1 - (y + 108) / H, label, fontsize=15, color=MUTED, va="center", linespacing=1.15)


# Manuscript Table 2A (integrated task set, K = 2).
PAPER_NUMBERS = {"ari": 0.989, "best_comp": 0.738, "bacc": 99.8}


def build(tables_dir: Path, out: Path, nums: dict) -> Path:
    data = collect(tables_dir, PROPOSED)
    with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": FONT}):
        fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
        strip = px(fig, 0, 0, 12, H)
        strip.axis("off")
        strip.add_patch(Rectangle((0, 0), 1, 1, facecolor=KICKER, edgecolor="none"))
        fig.text(64 / W, 1 - 70 / H, "ROBOTIC SURGICAL KINEMATICS · JIGSAWS", fontsize=13.5,
                 fontweight="bold", color=KICKER, va="center")
        fig.text(62 / W, 1 - 145 / H, "Skill Without Labels", fontsize=52, fontweight="bold",
                 color=TEXT, va="center")
        fig.text(64 / W, 1 - 233 / H, "Unsupervised clustering reveals experience-\naligned structure "
                 "and cross-task surgeon profiles", fontsize=21, color="#C9D2DF", va="center",
                 linespacing=1.35)
        draw_matrix_card(fig, data)
        draw_stat(fig, 64, ACCENTS[0], f"{nums['ari']:.2f}", "novice–expert ARI on\nheld-out surgeons")
        draw_stat(fig, 452, ACCENTS[1], f"{nums['best_comp']:.2f}", "best comparator ARI\n(statistical features)")
        draw_stat(fig, 840, ACCENTS[2], f"{nums['bacc']:.1f}%",
                  "novice–expert balanced\naccuracy")
        fig.text(64 / W, 1 - 600 / H, "PatchTST + DEC · 134 kinematic channels · leave-one-surgeon-out · "
                 "5 repetitions", fontsize=14, color="#7F8BA0", va="center")
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=100, facecolor=BG)
        plt.close(fig)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tables", required=True, help="Evaluation output folder (run_evaluation.py --out).")
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parents[2] / "assets"))
    args = parser.parse_args(argv)
    tables, out_dir = Path(args.tables), Path(args.out_dir)
    print(build(tables, out_dir / "social_preview.png", PAPER_NUMBERS))
    print(build(tables, out_dir / "social_preview_current_results.png", headline(tables)))

if __name__ == "__main__":
    main()
