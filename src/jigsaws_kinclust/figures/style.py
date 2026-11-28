"""Shared manuscript style for Figs. 2-4 and S4: one font, one set of sizes, one task style.

All text is black (white only on dark cells); nothing is smaller than 7 pt. Layouts are
computed in millimetres at the printed width, so text widths are measured with the real font.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties, findfont

from ..paths import INTEGRATED_TASK, TASKS

MS_FONT_FAMILY = ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"]  # Liberation Sans is metric-identical
MS_TEXT_COLOR = "#000000"
MS_PANEL_LABEL_STYLE = "(A)"
MS_TASK_ORDER_SHORT = ["SU", "NP", "KT"]          # Suturing, Needle passing, Knot tying (dataset order)
MS_PT_TO_MM = 25.4 / 72.0
# Font sizes (pt) at the printed size; the "larger" set used by every manuscript figure.
SIZES = {"panel": 11.0, "header": 10.0, "axis": 10.0, "text": 9.0, "small": 8.0}

MS_RC = {"font.family": "sans-serif", "font.sans-serif": MS_FONT_FAMILY, "pdf.fonttype": 42,
         "ps.fonttype": 42, "svg.fonttype": "none", "axes.unicode_minus": True,
         "text.color": MS_TEXT_COLOR, "axes.labelcolor": MS_TEXT_COLOR,
         "xtick.color": MS_TEXT_COLOR, "ytick.color": MS_TEXT_COLOR}
MS_TASK_FULL = {"SU": "Suturing", "NP": "Needle passing", "KT": "Knot tying"}

# Task identity, external experience and consensus palettes (same meaning in every figure).
TASK_SHORT = {"SuturingF": "SU", "Needle_PassingF": "NP", "Knot_TyingF": "KT"}
TASK_STYLE = {"SU": ("#0072B2", "o"), "NP": ("#009E73", "s"), "KT": ("#D55E00", "^")}
SKILL_COLOR_MAP = {"Novice": "#CAB2D6", "Intermediate": "#8C6BB1", "Expert": "#54278F"}
CATEGORY_ORDER = ["Novice", "Intermediate", "Expert"]
PROFILE_CMAP = LinearSegmentedColormap.from_list(
    "profile_blue", ["#F7FBFF", "#DEEBF7", "#9ECAE1", "#3182BD", "#08519C"])
CONSENSUS_CMAP = LinearSegmentedColormap.from_list(
    "consensus_blue", ["#DDEFF7", "#BFD7EA", "#6BAED6", "#2171B5", "#08306B"])
assert set(TASK_SHORT) == set(TASKS) and INTEGRATED_TASK not in TASK_SHORT


def task_short(task) -> str | None:
    return TASK_SHORT.get(str(task))


def ms_task_style(short: str) -> Tuple[str, str]:
    """(colour, marker): SU blue circle, NP green square, KT orange triangle."""
    return TASK_STYLE[short]


def ms_task_label(short: str, mode: str = "full") -> str:
    return {"full": MS_TASK_FULL[short], "full_abbrev": f"{MS_TASK_FULL[short]} ({short})", "abbrev": short}[mode]


def ms_minus(s: str) -> str:
    """True minus sign (U+2212) instead of a hyphen."""
    return s.replace("-", "−")


def ms_text_width(s: str, size: float, bold: bool = False, italic: bool = False) -> float:
    """Text advance width in mm for the manuscript font (includes trailing spaces)."""
    from matplotlib.textpath import TextToPath
    fp = FontProperties(family=MS_FONT_FAMILY, size=size, weight="bold" if bold else "normal",
                        style="italic" if italic else "normal")
    return TextToPath().get_text_width_height_descent(s, fp, False)[0] * MS_PT_TO_MM if s else 0.0


def ms_wrap(s: str, size: float, bold: bool, max_w: float) -> List[str]:
    words, lines, cur = s.split(" "), [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if cur and ms_text_width(trial, size, bold) > max_w:
            lines.append(cur)
            cur = w
        else:
            cur = trial
    return lines + [cur]


def ms_fmt2(v: float) -> str:
    s = f"{v:.2f}"
    return "0.00" if s == "-0.00" else s.replace("-", "−")


def ms_check_font() -> str:
    try:
        path = findfont(FontProperties(family=["Arial"]), fallback_to_default=False)
        return f"Arial found: {path}"
    except Exception:
        path = findfont(FontProperties(family=MS_FONT_FAMILY))
        return f"WARNING: Arial not installed here; using metric-compatible fallback {path}"


def save_picture_pptx(png: Path, path: Path, dpi: int = 600) -> Path:
    """One-slide PPTX holding the high-resolution PNG, slide sized to the figure.

    python-pptx cannot embed SVG, so figures without a native PowerPoint export (Figs. 2, S2, S4)
    are placed as a picture; the SVG remains the editable vector version.
    """
    from PIL import Image
    from pptx import Presentation
    from pptx.util import Emu

    with Image.open(png) as im:
        wpx, hpx = im.size
    emu = lambda px: Emu(int(round(px / dpi * 914400)))
    prs = Presentation()
    prs.slide_width, prs.slide_height = emu(wpx), emu(hpx)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    slide.shapes.add_picture(str(png), 0, 0, prs.slide_width, prs.slide_height)
    prs.save(str(path))
    return Path(path)


def ms_save(fig, out_base: Path, svg: bool = True, tif: bool = True, rc: dict | None = None,
            pptx: bool = True, **savefig_kw) -> List[Path]:
    """Editable SVG, vector PDF, 600 dpi PNG, an RGB, LZW-compressed 600 dpi TIF and (``pptx``)
    a one-slide PPTX with the PNG as a picture. Figures with a native editable PowerPoint export
    (Figs. 3 and 4) pass ``pptx=False`` and write their own. ``savefig_kw`` (e.g.
    ``bbox_inches="tight"``) is passed to every ``savefig`` call."""
    out_base = Path(out_base)
    out_base.parent.mkdir(parents=True, exist_ok=True)
    png = out_base.with_suffix(".png")
    files = []
    with mpl.rc_context(rc or MS_RC):
        if svg:
            fig.savefig(out_base.with_suffix(".svg"), format="svg", **savefig_kw)
            files.append(out_base.with_suffix(".svg"))
        fig.savefig(out_base.with_suffix(".pdf"), format="pdf", **savefig_kw)
        fig.savefig(png, dpi=600, facecolor="white", **savefig_kw)
    files += [out_base.with_suffix(".pdf"), png]
    if tif:
        from PIL import Image
        Image.open(png).convert("RGB").save(out_base.with_suffix(".tif"), dpi=(600, 600), compression="tiff_lzw")
        files.append(out_base.with_suffix(".tif"))
    if pptx:
        files.append(save_picture_pptx(png, out_base.with_suffix(".pptx")))
    return files


# ---------------------------------------------------------------------------
# Table helpers shared by the figures
# ---------------------------------------------------------------------------
def method_slug(name: str) -> str:
    """File stem used by evaluation.pipeline.write_tables for consensus/<slug>_*.csv."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")


def read_table(tables_dir, name: str) -> pd.DataFrame:
    path = Path(tables_dir) / name
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run scripts/run_evaluation.py first")
    return pd.read_csv(path)


def subject_categories(tables_dir) -> Dict[str, str]:
    """External experience category per surgeon (subject_labels.csv)."""
    lab = read_table(tables_dir, "subject_labels.csv")
    return dict(zip(lab["Subject"].astype(str), lab["External_Skill_Name"].astype(str)))


def surgeon_row_groups(cats: Dict[str, str], subjects: Sequence[str] | None = None) -> Dict[str, List[str]]:
    """Fig. 3 row order, reused by Fig. 4C and Fig. S4: Novice, Intermediate, Expert,
    alphabetical within each; surgeons without a category last."""
    subjects = list(cats) if subjects is None else [str(s) for s in subjects]
    groups = {c: sorted((s for s in subjects if cats.get(s) == c), key=str) for c in CATEGORY_ORDER}
    other = sorted((s for s in subjects if cats.get(s) not in CATEGORY_ORDER), key=str)
    if other:
        groups["Other"] = other
    return {k: v for k, v in groups.items() if v}


def consensus_tables(tables_dir, method: str):
    """(K2 matrix, K3 matrix, order table) for one method, in the stored shared trial order."""
    cdir = Path(tables_dir) / "consensus"
    slug = method_slug(method)
    k2 = pd.read_csv(cdir / f"{slug}_K2.csv", index_col=0)
    k3 = pd.read_csv(cdir / f"{slug}_K3.csv", index_col=0)
    order = pd.read_csv(cdir / f"{slug}_order.csv").sort_values("Position")
    ids = order["Trial_ID"].astype(str).tolist()
    k2.index, k3.index = k2.index.astype(str), k3.index.astype(str)
    return k2.loc[ids, ids], k3.loc[ids, ids], order.reset_index(drop=True)


def k3_frequencies(tables_dir, method: str) -> pd.DataFrame:
    """Surgeon x {Novice, Intermediate, Expert} frequency of the K = 3 assignment, plus n_runs."""
    f = read_table(tables_dir, "k3_surgeon_frequencies.csv")
    f = f[f["Method"] == method].copy()
    f["Subject"] = f["Subject"].astype(str)
    f = f.set_index("Subject")
    return f.rename(columns={f"{c}_frequency": c for c in CATEGORY_ORDER})


def close(fig) -> None:
    plt.close(fig)
