"""Supplementary Fig. S4 -- ablation consensus stability in the Fig. 4 format.

One row per ablation (A-C, D-F, G-I): K = 2 and K = 3 trial consensus matrices of the
integrated model and surgeon-level K = 3 assignments; one shared 6-level colour bar and
one legend set at the bottom.

Inputs: ``consensus/<method>_K2.csv``, ``_K3.csv``, ``_order.csv``, ``k3_surgeon_frequencies.csv``
and ``subject_labels.csv``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Rectangle

from .style import (CATEGORY_ORDER, CONSENSUS_CMAP, MS_FONT_FAMILY, MS_TASK_FULL, MS_TASK_ORDER_SHORT, SIZES,
                    SKILL_COLOR_MAP, TASK_STYLE, consensus_tables, k3_frequencies, ms_save, subject_categories,
                    surgeon_row_groups, task_short)

STEM = "FigS4_ablation_consensus_stability"
METHODS = ["No DEC", "No temporal consistency", "No variance regularization"]

MM = 1.0 / 25.4
WIDTH_MM, MATRIX_MM = 165.0, 30.0
FONT_PANEL, FONT_AXIS, FONT_LABEL, FONT_SMALL = SIZES["panel"], SIZES["axis"], SIZES["text"], SIZES["small"]
FONT_ROWHEAD, FONT_TITLE = FONT_AXIS, FONT_LABEL
C_ROW_H, C_BAR_FRAC, C_GAP = 4.6, 0.84, 2.0
STRIP_MM, BOUNDARY_PT, CELL_BORDER_PT = 1.6, 0.5, 1.0
ROW_GAP_MM = 3.0
STRIP_GAP = max(0.5, 0.95 * FONT_SMALL * 1.2 * 25.4 / 72 - STRIP_MM)
CLUSTER_GREYS = {"Novice": ("#D9D9D9", "black", "Novice-aligned cluster"),
                 "Intermediate": ("#969696", "black", "Intermediate-aligned cluster"),
                 "Expert": ("#404040", "white", "Expert-aligned cluster")}
CBAR_TITLE = "Consensus (proportion of repetitions with the same assignment)"


def lh(size: float) -> float:
    return size * 1.2 * 25.4 / 72


def rc():
    return {"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none", "font.family": "sans-serif",
            "font.sans-serif": MS_FONT_FAMILY, "font.size": FONT_LABEL, "axes.labelsize": FONT_AXIS,
            "axes.titlesize": FONT_PANEL, "xtick.labelsize": FONT_LABEL, "ytick.labelsize": FONT_LABEL,
            "legend.fontsize": FONT_LABEL, "text.color": "#000000", "axes.labelcolor": "#000000",
            "axes.edgecolor": "#000000", "axes.linewidth": 0.5, "xtick.color": "#000000", "ytick.color": "#000000",
            "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
            "xtick.major.pad": 2.0, "ytick.major.pad": 2.0, "axes.unicode_minus": True, "axes.grid": False,
            "savefig.facecolor": "white",
            # italic K in the same sans font
            "mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic",
            "mathtext.bf": "sans:bold", "mathtext.sf": "sans", "mathtext.cal": "sans", "mathtext.tt": "monospace"}


def text_w(fig, text, size, weight="normal"):
    t = fig.text(0, 0, text, fontsize=size, fontweight=weight)
    w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi * 25.4
    t.remove()
    return w


def wrap(fig, text, size, width_mm, weight="normal"):
    """Break a line at the space giving the narrowest two lines if it is too wide."""
    if "\n" in text or text_w(fig, text, size, weight) <= width_mm:
        return text
    words = text.split(" ")
    best, best_w = text, None
    for i in range(1, len(words)):
        cand = " ".join(words[:i]) + "\n" + " ".join(words[i:])
        w = max(text_w(fig, part, size, weight) for part in cand.split("\n"))
        if best_w is None or w < best_w:
            best, best_w = cand, w
    return best


def axes_mm(fig, left, bottom, width, height):
    w_in, h_in = fig.get_size_inches()
    W, H = w_in * 25.4, h_in * 25.4
    return fig.add_axes([left / W, bottom / H, width / W, height / H])


def discrete_map(n_runs: int):
    levels = np.arange(n_runs + 1) / float(n_runs)
    half = 0.5 / n_runs
    bounds = np.concatenate([[levels[0] - half], levels + half])
    return ListedColormap([CONSENSUS_CMAP(v) for v in levels]), BoundaryNorm(bounds, n_runs + 1), levels


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def prepare(tables_dir, method: str) -> Dict:
    k2, k3, order = consensus_tables(tables_dir, method)
    modal = order["Modal_K2"].tolist()
    boundary = next((i for i in range(1, len(modal)) if modal[i - 1] == 0 and modal[i] == 2), None)
    return {"method": method, "A": k2.to_numpy(float), "B": k3.to_numpy(float), "N": len(order),
            "exp": order["Experience"].astype(str).tolist(),
            "task": [task_short(t) for t in order["Trial_Task"]], "boundary": boundary,
            "n_runs": int(min(order["Runs_K2"].min(), order["Runs_K3"].min())),
            "freq": k3_frequencies(tables_dir, method)}


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
def axis_title(fig, N: int) -> str:
    t = f"Trials, consensus order\n(n = {N})"
    if text_w(fig, "Trials, consensus order", FONT_AXIS) > MATRIX_MM - 1.0:
        t = f"Trials, consensus\norder (n = {N})"
    return t


def x_layout(fig, surgeons: Sequence[str], N: int) -> dict:
    W, S = WIDTH_MM, MATRIX_MM
    ls = 1.1 * 25.4 / 72
    w_strip_lab = max(text_w(fig, t, FONT_SMALL) for t in ("Experience", "Task"))
    left_w = max(w_strip_lab + 1.0, 2 * FONT_AXIS * ls + 1.5)
    a_x = 0.8 + left_w
    ax_x = {"A": a_x, "B": a_x + S + left_w + 1.5}
    w_xt = max(text_w(fig, l, FONT_AXIS) for l in axis_title(fig, N).split("\n"))
    c_left = ax_x["B"] + S + max(4.5, (w_xt - S) / 2 + 1.5)
    w_letter = max(text_w(fig, s_, FONT_LABEL) for s_ in surgeons)
    letters_r = c_left + lh(FONT_AXIS) + 1.0 + w_letter
    strip_x = letters_r + 1.2
    return {"ax_x": ax_x, "c_left": c_left, "surgeon_x": c_left + lh(FONT_AXIS) / 2, "letters_r": letters_r,
            "strip_x": strip_x, "bar_x0": strip_x + 3.0 + 1.5,
            "bar_x1": W - max(2.0, 0.8 + text_w(fig, "1.0", FONT_LABEL) / 2)}


def draw_matrix(ax, values, cmap, norm, boundary):
    n = values.shape[0]
    ax.pcolormesh(values, cmap=cmap, norm=norm, shading="flat", linewidth=0, antialiased=False, rasterized=False)
    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)
    ax.set_axis_off()
    if boundary is not None and 0 < boundary < n:
        for f in (ax.axvline, ax.axhline):
            f(boundary, color="black", linewidth=BOUNDARY_PT, zorder=4)


def export_matrix_only(values, cmap, norm, boundary, out_base: Path) -> List[Path]:
    """Matrix area only: no text, axes or ticks, at exact print size (SVG, PDF, 600 dpi PNG)."""
    S = MATRIX_MM
    out_base = Path(out_base)
    files = [out_base.with_suffix(e) for e in (".svg", ".pdf", ".png")]
    with plt.rc_context(rc()):
        fig = plt.figure(figsize=(S * MM, S * MM))
        ax = fig.add_axes([0, 0, 1, 1])
        draw_matrix(ax, values, cmap, norm, boundary)
        fig.savefig(files[0], format="svg")
        fig.savefig(files[1], format="pdf")
        fig.savefig(files[2], format="png", dpi=600)
        plt.close(fig)
    return files


def draw_row(fig, ax, D, y0, rows, cats, XL, G, cmap, norm, letters, last: bool, titles: bool):
    S = MATRIX_MM
    H = fig.get_size_inches()[1] * 25.4
    ls = 1.1 * 25.4 / 72
    mat_top, title_y = y0 + G["mat_top"], y0 + G["title_y"]
    title = axis_title(fig, D["N"])
    n_lines = title.count("\n") + 1
    task_col = {t: TASK_STYLE[t][0] for t in TASK_STYLE}
    head = {"A": r"$\mathit{K}$ = 2 (directly fitted)", "B": r"$\mathit{K}$ = 3 (separately fitted)"}
    for key, letter in (("A", letters[0]), ("B", letters[1])):
        x0 = XL["ax_x"][key]
        draw_matrix(axes_mm(fig, x0, H - (mat_top + S), S, S), D[key], cmap, norm, D["boundary"])
        ax.add_patch(Rectangle((x0, mat_top), S, S, fill=False, edgecolor="black", linewidth=0.5, zorder=5))
        cw = S / D["N"]
        for i in range(D["N"]):
            ax.add_patch(Rectangle((x0 + i * cw, y0 + G["strip_exp_y"]), cw, STRIP_MM,
                                   facecolor=SKILL_COLOR_MAP.get(D["exp"][i], "#ffffff"), edgecolor="none"))
            ax.add_patch(Rectangle((x0 + i * cw, y0 + G["strip_task_y"]), cw, STRIP_MM,
                                   facecolor=task_col.get(D["task"][i], "#ffffff"), edgecolor="none"))
        for yy, lab in ((G["strip_exp_y"], "Experience"), (G["strip_task_y"], "Task")):
            ax.text(x0 - 1.0, y0 + yy + STRIP_MM / 2, lab, ha="right", va="center", fontsize=FONT_SMALL)
        ax.text(x0 - 1.5 - n_lines * FONT_AXIS * ls / 2, mat_top + S / 2, title, ha="center", va="center",
                rotation=90, fontsize=FONT_AXIS, linespacing=1.1)
        if last:
            ax.text(x0 + S / 2, mat_top + S + 1.2, title, ha="center", va="top", fontsize=FONT_AXIS, linespacing=1.1)
        ax.text(0.8 if key == "A" else XL["ax_x"]["A"] + S + 1.0, title_y, f"({letter})", ha="left", va="center",
                fontsize=FONT_PANEL, fontweight="bold")
        if titles:
            ax.text(x0 + S / 2, title_y, head[key], ha="center", va="center", fontsize=FONT_TITLE)

    bar_x0, bar_x1 = XL["bar_x0"], XL["bar_x1"]
    ax.text(XL["c_left"], title_y, f"({letters[2]})", ha="left", va="center", fontsize=FONT_PANEL, fontweight="bold")
    if titles:
        ct = r"Surgeon-level $\mathit{K}$ = 3 assignments"
        w_ct = text_w(fig, ct, FONT_TITLE)
        ax.text(min((bar_x0 + bar_x1) / 2, WIDTH_MM - 1.0 - w_ct / 2), title_y, ct, ha="center", va="center",
                fontsize=FONT_TITLE)
    c_top = y0 + G["c_top"]
    c_bottom = c_top + len(rows) * C_ROW_H
    bar_h, scale = C_ROW_H * C_BAR_FRAC, bar_x1 - bar_x0
    freq = D["freq"]
    for i, s_ in enumerate(rows):
        if s_ not in freq.index:
            print(f"[WARNING] Fig. S4 {D['method']!r}: surgeon {s_} has no K = 3 frequencies; row left empty.")
            continue
        yt = c_top + i * C_ROW_H
        yc = yt + C_ROW_H / 2
        ax.add_patch(Rectangle((XL["strip_x"], yt), 3.0, C_ROW_H, facecolor=SKILL_COLOR_MAP.get(cats.get(s_), "#ffffff"),
                               edgecolor="white", linewidth=CELL_BORDER_PT))
        ax.text(XL["letters_r"], yc, s_, ha="right", va="center", fontsize=FONT_LABEL)
        left = 0.0
        for k in CATEGORY_ORDER:
            v = float(freq.loc[s_, k])
            if v <= 0:
                continue
            fc, tc, _ = CLUSTER_GREYS[k]
            ax.add_patch(Rectangle((bar_x0 + left * scale, yc - bar_h / 2), v * scale, bar_h, facecolor=fc,
                                   edgecolor="white", linewidth=0.5))
            ax.text(bar_x0 + (left + v / 2) * scale, yc, f"{v:.2f}", ha="center", va="center", fontsize=FONT_LABEL,
                    color=tc)
            left += v
    head_lines = G["cat_head"]
    for j, l in enumerate(head_lines):
        ax.text(XL["strip_x"], c_top - 0.6 - (len(head_lines) - 1 - j) * lh(FONT_SMALL), l, ha="left", va="bottom",
                fontsize=FONT_SMALL)
    ax.text(XL["surgeon_x"], (c_top + c_bottom) / 2, "Surgeon", ha="center", va="center", rotation=90,
            fontsize=FONT_AXIS)
    ax.plot([bar_x0, bar_x1], [c_bottom + 0.6] * 2, color="black", linewidth=0.5, solid_capstyle="butt")
    for v in np.linspace(0, 1, 6):
        xv = bar_x0 + v * scale
        ax.plot([xv, xv], [c_bottom + 0.6, c_bottom + 1.5], color="black", linewidth=0.5)
        ax.text(xv, c_bottom + 2.0, "0" if v == 0 else f"{v:.1f}", ha="center", va="top", fontsize=FONT_LABEL)
    if last:
        ax.text((bar_x0 + bar_x1) / 2, c_bottom + 2.0 + FONT_LABEL * 25.4 / 72 * 1.05 + 0.8,
                "Proportion of repetitions", ha="center", va="top", fontsize=FONT_AXIS)


def render(datasets: List[Dict], rows: List[str], cats: Dict[str, str]):
    S, W = MATRIX_MM, WIDTH_MM
    lh_t, lh_s, lh_a, lh_p = lh(FONT_LABEL), lh(FONT_SMALL), lh(FONT_AXIS), lh(FONT_PANEL)
    cmap, norm, levels = discrete_map(min(D["n_runs"] for D in datasets))
    N0 = datasets[0]["N"]
    with plt.rc_context(rc()):
        mfig = plt.figure(figsize=(W * MM, 100 * MM))
        XL = x_layout(mfig, rows, N0)
        n_ax_lines = axis_title(mfig, N0).count("\n") + 1
        a_x, b_x = XL["ax_x"]["A"], XL["ax_x"]["B"]
        cb_title = wrap(mfig, CBAR_TITLE, FONT_AXIS, max(b_x + S - a_x + 12.0, XL["c_left"] - 2.0 - 0.8))
        cb_title_w = max(text_w(mfig, l, FONT_AXIS) for l in cb_title.split("\n"))
        legend_w = {}
        for head, names in (("External experience category", CATEGORY_ORDER),
                            ("Task", [MS_TASK_FULL[t] for t in MS_TASK_ORDER_SHORT])):
            legend_w[head] = (text_w(mfig, head, FONT_LABEL), [text_w(mfig, n, FONT_LABEL) for n in names])
        cluster_w = [text_w(mfig, lab, FONT_LABEL) for _, _, lab in CLUSTER_GREYS.values()]
        ct_w = text_w(mfig, r"Surgeon-level $\mathit{K}$ = 3 assignments", FONT_TITLE)
        plt.close(mfig)

    G = {"title_y": lh_p / 2 + 0.2}
    G["strip_exp_y"] = G["title_y"] + max(lh_p, lh_t) / 2 + 1.0
    G["strip_task_y"] = G["strip_exp_y"] + STRIP_MM + STRIP_GAP
    G["mat_top"] = G["strip_task_y"] + STRIP_MM + 0.6
    c_block = len(rows) * C_ROW_H
    c_top_mid = G["mat_top"] + S / 2 - c_block / 2
    room = c_top_mid - (G["title_y"] + max(lh_p, lh_t) / 2 + 0.4)
    G["cat_head"] = ["Experience", "category"] if 0.9 + 2 * lh_s <= room else ["Experience category"]
    G["c_top"] = max(c_top_mid, G["title_y"] + max(lh_p, lh_t) / 2 + 0.4 + 0.6 + len(G["cat_head"]) * lh_s)

    header_h = lh_a + 1.4
    tick_h = 2.0 + FONT_LABEL * 25.4 / 72 * 1.05
    row_h = header_h + max(G["mat_top"] + S, G["c_top"] + c_block + tick_h) + ROW_GAP_MM
    last_top = (len(datasets) - 1) * row_h
    band_y = last_top + header_h + G["mat_top"] + S + 1.2 + n_ax_lines * FONT_AXIS * 1.1 * 25.4 / 72 + 2.6
    c_leg_top = last_top + header_h + G["c_top"] + c_block + tick_h + 0.8 + FONT_AXIS * 25.4 / 72 * 1.1 + 1.8
    n_cb = cb_title.count("\n") + 1
    bar_y, cb_h = n_cb * FONT_AXIS * 1.1 * 25.4 / 72 + 0.8, 2.4
    leg1 = bar_y + cb_h + 1.5 + 1.0 + lh_t + 2.0 + lh_t / 2
    leg2 = leg1 + lh_t + 1.2
    H = max(band_y + leg2 + lh_t / 2, c_leg_top + 3 * (lh_t + 0.6)) + 1.0

    with plt.rc_context(rc()):
        fig = plt.figure(figsize=(W * MM, H * MM))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.axis("off")
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        for r, D in enumerate(datasets):
            top = r * row_h
            ax.text(0.8, top + lh_a / 2 + 0.1, D["method"], ha="left", va="center", fontsize=FONT_ROWHEAD,
                    fontweight="bold")
            ax.plot([0.8, W - 0.8], [top + lh_a + 0.6] * 2, color="black", linewidth=0.5)
            draw_row(fig, ax, D, top + header_h, rows, cats, XL, G, cmap, norm, letters[3 * r: 3 * r + 3],
                     last=r == len(datasets) - 1, titles=r == 0)

        # cluster legend stacked under the last row's panel C
        sw, step = 2.8, lh_t + 0.6
        x = min(XL["bar_x0"], W - 1.0 - max(sw + 0.9 + w for w in cluster_w))
        for i, (fc, _tc, lab) in enumerate(CLUSTER_GREYS.values()):
            yc = c_leg_top + (i + 0.5) * step
            ax.add_patch(Rectangle((x, yc - sw / 2), sw, sw, facecolor=fc, edgecolor="black", linewidth=0.25))
            ax.text(x + sw + 0.9, yc, lab, ha="left", va="center", fontsize=FONT_LABEL)

        # shared colour bar under A and B, then the experience and task legends
        cb_w = min(58.0 * S / 34.0 * 1.15, b_x + S - a_x)
        cb_x = a_x + (b_x + S - a_x - cb_w) / 2
        ax.text(max(cb_x + cb_w / 2, 0.8 + cb_title_w / 2), band_y, cb_title, ha="center", va="top",
                fontsize=FONT_AXIS, linespacing=1.1)
        cax = axes_mm(fig, cb_x, H - (band_y + bar_y + cb_h), cb_w, cb_h)
        cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", ticks=levels)
        cb.set_ticklabels(["0" if v == 0 else f"{v:.1f}" for v in levels])
        cb.outline.set_linewidth(0.5)
        cb.outline.set_edgecolor("black")
        cax.tick_params(labelsize=FONT_LABEL, length=1.5, width=0.5, color="black", labelcolor="black", pad=1.0)
        items = {"External experience category": [(n, SKILL_COLOR_MAP[n]) for n in CATEGORY_ORDER],
                 "Task": [(MS_TASK_FULL[t], TASK_STYLE[t][0]) for t in MS_TASK_ORDER_SHORT]}
        for yy, head in ((band_y + leg1, "External experience category"), (band_y + leg2, "Task")):
            hw, ws = legend_w[head]
            ax.text(0.8, yy, head, ha="left", va="center", fontsize=FONT_LABEL)
            x = 0.8 + hw + 3.0
            for (name, color), w in zip(items[head], ws):
                ax.add_patch(Rectangle((x, yy - 1.4), 2.8, 2.8, facecolor=color, edgecolor="none"))
                ax.text(x + 3.7, yy, name, ha="left", va="center", fontsize=FONT_LABEL)
                x += 3.7 + w + 3.0
    return fig


def build_figS4(tables_dir, out_dir, methods: Optional[Sequence[str]] = None) -> List[Path]:
    """Write FigS4_ablation_consensus_stability.{svg,pdf,png,tif,pptx} to ``out_dir``, plus the
    matrix-only exports ``..._matrix<letter>`` (.svg/.pdf/.png) for editing. Returns [] with a
    warning when no ablation has consensus tables."""
    datasets = []
    for m in (methods or METHODS):
        try:
            datasets.append(prepare(tables_dir, m))
        except FileNotFoundError as err:
            print(f"[WARNING] Fig. S4: {m!r} skipped ({err})")
    if not datasets:
        print("[WARNING] Fig. S4: no consensus tables found for the ablations; figure skipped")
        return []
    if len({D["n_runs"] for D in datasets}) > 1:
        print("[WARNING] Fig. S4: methods use different repetition counts; colour bar uses the smallest")
    cats = subject_categories(tables_dir)
    subjects = sorted(set().union(*[set(D["freq"].index) for D in datasets]))
    rows = [s for g in surgeon_row_groups(cats, subjects).values() for s in g]
    fig = render(datasets, rows, cats)
    files = ms_save(fig, Path(out_dir) / STEM, rc=rc())
    plt.close(fig)
    cmap, norm, _ = discrete_map(min(D["n_runs"] for D in datasets))      # same scale as render()
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for r, D in enumerate(datasets):
        for j, key in enumerate(("A", "B")):
            files += export_matrix_only(D[key], cmap, norm, D["boundary"],
                                        Path(out_dir) / f"{STEM}_matrix{letters[3 * r + j]}")
    return files
