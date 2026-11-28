"""Fig. 4 -- consensus matrices and surgeon-level K = 3 assignments of the proposed framework.

(A) K = 2 and (B) K = 3 trial consensus matrices of the integrated model in the shared
trial order (with external-experience and task strips, used for annotation only);
(C) per-surgeon frequency of each aligned K = 3 cluster across repetitions.

Inputs: ``consensus/<method>_K2.csv``, ``_K3.csv``, ``_order.csv``, ``k3_surgeon_frequencies.csv``
and ``subject_labels.csv`` (surgeon order and categories as in Fig. 3).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle

from ..evaluation.registry import PROPOSED
from .style import (CATEGORY_ORDER, CONSENSUS_CMAP, MS_FONT_FAMILY, MS_PT_TO_MM, MS_RC, MS_TASK_FULL,
                    MS_TASK_ORDER_SHORT, SIZES, SKILL_COLOR_MAP, consensus_tables, k3_frequencies,
                    ms_save, ms_task_style, ms_text_width, ms_wrap, subject_categories, surgeon_row_groups,
                    task_short)

STEM = "Fig4_consensus_and_surgeon_assignments"

CFG = {"width_mm": 165.0, "matrix_mm": 30.0, "C_ROW_H_MM": 5.0, "C_BLOCK_GAP_MM": 0.0,
       "LEGEND_CLEARANCE_MM": 3.0}

CLUSTER_COLORS = {"Novice": ("#D9D9D9", "#000000"), "Intermediate": ("#969696", "#000000"),
                  "Expert": ("#404040", "#FFFFFF")}
CLUSTER_LABELS = {"Novice": "Novice-aligned cluster", "Intermediate": "Intermediate-aligned cluster",
                  "Expert": "Expert-aligned cluster"}
LEVELS = np.round(np.linspace(0, 1, 6), 1)          # the only values possible with R = 5
# Equation-style K: Cambria italic (the PowerPoint equation font), STIX/DejaVu Serif as fallbacks.
EQ_FONTS = ["Cambria", "Cambria Math", "STIXGeneral", "DejaVu Serif"]


def level_colors() -> List[str]:
    return [mpl.colors.to_hex(CONSENSUS_CMAP(v)) for v in LEVELS]


def _balanced_wrap(s: str, size: float, max_w: float) -> List[str]:
    """One line if it fits; else the two-line break with the shortest longer line; else word wrap."""
    if ms_text_width(s, size) <= max_w:
        return [s]
    w = s.split(" ")
    best = None
    for i in range(1, len(w)):
        a, b = " ".join(w[:i]), " ".join(w[i:])
        m = max(ms_text_width(a, size), ms_text_width(b, size))
        if m <= max_w and (best is None or m < best[0]):
            best = (m, [a, b])
    return best[1] if best else ms_wrap(s, size, False, max_w)


def run_width(s: str, kind, size: float, bold: bool = False) -> float:
    """Width (mm) of one text run. kind: False = upright, True = italic, "eq" = equation K."""
    if kind == "eq":
        from matplotlib.textpath import TextToPath
        fp = FontProperties(family=EQ_FONTS, size=size, style="italic")
        return TextToPath().get_text_width_height_descent(s, fp, False)[0] * MS_PT_TO_MM
    return ms_text_width(s, size, bold, italic=bool(kind))


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def collect(tables_dir, method: str = PROPOSED) -> Dict:
    mat2, mat3, order = consensus_tables(tables_dir, method)
    cats = subject_categories(tables_dir)
    freq = k3_frequencies(tables_dir, method)
    return {"mat2": mat2, "mat3": mat3, "order": order["Trial_ID"].tolist(),
            "modal2": order["Modal_K2"].to_numpy(),
            "exp": order["Experience"].astype(str).tolist(),
            "task": [task_short(t) or str(t) for t in order["Trial_Task"]],
            "freq": freq, "cats": cats, "rows": surgeon_row_groups(cats, freq.index)}


def block_boundary(modal2) -> int:
    """Number of trials in the first (novice-aligned) modal K = 2 block."""
    labs = pd.Series(modal2)
    first = sorted(labs.dropna().unique())[0]
    return int((labs == first).sum())


# ---------------------------------------------------------------------------
# Layout (mm, y downward) -> primitives
# ---------------------------------------------------------------------------
def layout(data: Dict, cfg=CFG):
    P: List[Dict] = []
    lh = lambda s: s * 1.2 * MS_PT_TO_MM
    SZ_PANEL, SZ_AXIS, SZ_TEXT, SZ_SMALL = SIZES["panel"], SIZES["axis"], SIZES["text"], SIZES["small"]
    SZ_TITLE = SZ_TEXT

    def T(x, y, s, size=SZ_TEXT, **k):
        P.append(dict(kind="text", x=x, y=y, runs=k.get("runs") or [(s, False)], size=size, bold=k.get("bold", False),
                      color=k.get("color", "#000000"), ha=k.get("ha", "center"), va=k.get("va", "center"),
                      rot=k.get("rot", 0)))

    def R(x, y, w, h, fill=None, edge=None, lw=0.0):
        P.append(dict(kind="rect", x=x, y=y, w=w, h=h, fill=fill, edge=edge, lw=lw))

    def L(x1, y1, x2, y2, lw=0.5):
        P.append(dict(kind="line", x1=x1, y1=y1, x2=x2, y2=y2, lw=lw, color="#000000"))

    tw = lambda s, size=SZ_TEXT, bold=False: ms_text_width(s, size, bold)
    runs_w = lambda runs, size, bold=False: sum(run_width(s, it, size, bold) for s, it in runs)
    W, M = cfg["width_mm"], cfg["matrix_mm"]
    N = len(data["order"])
    nb = block_boundary(data["modal2"])

    # ---- left: A, B ----
    y_text_lab = ["Experience", "Task"]
    lab_w = max(tw(t_, SZ_SMALL) for t_ in y_text_lab)
    ax_lines = ["Trials, consensus order", f"(n = {N})"]
    if tw(ax_lines[0], SZ_AXIS) > M - 1.0:
        ax_lines = ["Trials, consensus", f"order (n = {N})"]
    left_w = max(lab_w + 1.0, len(ax_lines) * lh(SZ_AXIS) + 1.4)
    a_x0 = 0.8 + left_w
    gap_ab = max(lab_w + 1.0, len(ax_lines) * lh(SZ_AXIS) + 1.4) + 1.5
    K_ = lambda k, rest: [("K", "eq"), (f" = {k}{rest}", False)]
    w_ax = max(tw(l, SZ_AXIS) for l in ax_lines)
    w_ta, w_tb = runs_w(K_(2, " (directly fitted)"), SZ_TITLE), runs_w(K_(3, " (separately fitted)"), SZ_TITLE)
    w_lb = tw("(B)", SZ_PANEL, bold=True)
    x_lb = max(a_x0 + M + 0.8, a_x0 + M / 2 + w_ta / 2 + 1.5)
    gap_ab = max(gap_ab, w_ax - M + 2.0, (x_lb + w_lb + 1.0 + w_tb / 2 - M / 2) - (a_x0 + M))
    b_x0 = a_x0 + M + gap_ab
    ab_x1 = b_x0 + M

    # ---- panel C geometry ----
    groups_c = [list(g) for g in data["rows"].values() if len(g)]
    rows_c = [s_ for g in groups_c for s_ in g]
    cats = data["cats"]
    c_left = ab_x1 + max(6.0, (w_tb - M) / 2 + 1.5, (w_ax - M) / 2 + 1.5)
    c_ytitle = c_left + lh(SZ_AXIS) / 2
    c_lab_r = c_left + lh(SZ_AXIS) + 1.0 + max(tw(s_) for s_ in rows_c)
    c_strip = c_lab_r + 1.2
    c_x0 = c_strip + 3.0 + 1.5
    cat_head = ["Experience", "category"]
    c_x1 = W - max(2.0, 0.8 + tw("1.0") / 2)
    c_bars_w = c_x1 - c_x0

    # ---- vertical ----
    y_title = 0.8 + lh(SZ_TITLE) / 2 + 0.6
    strip_h = 1.6
    strip_gap = max(0.5, 0.95 * lh(SZ_SMALL) - strip_h)
    s_y0 = y_title + lh(SZ_TITLE) / 2 + 1.6
    m_y0 = s_y0 + 2 * strip_h + 2 * strip_gap
    m_y1 = m_y0 + M

    for x_letter, x0, letter, runs in [(0.8, a_x0, "A", K_(2, " (directly fitted)")),
                                       (x_lb, b_x0, "B", K_(3, " (separately fitted)"))]:
        T(x_letter, y_title, f"({letter})", SZ_PANEL, bold=True, ha="left")
        T(x0 + M / 2, y_title, None, size=SZ_TITLE, runs=runs, ha="center")

    task_col = {t: ms_task_style(t)[0] for t in MS_TASK_ORDER_SHORT}
    cw = M / N
    for x0, key in [(a_x0, "mat2"), (b_x0, "mat3")]:
        for k, (vals, cmapd) in enumerate([(data["exp"], SKILL_COLOR_MAP), (data["task"], task_col)]):
            yy = s_y0 + k * (strip_h + strip_gap)
            i, v = 0, list(vals)
            while i < N:                      # merge runs of equal colour into one rectangle
                j = i
                while j + 1 < N and v[j + 1] == v[i]:
                    j += 1
                R(x0 + i * cw, yy, (j - i + 1) * cw, strip_h, fill=cmapd.get(str(v[i]), "#FFFFFF"))
                i = j + 1
            T(x0 - 1.0, yy + strip_h / 2, y_text_lab[k], SZ_SMALL, ha="right")
        P.append(dict(kind="matrix", x=x0, y=m_y0, w=M, h=M, key=key))
        R(x0, m_y0, M, M, fill=None, edge="#000000", lw=0.5)
        if 0 < nb < N:
            L(x0 + nb * cw, m_y0, x0 + nb * cw, m_y1, 0.5)
            L(x0, m_y0 + nb * cw, x0 + M, m_y0 + nb * cw, 0.5)
        for j, l in enumerate(ax_lines):
            T(x0 + M / 2, m_y1 + 1.0 + (j + 0.5) * lh(SZ_AXIS), l, SZ_AXIS)
            T(x0 - 1.4 - (len(ax_lines) - 1 - j + 0.5) * lh(SZ_AXIS), m_y0 + M / 2, l, SZ_AXIS, rot=90)

    # shared 6-level colour bar under A and B
    cols = level_colors()
    cb_title = _balanced_wrap("Consensus (proportion of repetitions with the same assignment)", SZ_AXIS,
                              max(c_left - 2.0 - 0.8, 20.0))
    y_cbt = m_y1 + 1.0 + len(ax_lines) * lh(SZ_AXIS) + 2.2 + lh(SZ_AXIS) / 2
    cb_w_total = min(2 * M + gap_ab, 72.0 * M / 30.0)
    cb_x0 = (a_x0 + ab_x1) / 2 - cb_w_total / 2
    for j, l in enumerate(cb_title):
        T(max((a_x0 + ab_x1) / 2, 0.8 + tw(l, SZ_AXIS) / 2), y_cbt + j * lh(SZ_AXIS), l, SZ_AXIS)
    cb_y0 = y_cbt + (len(cb_title) - 1) * lh(SZ_AXIS) + lh(SZ_AXIS) / 2 + 0.8
    cb_h = 2.8
    bw = cb_w_total / 6
    for k, v in enumerate(LEVELS):
        R(cb_x0 + k * bw, cb_y0, bw, cb_h, fill=cols[k])
        L(cb_x0 + (k + 0.5) * bw, cb_y0 + cb_h, cb_x0 + (k + 0.5) * bw, cb_y0 + cb_h + 0.8, 0.5)
        T(cb_x0 + (k + 0.5) * bw, cb_y0 + cb_h + 1.1 + lh(SZ_TEXT) / 2, "0" if v == 0 else f"{v:.1f}")
    R(cb_x0, cb_y0, cb_w_total, cb_h, fill=None, edge="#000000", lw=0.5)
    y_left_end = cb_y0 + cb_h + 1.1 + lh(SZ_TEXT)

    # ---- panel C ----
    rh, bg, sq = cfg["C_ROW_H_MM"], cfg["C_BLOCK_GAP_MM"], 2.8
    entries = [(CLUSTER_LABELS[k], CLUSTER_COLORS[k][0]) for k in CATEGORY_ORDER]
    c_title_runs = [("Surgeon-level ", False), ("K", "eq"), (" = 3 assignments", False)]
    w_ct = runs_w(c_title_runs, SZ_TITLE)
    x_ct = min(max(c_x0 + c_bars_w / 2, c_left + tw("(C)", SZ_PANEL, bold=True) + 2.0 + w_ct / 2), W - 1.5 - w_ct / 2)
    T(x_ct, y_title, None, size=SZ_TITLE, runs=c_title_runs)
    T(c_left, y_title, "(C)", SZ_PANEL, bold=True, ha="left")
    head_h = 0.9 + len(cat_head) * lh(SZ_SMALL)
    leg_step = lh(SZ_TEXT) + 0.6
    c_y0 = s_y0 + head_h
    row_y, yy = {}, c_y0
    for gi, g in enumerate(groups_c):
        if gi:
            yy += bg
        for s in g:
            row_y[s] = yy
            yy += rh
    c_y1 = yy
    freq = data["freq"]
    segs = []
    for s in rows_c:
        x = c_x0
        for k in CATEGORY_ORDER:
            f = float(freq.loc[s, k]) if s in freq.index else 0.0
            if f > 0:
                segs.append((s, k, x, f * c_bars_w, f))
                x += f * c_bars_w
    seg_pt = SZ_TEXT if all(tw(f"{f:.2f}", SZ_TEXT) <= w_ - 0.6 for _, _, _, w_, f in segs) else SZ_SMALL
    for s in rows_c:
        y = row_y[s]
        T(c_lab_r, y + rh / 2, s, ha="right")
        R(c_strip, y, 3.0, rh, fill=SKILL_COLOR_MAP.get(cats.get(s), "#FFFFFF"), edge="#FFFFFF", lw=1.0)
    for s, k, x, w_, f in segs:
        fill, tcol = CLUSTER_COLORS[k]
        R(x, row_y[s] + 0.45, w_, rh - 0.9, fill=fill, edge="#FFFFFF", lw=0.5)
        T(x + w_ / 2, row_y[s] + rh / 2, f"{f:.2f}", seg_pt, color=tcol)
    for j, l in enumerate(cat_head):
        T(c_strip, c_y0 - 0.9 - (len(cat_head) - 1 - j) * lh(SZ_SMALL), l, SZ_SMALL, ha="left", va="bottom")
    T(c_ytitle, (c_y0 + c_y1) / 2, "Surgeon", SZ_AXIS, rot=90)
    L(c_x0, c_y1 + 0.4, c_x1, c_y1 + 0.4, 0.5)
    for v in np.linspace(0, 1, 6):
        xv = c_x0 + v * c_bars_w
        L(xv, c_y1 + 0.4, xv, c_y1 + 1.4, 0.5)
        T(xv, c_y1 + 1.8 + lh(SZ_TEXT) / 2, "0" if v == 0 else f"{v:.1f}")
    y_xc = c_y1 + 1.8 + lh(SZ_TEXT) + 1.0 + lh(SZ_AXIS) / 2
    T(c_x0 + c_bars_w / 2, y_xc, "Proportion of repetitions", SZ_AXIS)
    c_bottom_rows = c_y1
    # cluster legend stacked under panel C
    leg_w = max(sq + 0.9 + tw(e) for e, _ in entries)
    lx = min(c_x0, W - 1.5 - leg_w)
    ly0 = y_xc + lh(SZ_AXIS) / 2 + 1.8
    for k, (e, c) in enumerate(entries):
        y = ly0 + (k + 0.5) * leg_step
        R(lx, y - sq / 2, sq, sq, fill=c, edge="#000000", lw=0.25)
        T(lx + sq + 0.9, y, e, ha="left")
    c_bottom_axis = ly0 + 3 * leg_step
    x_axis_left = min(c_x0 - tw("0") / 2 - 0.5, lx - 0.5)

    # ---- experience and task legends under the colour bar, clear of panel C ----
    gap = float(cfg["LEGEND_CLEARANCE_MM"])
    y_l = y_left_end + 2.0 + lh(SZ_TEXT) / 2
    leg_rows = [("External experience category", [(e, SKILL_COLOR_MAP[e]) for e in CATEGORY_ORDER]),
                ("Task", [(MS_TASK_FULL[t], task_col[t]) for t in MS_TASK_ORDER_SHORT])]
    for title, ents in leg_rows:
        x_t = tw(title) + 2.5
        x_end = 0.8 + x_t + sum(sq + 0.9 + tw(e) + 2.5 for e, _ in ents) - 2.5
        need = y_l
        if x_end > c_left:
            need = max(need, c_bottom_rows + gap + lh(SZ_TEXT) / 2)
        if x_end > x_axis_left:
            need = max(need, c_bottom_axis + gap + lh(SZ_TEXT) / 2)
        y_l = need
        T(0.8, y_l, title, ha="left")
        x = 0.8 + x_t
        for e, c in ents:
            R(x, y_l - sq / 2, sq, sq, fill=c)
            x += sq + 0.9
            T(x, y_l, e, ha="left")
            x += tw(e) + 2.5
        y_l += lh(SZ_TEXT) + 1.2
    H = max(y_l - 1.2 - lh(SZ_TEXT) / 2, c_bottom_axis) + 1.0
    return P, W, H


def render(P, W, H, data: Dict):
    with mpl.rc_context(MS_RC):
        fig = plt.figure(figsize=(W / 25.4, H / 25.4))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.axis("off")
        cmap = mpl.colors.ListedColormap(level_colors())
        for p in P:
            k = p["kind"]
            if k == "matrix":
                idx = np.clip(np.round(data[p["key"]].to_numpy(float) * 5).astype(int), 0, 5)
                n = idx.shape[0]
                xs = p["x"] + np.arange(n + 1) * p["w"] / n
                ys = p["y"] + np.arange(n + 1) * p["h"] / n
                ax.pcolormesh(xs, ys, idx, cmap=cmap, vmin=-0.5, vmax=5.5, edgecolors="face", linewidth=0,
                              antialiased=False, shading="flat", zorder=1)
            elif k == "rect":
                ax.add_patch(Rectangle((p["x"], p["y"]), p["w"], p["h"], facecolor=p["fill"] or "none",
                                       edgecolor=p["edge"] or "none", lw=p["lw"],
                                       zorder=3 if p["fill"] is None else 2))
            elif k == "line":
                ax.plot([p["x1"], p["x2"]], [p["y1"], p["y2"]], color=p["color"], lw=p["lw"], zorder=4,
                        solid_capstyle="butt")
            elif k == "text":
                runs = p["runs"]
                widths = [run_width(s, it, p["size"], p["bold"]) for s, it in runs]
                va = {"center": "center_baseline"}.get(p["va"], p["va"])
                if p["rot"]:
                    ax.text(p["x"], p["y"], "".join(s for s, _ in runs), fontsize=p["size"], color=p["color"],
                            fontfamily=MS_FONT_FAMILY, fontweight="bold" if p["bold"] else "normal", ha="center",
                            va=va, rotation=p["rot"], rotation_mode="anchor", zorder=6)
                    continue
                total = sum(widths)
                x = {"left": p["x"], "center": p["x"] - total / 2, "right": p["x"] - total}[p["ha"]]
                for (s, it), w in zip(runs, widths):
                    ax.text(x, p["y"], s, fontsize=p["size"], color=p["color"],
                            fontfamily=EQ_FONTS if it == "eq" else MS_FONT_FAMILY,
                            fontweight="bold" if p["bold"] else "normal", fontstyle="italic" if it else "normal",
                            ha="left", va=va, zorder=6, gid="equation" if it == "eq" else None)
                    x += w
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
    return fig


# ---------------------------------------------------------------------------
# Matrix-only exports and native editable PowerPoint export
# ---------------------------------------------------------------------------
def export_matrix(mat: pd.DataFrame, out_base: Path, side_mm: float) -> Dict[str, Path]:
    """Matrix area only (no text, axes or ticks) at exact print size: SVG, PDF and a 600 dpi PNG
    rebuilt from the integer level array (no resampling blur). The PNG is the PPTX picture."""
    cols = level_colors()
    idx = np.clip(np.round(mat.to_numpy(float) * 5).astype(int), 0, 5)
    cmap = mpl.colors.ListedColormap(cols)
    out_base = Path(out_base)
    out = {}
    fig = plt.figure(figsize=(side_mm / 25.4, side_mm / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    n = idx.shape[0]
    ax.pcolormesh(np.arange(n + 1), np.arange(n + 1), idx, cmap=cmap, vmin=-0.5, vmax=5.5,
                  edgecolors="face", linewidth=0, antialiased=False, shading="flat")
    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)
    out["svg"] = out_base.with_suffix(".svg")
    with mpl.rc_context(MS_RC):
        fig.savefig(out["svg"], format="svg")
    out["pdf"] = out_base.with_suffix(".pdf")
    fig.savefig(out["pdf"], format="pdf")
    plt.close(fig)
    from PIL import Image
    px = int(round(side_mm / 25.4 * 600))
    rgb = (np.array([mpl.colors.to_rgb(c) for c in cols]) * 255).round().astype(np.uint8)[idx]
    Image.fromarray(rgb).resize((px, px), Image.NEAREST).save(out_base.with_suffix(".png"), dpi=(600, 600))
    out["png"] = out_base.with_suffix(".png")
    return out


def _pptx_equation(tb, size: float, color: str = "000000") -> bool:
    """Turn the "K" run of a text box into a PowerPoint equation (OMML), as the equation editor
    stores it: mc:AlternateContent with the equation in mc:Choice (PowerPoint 2010+) and the
    plain-text box as mc:Fallback for other readers."""
    from copy import deepcopy

    from lxml import etree
    NS_MC = "http://schemas.openxmlformats.org/markup-compatibility/2006"
    NS_A14 = "http://schemas.microsoft.com/office/drawing/2010/main"
    NS_M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
    NS_A = "http://schemas.openxmlformats.org/drawingml/2006/main"
    sp = tb._element
    parent = sp.getparent()
    idx = parent.index(sp)
    eq_sp = deepcopy(sp)
    k_runs = [r for r in eq_sp.iter(f"{{{NS_A}}}r") if (r.findtext(f"{{{NS_A}}}t") or "") == "K"]
    if len(k_runs) != 1:
        return False
    r = k_runs[0]
    m_wrap = etree.Element(f"{{{NS_A14}}}m", nsmap={"a14": NS_A14})
    omath = etree.SubElement(m_wrap, f"{{{NS_M}}}oMath", nsmap={"m": NS_M})
    mr = etree.SubElement(omath, f"{{{NS_M}}}r")
    rpr = etree.SubElement(mr, f"{{{NS_A}}}rPr", lang="en-US", sz=str(int(round(size * 100))), i="1")
    sf = etree.SubElement(rpr, f"{{{NS_A}}}solidFill")
    etree.SubElement(sf, f"{{{NS_A}}}srgbClr", val=color)
    etree.SubElement(rpr, f"{{{NS_A}}}latin", typeface="Cambria Math", panose="02040503050406030204",
                     pitchFamily="18", charset="0")
    etree.SubElement(rpr, f"{{{NS_A}}}cs", typeface="Cambria Math", panose="02040503050406030204",
                     pitchFamily="18", charset="0")
    etree.SubElement(mr, f"{{{NS_M}}}t").text = "\U0001D43E"          # mathematical italic capital K
    r.addprevious(m_wrap)
    r.getparent().remove(r)
    # fallback: the K run in Cambria italic (plain text) for readers without equation support
    for fr in sp.iter(f"{{{NS_A}}}r"):
        if (fr.findtext(f"{{{NS_A}}}t") or "") == "K":
            frpr = fr.find(f"{{{NS_A}}}rPr")
            lat = frpr.find(f"{{{NS_A}}}latin")
            if lat is None:
                lat = etree.SubElement(frpr, f"{{{NS_A}}}latin")
            lat.set("typeface", "Cambria")
    ac = etree.Element(f"{{{NS_MC}}}AlternateContent", nsmap={"mc": NS_MC})
    ch = etree.SubElement(ac, f"{{{NS_MC}}}Choice", nsmap={"a14": NS_A14}, Requires="a14")
    fb = etree.SubElement(ac, f"{{{NS_MC}}}Fallback")
    parent.insert(idx, ac)
    ch.append(eq_sp)
    fb.append(sp)                                  # moves the original box into the fallback
    return True


def save_pptx(P, W, H, path: Path, mats: Dict[str, Dict[str, Path]]) -> Path:
    """Editable PowerPoint version: matrices as the 600 dpi matrix-only pictures, everything else
    as native shapes and text boxes; the italic K becomes a PowerPoint equation."""
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
    from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
    from pptx.oxml.ns import qn
    from pptx.util import Mm, Pt

    prs = Presentation()
    prs.slide_width, prs.slide_height = Mm(W), Mm(H)
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    rgb = lambda h: RGBColor.from_string(h.lstrip("#").upper())

    def plain(shp):
        st = shp._element.find(qn("p:style"))
        if st is not None:
            shp._element.remove(st)

    for p in P:
        k = p["kind"]
        if k == "matrix":
            pic = sl.shapes.add_picture(str(mats[p["key"]]["png"]), Mm(p["x"]), Mm(p["y"]), Mm(p["w"]), Mm(p["h"]))
            pic.name = f"matrix_{p['key']}"
        elif k == "rect":
            shp = sl.shapes.add_shape(MSO_SHAPE.RECTANGLE, Mm(p["x"]), Mm(p["y"]), Mm(p["w"]), Mm(p["h"]))
            if p["fill"]:
                shp.fill.solid()
                shp.fill.fore_color.rgb = rgb(p["fill"])
            else:
                shp.fill.background()
            if p["edge"] and p["lw"] > 0:
                shp.line.color.rgb = rgb(p["edge"])
                shp.line.width = Pt(p["lw"])
            else:
                shp.line.fill.background()
            plain(shp)
        elif k == "line":
            c = sl.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Mm(p["x1"]), Mm(p["y1"]), Mm(p["x2"]), Mm(p["y2"]))
            c.line.color.rgb = rgb(p["color"])
            c.line.width = Pt(p["lw"])
            plain(c)
        elif k == "text":
            runs = p["runs"]
            lhm = p["size"] * 1.25 * MS_PT_TO_MM
            tw = sum(run_width(s, it, p["size"], p["bold"]) for s, it in runs) * 1.06 + 0.6
            if p["rot"]:
                tb = sl.shapes.add_textbox(Mm(p["x"] - tw / 2), Mm(p["y"] - lhm / 2), Mm(tw), Mm(lhm))
                tb.rotation = 270
                al = PP_ALIGN.CENTER
            else:
                x0 = {"left": p["x"], "center": p["x"] - tw / 2, "right": p["x"] - tw}[p["ha"]]
                y0 = {"center": p["y"] - lhm / 2, "bottom": p["y"] - lhm, "top": p["y"]}[p["va"]]
                tb = sl.shapes.add_textbox(Mm(x0), Mm(y0), Mm(tw), Mm(lhm))
                al = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[p["ha"]]
            tf = tb.text_frame
            tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
            tf.word_wrap = False
            tf.auto_size = MSO_AUTO_SIZE.NONE
            tf.vertical_anchor = MSO_ANCHOR.MIDDLE
            para = tf.paragraphs[0]
            para.alignment = al
            for s, it in runs:
                r = para.add_run()
                r.text = s
                f = r.font
                f.name, f.size, f.bold, f.italic = "Arial", Pt(p["size"]), p["bold"], bool(it)
                f.color.rgb = rgb(p["color"])
            if any(it == "eq" for _, it in runs):
                if not _pptx_equation(tb, p["size"], p["color"].lstrip("#").upper()):
                    print("[Fig. 4] could not convert K to an equation in:", "".join(s for s, _ in runs))
    prs.save(str(path))
    return Path(path)


def build_fig4(tables_dir, out_dir, method: str = PROPOSED) -> List[Path]:
    """Write Fig4_consensus_and_surgeon_assignments.{svg,pdf,png,tif,pptx} to ``out_dir`` (native
    editable PPTX), plus the matrix-only exports ``..._matrixA_only`` (K = 2) and ``..._matrixB_only``
    (K = 3) as .svg/.pdf/.png for editing."""
    data = collect(tables_dir, method)
    out_dir = Path(out_dir)
    P, W, H = layout(data)
    fig = render(P, W, H, data)
    files = ms_save(fig, out_dir / STEM, pptx=False)
    plt.close(fig)
    mats = {k: export_matrix(data[k], out_dir / f"{STEM}_matrix{'A' if k == 'mat2' else 'B'}_only", CFG["matrix_mm"])
            for k in ("mat2", "mat3")}
    files.append(save_pptx(P, W, H, out_dir / f"{STEM}.pptx", mats))
    return files + [f for m in mats.values() for f in m.values()]
