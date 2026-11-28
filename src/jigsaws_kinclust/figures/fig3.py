"""Fig. 3 -- evidence-source centroid-proximity heatmap.

Mean (over repetitions) surgeon profile of the proposed framework for each evidence
source: task-specific models (SU, NP, KT) | integrated model (all tasks) | integrated
model with one task omitted. Rows: Novice, Intermediate, Expert, alphabetical within each.

Inputs: ``surgeon_profiles.csv`` and ``subject_labels.csv``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from ..evaluation.profiles import INTEGRATED_SOURCE
from ..evaluation.registry import PROPOSED
from .style import (MS_FONT_FAMILY, MS_PT_TO_MM, MS_RC, MS_TASK_ORDER_SHORT, MS_TEXT_COLOR, PROFILE_CMAP, SIZES,
                    SKILL_COLOR_MAP, ms_fmt2, ms_save, ms_text_width, ms_wrap, read_table, subject_categories,
                    surgeon_row_groups)

STEM = "Fig3_evidence_source_profiles"

CFG = {
    "width_mm": 165.0,
    "row_h_mm": 7.0,
    "group_gap_mm": 2.0,           # white gap between column groups (1 pt rule in its centre)
    "block_gap_mm": 0.0,           # extra gap between row groups
    "text_white_threshold": 0.6,   # cell text white when score >= this
    "cbar_text_w_mm": 16.0,        # wrap width of the colour-bar notes
    "hatch_color": "#BDBDBD",
    "hatch_spacing_mm": 1.1,
}


def columns(order=MS_TASK_ORDER_SHORT) -> List[Dict]:
    """SU, NP, KT | All tasks | NP + KT, SU + KT, SU + NP (omission i sits under task i)."""
    cols = [{"key": f"{t} only", "label": t, "group": "task"} for t in order]
    cols.append({"key": INTEGRATED_SOURCE, "label": "All tasks", "group": "all"})
    for t in order:
        cols.append({"key": f"All - {t}", "label": " + ".join(o for o in order if o != t), "group": "omit"})
    return cols


def profile_means(tables_dir, method: str = PROPOSED) -> pd.DataFrame:
    """Unrounded mean over repetitions, surgeon x evidence source."""
    p = read_table(tables_dir, "surgeon_profiles.csv")
    p = p[p["Method"] == method].copy()
    p["Subject"] = p["Subject"].astype(str)
    keys = [c["key"] for c in columns()]
    return p.groupby(["Subject", "Evidence_Source"])["Profile"].mean().unstack().reindex(columns=keys)


def _wrap_hy(s: str, size: float, max_w: float) -> List[str]:
    """Word wrap that may also break after a hyphen (expert-|aligned)."""
    return [l.replace("- ", "-") for l in ms_wrap(s.replace("-", "- "), size, False, max_w)]


# ---------------------------------------------------------------------------
# Layout in millimetres (y downward) -> list of primitives
# ---------------------------------------------------------------------------
def layout(mean: pd.DataFrame, rows: Dict[str, List[str]], cats: Dict[str, str], cfg=CFG):
    P: List[Dict] = []

    def T(x, y, s, size, **k):
        P.append(dict(kind="text", x=x, y=y, s=s, size=size, bold=k.get("bold", False),
                      color=k.get("color", MS_TEXT_COLOR), ha=k.get("ha", "center"), va=k.get("va", "center"),
                      rot=k.get("rot", 0)))

    def R(x, y, w, h, **k):
        P.append(dict(kind="rect", x=x, y=y, w=w, h=h, fill=k.get("fill"), edge=k.get("edge"),
                      lw=k.get("lw", 0), hatch=k.get("hatch", False)))

    def L(x1, y1, x2, y2, lw):
        P.append(dict(kind="line", x1=x1, y1=y1, x2=x2, y2=y2, lw=lw, color="#000000"))

    W = cfg["width_mm"]
    cols = columns()
    SZ_HEADER, SZ_AXIS, SZ_TEXT, SZ_SMALL = SIZES["header"], SIZES["axis"], SIZES["text"], SIZES["small"]
    rh, bg, gg = cfg["row_h_mm"], cfg["block_gap_mm"], cfg["group_gap_mm"]
    groups = [(g, list(v)) for g, v in rows.items() if len(v)]
    lh_t, lh_a, lh_s = SZ_TEXT * 1.2 * MS_PT_TO_MM, SZ_AXIS * 1.2 * MS_PT_TO_MM, SZ_SMALL * 1.2 * MS_PT_TO_MM

    # ---- horizontal budget ----
    x = 0.8
    x_ytitle = x + lh_a / 2
    x += lh_a + 0.8
    order = [s for _, members in groups for s in members]
    x_lab_right = x + max(ms_text_width(s, SZ_TEXT) for s in order)
    x = x_lab_right + 1.2
    strip_w = 3.0
    x_strip = x
    x += strip_w + 1.0
    x_cat = x
    x += max(ms_text_width(s, SZ_SMALL) for s in ["Novice", "Intermediate", "Expert"]) + 1.8
    hx0 = x
    cb_name = "Novice–expert centroid-proximity score"
    ann = {1.0: "1 = expert-aligned centroid", 0.5: "0.5 = equal distance", 0.0: "0 = novice-aligned centroid"}
    ann_w_max = float(cfg["cbar_text_w_mm"])
    ann_lines = {k: _wrap_hy(v, SZ_SMALL, ann_w_max) for k, v in ann.items()}
    ann_w = max(ms_text_width(l, SZ_SMALL) for v in ann_lines.values() for l in v)
    tick_len, cb_w = 1.0, 3.5
    x_right = W - 1.5
    nc_lines = ["Not computed"] if ms_text_width("Not computed", SZ_TEXT) <= ann_w_max else ["Not", "computed"]
    nc_w = max(ms_text_width(l, SZ_TEXT) for l in nc_lines)
    n_rows = sum(len(v) for _, v in groups)
    heat_h = n_rows * rh + (len(groups) - 1) * bg
    x_cb1 = x_right - max(tick_len + 0.8 + ann_w, 1.0 + nc_w)
    x_ann = x_cb1 + tick_len + 0.8
    x_cb0 = x_cb1 - cb_w
    cb_title = ms_wrap(cb_name, SZ_AXIS, False, heat_h - 2)
    x_cbt = x_cb0 - 1.2 - len(cb_title) * lh_a
    hx1 = x_cbt - 2.0 - 0.5
    cw = (hx1 - hx0 - 2 * gg) / len(cols)
    col_x, xx = [], hx0
    for i in range(len(cols)):
        if i in (3, 4):
            xx += gg
        col_x.append(xx)
        xx += cw
    group_span = {g: (min(col_x[i] for i, c in enumerate(cols) if c["group"] == g),
                      max(col_x[i] for i, c in enumerate(cols) if c["group"] == g) + cw) for g in ("task", "all", "omit")}

    # ---- group headers ----
    hdr = {"task": ("Task-specific profiles", "(separate single-task models)"),
           "all": ("Integrated profile", "(all-task model)"),
           "omit": ("Task-omission profiles", "(all-task model, one task omitted)")}
    hdr_lines = {}
    for g, (h, sub) in hdr.items():
        span = group_span[g][1] - group_span[g][0] + gg - 0.6
        hdr_lines[g] = ([(l, SZ_HEADER, True) for l in ms_wrap(h, SZ_HEADER, True, span)]
                        + [(l, SZ_TEXT, False) for l in ms_wrap(sub, SZ_TEXT, False, span)])
    hdr_h = max(sum(sz * 1.2 * MS_PT_TO_MM for _, sz, _ in v) for v in hdr_lines.values())
    y_bracket = 0.8 + hdr_h + 0.8
    hy0 = y_bracket + 1.6
    for g, lines in hdr_lines.items():
        x0g, x1g = group_span[g]
        xc = (x0g + x1g) / 2
        yb = y_bracket - 0.7
        for l, sz, b in reversed(lines):
            h = sz * 1.2 * MS_PT_TO_MM
            T(xc, yb - h / 2, l, sz, bold=b)
            yb -= h
        L(x0g + 0.3, y_bracket, x1g - 0.3, y_bracket, 0.75)
        L(x0g + 0.3, y_bracket, x0g + 0.3, y_bracket + 1.0, 0.75)
        L(x1g - 0.3, y_bracket, x1g - 0.3, y_bracket + 1.0, 0.75)

    # ---- rows ----
    row_y, yy = {}, hy0
    for gi, (_, members) in enumerate(groups):
        if gi:
            yy += bg
        for s in members:
            row_y[s] = yy
            yy += rh
    hy1 = yy
    to_hex = lambda v: mpl.colors.to_hex(PROFILE_CMAP(float(np.clip(v, 0, 1))))
    for s in order:
        y = row_y[s]
        T(x_lab_right, y + rh / 2, str(s), SZ_TEXT, ha="right")
        R(x_strip, y, strip_w, rh, fill=SKILL_COLOR_MAP.get(cats.get(s), "#FFFFFF"), edge="#FFFFFF", lw=1.0)
        T(x_cat, y + rh / 2, cats.get(s, ""), SZ_SMALL, ha="left")
        for i, c in enumerate(cols):
            v = mean.loc[s, c["key"]] if s in mean.index else np.nan
            if np.isfinite(v):
                R(col_x[i], y, cw, rh, fill=to_hex(v), edge="#FFFFFF", lw=1.0)
                T(col_x[i] + cw / 2, y + rh / 2, ms_fmt2(v), SZ_TEXT,
                  color="#FFFFFF" if v >= cfg["text_white_threshold"] else "#000000")
            else:
                R(col_x[i], y, cw, rh, fill="#FFFFFF", edge="#FFFFFF", lw=1.0, hatch=True)
                T(col_x[i] + cw / 2, y + rh / 2, "—", SZ_TEXT)
    T(x_strip, hy0 - 0.9, "Category", SZ_SMALL, ha="left", va="bottom")
    T(x_ytitle, (hy0 + hy1) / 2, "Surgeon", SZ_AXIS, rot=90)
    for i in (3, 4):
        xr = col_x[i] - gg / 2
        L(xr, hy0, xr, hy1, 1.0)

    # ---- column labels, x-axis title ----
    y_cl = hy1 + 1.2 + lh_t / 2
    for i, c in enumerate(cols):
        T(col_x[i] + cw / 2, y_cl, c["label"], SZ_TEXT)
    y_xt = y_cl + lh_t / 2 + 1.4 + lh_a / 2
    T((hx0 + hx1) / 2, y_xt, "Evidence source", SZ_AXIS)

    # ---- colour bar (right) ----
    cb_y0, cb_y1 = hy0, hy1
    P.append(dict(kind="cbar", x=x_cb0, y=cb_y0, w=cb_w, h=cb_y1 - cb_y0))
    R(x_cb0, cb_y0, cb_w, cb_y1 - cb_y0, fill=None, edge="#000000", lw=0.5)
    for j, l in enumerate(cb_title):
        T(x_cbt + lh_a / 2 + j * lh_a, (cb_y0 + cb_y1) / 2, l, SZ_AXIS, rot=90)
    for v, lines in ann_lines.items():
        yv = cb_y1 - v * (cb_y1 - cb_y0)
        L(x_cb1, yv, x_cb1 + tick_len, yv, 0.75)
        n = len(lines)
        y_first = yv if v == 1.0 else (yv - n * lh_s if v == 0.0 else yv - n * lh_s / 2)
        for j, l in enumerate(lines):
            T(x_ann, y_first + (j + 0.5) * lh_s, l, SZ_SMALL, ha="left")
    sw = 3.5
    y_sw = cb_y1 + 1.6
    R(x_cb0, y_sw, cb_w, sw, fill="#FFFFFF", edge="#000000", lw=0.5, hatch=True)
    for j, l in enumerate(nc_lines):
        T(x_cb1 + 1.0, y_sw + (j + 0.5) * lh_t, l, SZ_TEXT, ha="left")
    y_end_right = y_sw + max(sw, len(nc_lines) * lh_t)
    H = max(y_xt + lh_a / 2, y_end_right) + 0.8
    return P, W, H


def render(P, W, H, cfg=CFG):
    with mpl.rc_context(MS_RC):
        fig = plt.figure(figsize=(W / 25.4, H / 25.4))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.axis("off")
        for p in P:
            k = p["kind"]
            if k == "rect":
                if p["hatch"]:
                    clip = Rectangle((p["x"], p["y"]), p["w"], p["h"], facecolor="#FFFFFF", edgecolor="none", zorder=1)
                    ax.add_patch(clip)
                    sp = cfg["hatch_spacing_mm"]
                    for c0 in np.arange(-p["h"], p["w"] + sp, sp):
                        ln, = ax.plot([p["x"] + c0, p["x"] + c0 + p["h"]], [p["y"], p["y"] + p["h"]],
                                      color=cfg["hatch_color"], lw=0.5, zorder=1.5, solid_capstyle="butt")
                        ln.set_clip_path(clip)
                    if p["edge"]:
                        ax.add_patch(Rectangle((p["x"], p["y"]), p["w"], p["h"], facecolor="none",
                                               edgecolor=p["edge"], lw=p["lw"], zorder=2))
                else:
                    ax.add_patch(Rectangle((p["x"], p["y"]), p["w"], p["h"], facecolor=p["fill"] or "none",
                                           edgecolor=p["edge"] or "none", lw=p["lw"],
                                           zorder=3 if p["fill"] is None else 1))
            elif k == "cbar":
                grad = np.linspace(1, 0, 512)[:, None]
                ax.imshow(grad, cmap=PROFILE_CMAP, vmin=0, vmax=1, aspect="auto", interpolation="bilinear",
                          extent=(p["x"], p["x"] + p["w"], p["y"] + p["h"], p["y"]), zorder=1)
            elif k == "line":
                ax.plot([p["x1"], p["x2"]], [p["y1"], p["y2"]], color=p["color"], lw=p["lw"], zorder=4,
                        solid_capstyle="butt")
            elif k == "text":
                ax.text(p["x"], p["y"], p["s"], fontsize=p["size"], color=p["color"], fontfamily=MS_FONT_FAMILY,
                        fontweight="bold" if p["bold"] else "normal", ha=p["ha"],
                        va={"center": "center_baseline"}.get(p["va"], p["va"]),
                        rotation=p["rot"], rotation_mode="anchor", zorder=6)
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
    return fig


# ---------------------------------------------------------------------------
# Native editable PowerPoint export (slide = figure at print size, every element a shape)
# ---------------------------------------------------------------------------
def save_pptx(P, W, H, path: Path, cfg=CFG) -> Path:
    """Every primitive of ``layout`` as an editable PowerPoint shape: cells and swatches as
    rectangles (hatched "not computed" cells as a pattern fill), the colour bar as a gradient
    fill, rules as connectors and every label as a text box in Arial at its print size."""
    from lxml import etree
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.dml import MSO_PATTERN
    from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
    from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
    from pptx.oxml.ns import qn
    from pptx.util import Mm, Pt

    prs = Presentation()
    prs.slide_width, prs.slide_height = Mm(W), Mm(H)
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    rgb = lambda h: RGBColor.from_string(h.lstrip("#").upper())

    def no_shadow(shp):
        # drop the theme style (it adds a drop shadow); fill and line are always set explicitly
        st = shp._element.find(qn("p:style"))
        if st is not None:
            shp._element.remove(st)

    def add_text(p):
        lh = p["size"] * 1.25 * MS_PT_TO_MM
        tw = ms_text_width(p["s"], p["size"], p["bold"]) * 1.06 + 0.6
        if p["rot"]:
            tb = sl.shapes.add_textbox(Mm(p["x"] - tw / 2), Mm(p["y"] - lh / 2), Mm(tw), Mm(lh))
            tb.rotation = 270
            align = PP_ALIGN.CENTER
        else:
            x0 = {"left": p["x"], "center": p["x"] - tw / 2, "right": p["x"] - tw}[p["ha"]]
            y0 = {"center": p["y"] - lh / 2, "bottom": p["y"] - lh, "top": p["y"]}[p["va"]]
            tb = sl.shapes.add_textbox(Mm(x0), Mm(y0), Mm(tw), Mm(lh))
            align = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[p["ha"]]
        tf = tb.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.word_wrap = False
        tf.auto_size = MSO_AUTO_SIZE.NONE
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        para = tf.paragraphs[0]
        para.alignment = align
        run = para.add_run()
        run.text = p["s"]
        f = run.font
        f.name, f.size, f.bold = "Arial", Pt(p["size"]), p["bold"]
        f.color.rgb = rgb(p["color"])

    for p in P:
        k = p["kind"]
        if k in ("rect", "cbar"):
            shp = sl.shapes.add_shape(MSO_SHAPE.RECTANGLE, Mm(p["x"]), Mm(p["y"]), Mm(p["w"]), Mm(p["h"]))
            if k == "cbar":
                spPr = shp._element.spPr
                for tag in ("a:solidFill", "a:noFill", "a:gradFill"):
                    for e in spPr.findall(qn(tag)):
                        spPr.remove(e)
                grad = etree.Element(qn("a:gradFill"), rotWithShape="1")
                gs = etree.SubElement(grad, qn("a:gsLst"))
                for pos in np.linspace(0, 1, 11):              # vertical bar: 1 at top
                    g = etree.SubElement(gs, qn("a:gs"), pos=str(int(round(pos * 100000))))
                    etree.SubElement(g, qn("a:srgbClr"),
                                     val=mpl.colors.to_hex(PROFILE_CMAP(1 - pos)).lstrip("#").upper())
                etree.SubElement(grad, qn("a:lin"), ang="5400000", scaled="0")
                spPr.insert(1, grad)
                shp.line.fill.background()
            elif p["hatch"]:
                shp.fill.patterned()
                shp.fill.pattern = MSO_PATTERN.WIDE_DOWNWARD_DIAGONAL
                shp.fill.fore_color.rgb = rgb(cfg["hatch_color"])
                shp.fill.back_color.rgb = rgb("#FFFFFF")
            elif p["fill"]:
                shp.fill.solid()
                shp.fill.fore_color.rgb = rgb(p["fill"])
            else:
                shp.fill.background()
            if k == "rect":
                if p.get("edge") and p["lw"] > 0:
                    shp.line.color.rgb = rgb(p["edge"])
                    shp.line.width = Pt(p["lw"])
                else:
                    shp.line.fill.background()
            no_shadow(shp)
        elif k == "line":
            c = sl.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Mm(p["x1"]), Mm(p["y1"]), Mm(p["x2"]), Mm(p["y2"]))
            c.line.color.rgb = rgb(p["color"])
            c.line.width = Pt(p["lw"])
            no_shadow(c)
        elif k == "text":
            add_text(p)
    prs.save(str(path))
    return Path(path)


def build_fig3(tables_dir, out_dir, method: str = PROPOSED) -> List[Path]:
    """Write Fig3_evidence_source_profiles.{svg,pdf,png,tif,pptx} to ``out_dir`` (native editable PPTX)."""
    mean = profile_means(tables_dir, method)
    cats = subject_categories(tables_dir)
    rows = surgeon_row_groups(cats, mean.index)
    P, W, H = layout(mean, rows, cats)
    fig = render(P, W, H)
    files = ms_save(fig, Path(out_dir) / STEM, pptx=False)
    plt.close(fig)
    files.append(save_pptx(P, W, H, Path(out_dir) / f"{STEM}.pptx"))
    return files
