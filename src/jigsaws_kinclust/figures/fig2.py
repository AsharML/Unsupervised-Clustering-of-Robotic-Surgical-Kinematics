"""Fig. 2 -- novice-expert clustering.

(A) trial-level novice-expert centroid-proximity scores of the proposed framework
(integrated model; folds and repetitions averaged per trial), beeswarm by external
experience category; (B) novice-expert (K = 2) ARI by method: pooled integrated-model
mean +/- SD over repetitions and the mean per task-specific model.

Inputs: ``trial_assignments.csv`` and ``run_metrics.csv`` from the evaluation pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from ..evaluation.registry import PROPOSED
from ..paths import INTEGRATED_TASK
from .style import (MS_FONT_FAMILY, MS_PT_TO_MM, MS_RC, MS_TASK_ORDER_SHORT, SIZES, ms_minus, ms_save,
                    ms_task_label, ms_task_style, ms_text_width, read_table, task_short)

STEM = "Fig2_novice_expert_clustering"

# Rows of the ARI panel (display names, top to bottom).
ARI_ROWS = ["Proposed framework", "Window PCA (20 s)", "Window UMAP (20 s)", "Stat PCA + LDLJ",
            "Stat UMAP + LDLJ", "Stat UMAP (custom neighbours)", "Duration"]
# The row height is that of the 9-row variant (7.5 mm) stretched so the 7 rows fill the same height.
N_ROWS_REFERENCE = 9

CFG = {
    "width_mm": 165.0,
    "a_plot_h_mm": 40.0,
    "A_MAX_PLOT_H_MM": 60.0,
    "A_SWARM_HALF_BAND": 0.42,      # swarm stays within +/- this fraction of a row
    "A_SWARM_GAP": 1.10,            # minimum centre spacing = marker size x this
    "A_MIN_MARKER_PT": 3.0,
    "c_row_h_mm": 7.5,
    "C_AUTO_GAP": 1.15,
    "marker_pt_a": 4.0,
    "marker_pt_c": 4.5,
    "mean_ring_pt": 7.5,
    "mean_halo_pt": 2.6,
}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def collect(tables_dir, method: str = PROPOSED, rows: Sequence[str] = ARI_ROWS) -> Dict:
    trials = read_table(tables_dir, "trial_assignments.csv")
    d = trials[(trials["Method"] == method) & (trials["Folder_Task"] == INTEGRATED_TASK)]
    a = d.groupby(["Trial_ID", "True_Skill_Name", "Trial_Task"], as_index=False)["Score"].mean()
    a = pd.DataFrame({"Trial": a["Trial_ID"], "Category": a["True_Skill_Name"],
                      "Task": a["Trial_Task"].map(task_short), "Score": a["Score"]})

    runs = read_table(tables_dir, "run_metrics.csv")
    c_rows = []
    for label in rows:
        g = runs[runs["Method"] == label]
        pooled = g.loc[g["Folder_Task"] == INTEGRATED_TASK, "K2_ARI"].dropna().to_numpy(float)
        tasks = {task_short(ft): gg["K2_ARI"].mean() for ft, gg in g.groupby("Folder_Task")
                 if ft != INTEGRATED_TASK and task_short(ft)}
        if g.empty:
            print(f"[Fig. 2] no run metrics for {label!r}; row left empty")
        c_rows.append({"label": label, "pooled": pooled, "tasks": tasks})
    return {"a": a, "c_rows": c_rows}


# ---------------------------------------------------------------------------
# Panel A beeswarm
# ---------------------------------------------------------------------------
def _beeswarm(x_mm: np.ndarray, d_mm: float, obstacles: Sequence[Tuple[float, float, float]] = ()) -> np.ndarray:
    """Collision-free vertical offsets (mm); x is never changed. Markers are placed in x order,
    each at the free height nearest the row centre; `obstacles` are (x, y, r) discs to avoid."""
    x = np.asarray(x_mm, float)
    off = np.zeros(len(x))
    px, py = [], []
    side = 1.0
    for i in np.argsort(x, kind="stable"):
        blocked = []
        for xj, yj in zip(px, py):
            dx = abs(x[i] - xj)
            if dx < d_mm:
                h = np.sqrt(d_mm ** 2 - dx ** 2)
                blocked.append((yj - h, yj + h))
        for ox, oy, r in obstacles:
            dx = abs(x[i] - ox)
            if dx < r:
                h = np.sqrt(r ** 2 - dx ** 2)
                blocked.append((oy - h, oy + h))
        cands = sorted({0.0, *[e for iv in blocked for e in iv]}, key=lambda c: (round(abs(c), 9), -side * c))
        y = next(c for c in cands if all(not (lo + 1e-9 < c < hi - 1e-9) for lo, hi in blocked))
        off[i] = y
        px.append(x[i])
        py.append(y)
        if y != 0:
            side = -np.sign(y)
    return off


def _swarm(a, cats, cfg, mm_per_x, ms):
    d = ms * MS_PT_TO_MM * cfg["A_SWARM_GAP"]
    ring_r = (cfg["mean_ring_pt"] + cfg["mean_halo_pt"]) / 2 * MS_PT_TO_MM
    out = {}
    for c in cats:
        s = a.loc[a["Category"] == c, "Score"].to_numpy(float)
        obs = [(s.mean() * mm_per_x, 0.0, ring_r + d / 2)] if len(s) else []
        out[c] = _beeswarm(s * mm_per_x, d, obs) if len(s) else np.zeros(0)
    return out


def _tallest(o):
    return max((np.abs(v).max() for v in o.values() if len(v)), default=0.0)


def _panel_a_min_height(a, cats, cfg, mm_per_x) -> float:
    """Smallest panel A height (mm) at which every swarm fits its band at A_MIN_MARKER_PT."""
    return 3.0 * _tallest(_swarm(a, cats, cfg, mm_per_x, float(cfg["A_MIN_MARKER_PT"]))) / cfg["A_SWARM_HALF_BAND"] + 0.1


def _panel_a_offsets(a, cats, cfg, mm_per_x, mm_per_row):
    """Row-unit offsets per category and the marker size (markers shrink together to fit)."""
    half = cfg["A_SWARM_HALF_BAND"] * mm_per_row
    ms0 = float(cfg["marker_pt_a"])
    ms, off = ms0, _swarm(a, cats, cfg, mm_per_x, ms0)
    if _tallest(off) > half:
        for ms in np.arange(ms0 - 0.1, cfg["A_MIN_MARKER_PT"] - 1e-9, -0.1):
            off = _swarm(a, cats, cfg, mm_per_x, ms)
            if _tallest(off) <= half:
                break
        else:
            ms = float(cfg["A_MIN_MARKER_PT"])
            off = _swarm(a, cats, cfg, mm_per_x, ms)
    if _tallest(off) > half:
        scale = half / _tallest(off)
        off = {c: v * scale for c, v in off.items()}
        print(f"WARNING (Fig. 2 panel A): swarm compressed to {scale:.0%} at {ms:.1f} pt; some overlap remains")
    return {c: v / mm_per_row for c, v in off.items()}, float(ms)


# ---------------------------------------------------------------------------
# Panel B helpers
# ---------------------------------------------------------------------------
def _sd(x: np.ndarray) -> float:
    return float(np.std(x, ddof=1)) if len(x) > 1 else 0.0


def _auto_offsets(r: Dict, cfg, mm_per_x: float, rh_c: float) -> Dict[str, float]:
    """Markers sit on the row line unless they touch; touching groups are stacked one marker
    step apart, centred on the line (pooled, SU, NP, KT from top to bottom)."""
    d = cfg["marker_pt_c"] * MS_PT_TO_MM
    step = d * cfg["C_AUTO_GAP"]
    items = []
    if len(r["pooled"]):
        mu, sd = r["pooled"].mean(), _sd(r["pooled"])
        items.append(("pooled", min(mu - sd, mu) * mm_per_x - 0.3, max(mu + sd, mu) * mm_per_x + 0.3))
    for t in MS_TASK_ORDER_SHORT:
        v = r["tasks"].get(t, np.nan)
        if np.isfinite(v):
            items.append((t, v * mm_per_x - d / 2, v * mm_per_x + d / 2))
    parent = list(range(len(items)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            if items[i][1] < items[j][2] + 0.15 and items[j][1] < items[i][2] + 0.15:
                parent[root(j)] = root(i)
    groups: Dict[int, List[int]] = {}
    for i in range(len(items)):
        groups.setdefault(root(i), []).append(i)
    out = {"pooled": 0.0}
    for members in groups.values():
        k = len(members)
        for j, i in enumerate(members):
            out[items[i][0]] = ((k - 1) / 2 - j) * step / rh_c
    return out


def _legend_handles(cfg) -> List:
    handles = []
    for t in MS_TASK_ORDER_SHORT:
        c, mk = ms_task_style(t)
        handles.append(Line2D([], [], ls="none", marker=mk, ms=cfg["marker_pt_c"] + 0.5, mfc=c, mec=c,
                              label=ms_task_label(t)))
    handles.append(Line2D([], [], ls="none", marker="D", ms=cfg["marker_pt_c"], mfc="#000000", mec="#000000",
                          label="All tasks (pooled)"))
    handles.append(Line2D([], [], ls="none", marker="o", ms=cfg["mean_ring_pt"], mfc="none", mec="#000000",
                          mew=1.2, label="Category mean"))
    return handles


_LEG_KW = dict(frameon=False, handletextpad=0.3, columnspacing=1.6, borderaxespad=0)


def _legend_width_mm(handles, size: float) -> float:
    with mpl.rc_context(MS_RC):
        f = plt.figure(figsize=(8, 2))
        lg = f.legend(handles=handles, loc="center", ncol=len(handles), fontsize=size, **_LEG_KW)
        for t in lg.get_texts():
            t.set_fontfamily(MS_FONT_FAMILY)
        f.canvas.draw()
        w = lg.get_window_extent(f.canvas.get_renderer()).width / f.dpi * 25.4
        plt.close(f)
    return w


# ---------------------------------------------------------------------------
# Rendering (positions in mm on the width_mm canvas)
# ---------------------------------------------------------------------------
def render(data: Dict, cfg=CFG):
    pt = MS_PT_TO_MM
    SZ_PANEL, SZ_AXIS, SZ_TEXT, SZ_SMALL = SIZES["panel"], SIZES["axis"], SIZES["text"], SIZES["small"]
    lh = lambda s: s * 1.2 * pt
    W = cfg["width_mm"]
    rows = data["c_rows"]
    cats = ["Novice", "Intermediate", "Expert"]
    a = data["a"]
    na = a.groupby("Category")["Trial"].nunique().to_dict()
    a_labels = {c: f"{c} (n = {na.get(c, 0)})" for c in cats}
    a_note = "(not used in K = 2 metrics)"

    # ---- horizontal layout: panel A's 0..1 sits directly above panel B's 0..1 ----
    a_lab_w = max(max(ms_text_width(s, SZ_TEXT) for s in a_labels.values()), ms_text_width(a_note, SZ_SMALL))
    a_yt_x = 0.8 + lh(SZ_AXIS) / 2
    a_x0 = 0.8 + lh(SZ_AXIS) + 1.0 + a_lab_w + 1.5
    c_lab_w = max(ms_text_width(r["label"], SZ_TEXT) for r in rows)
    c_x0 = 0.8 + c_lab_w + 1.5
    c_x1 = W - 1.5 - ms_text_width("1.00", SZ_TEXT) / 2
    a_xlim, c_xlim = (-0.02, 1.02), (-0.27, 1.04)
    c_mm = lambda v: c_x0 + (v - c_xlim[0]) / (c_xlim[1] - c_xlim[0]) * (c_x1 - c_x0)
    a_x0_aligned, a_x1 = c_mm(a_xlim[0]), c_mm(a_xlim[1])
    if a_x0_aligned >= a_x0:
        a_x0 = a_x0_aligned
        a_yt_x = a_x0 - 1.5 - a_lab_w - 1.0 - lh(SZ_AXIS) / 2
    else:
        print("NOTE (Fig. 2): panel A labels too wide to align x = 0 with panel B; left edge kept")

    handles = _legend_handles(cfg)
    leg_rows = 1 if _legend_width_mm(handles, SZ_TEXT) <= W - 3.0 else 2
    dy_leg = (leg_rows - 1) * (lh(SZ_TEXT) + 0.8)

    # ---- vertical layout ----
    y_leg = 3.2
    y_lbl1 = 9.0 + dy_leg
    a_y0 = 13.5 + dy_leg
    a_h = cfg["a_plot_h_mm"]
    need = _panel_a_min_height(a, cats, cfg, (a_x1 - a_x0) / (a_xlim[1] - a_xlim[0]))
    if need > a_h:
        a_h = min(need, float(cfg["A_MAX_PLOT_H_MM"]))
    base = a_y0 + a_h
    y_xt1 = base + 1.2 + lh(SZ_TEXT) + 1.2 + lh(SZ_AXIS) / 2
    y_lbl2 = y_xt1 + lh(SZ_AXIS) / 2 + 6.0
    c_y0 = y_lbl2 + 4.5
    rh_c = float(cfg["c_row_h_mm"]) * N_ROWS_REFERENCE / max(len(rows), 1)
    c_h = len(rows) * rh_c
    c_base = c_y0 + c_h
    y_xt2 = c_base + 1.2 + lh(SZ_TEXT) + 1.2 + lh(SZ_AXIS) / 2
    H = y_xt2 + lh(SZ_AXIS) / 2 + 1.0

    with mpl.rc_context(MS_RC):
        fig = plt.figure(figsize=(W / 25.4, H / 25.4))
        fx = lambda x: x / W
        fy = lambda y: 1 - y / H
        add_ax = lambda x0, y0, w, h: fig.add_axes([fx(x0), fy(y0 + h), w / W, h / H])

        def T(x, y, s, size=SZ_TEXT, **k):
            return fig.text(fx(x), fy(y), s, fontsize=size, color=k.pop("color", "#000000"),
                            fontfamily=MS_FONT_FAMILY, **k)

        def style(ax):
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color("#000000")
                ax.spines[s].set_linewidth(0.5)
            ax.tick_params(colors="#000000", labelsize=SZ_TEXT, width=0.5, length=2.5, pad=1.5)
            for t in ax.get_xticklabels() + ax.get_yticklabels():
                t.set_fontfamily(MS_FONT_FAMILY)

        # shared legend
        n_task = len(MS_TASK_ORDER_SHORT)
        groups = [handles] if leg_rows == 1 else [handles[:n_task], handles[n_task:]]
        for r_, hs in enumerate(groups):
            leg = fig.legend(handles=hs, loc="center", bbox_to_anchor=(0.5, fy(y_leg + r_ * (lh(SZ_TEXT) + 0.8))),
                             ncol=len(hs), fontsize=SZ_TEXT, **_LEG_KW)
            for t in leg.get_texts():
                t.set_fontfamily(MS_FONT_FAMILY)
                t.set_color("#000000")

        # ---- panel A ----
        ax = add_ax(a_x0, a_y0, a_x1 - a_x0, a_h)
        style(ax)
        ax.set_xlim(*a_xlim)
        ax.set_ylim(-0.5, 2.5)
        mm_per_x = (a_x1 - a_x0) / (a_xlim[1] - a_xlim[0])
        mm_per_row = a_h / 3.0
        offs, ms_a = _panel_a_offsets(a, cats, cfg, mm_per_x, mm_per_row)
        for yi, cat in enumerate(cats):
            sub = a[a["Category"] == cat].reset_index(drop=True)
            if sub.empty:
                continue
            off = offs[cat]
            for t in MS_TASK_ORDER_SHORT:
                sel = (sub["Task"] == t).to_numpy()
                c, mk = ms_task_style(t)
                ax.plot(sub["Score"].to_numpy()[sel], yi + off[sel], ls="none", marker=mk, ms=ms_a,
                        mfc=mpl.colors.to_rgba(c, 1.0), mec=mpl.colors.to_rgba("#FFFFFF", 0.9), mew=0.3, zorder=3)
            mu = sub["Score"].mean()
            ax.plot([mu], [yi], ls="none", marker="o", ms=cfg["mean_ring_pt"], mfc="none", mec="#FFFFFF",
                    mew=cfg["mean_halo_pt"], zorder=5)
            ax.plot([mu], [yi], ls="none", marker="o", ms=cfg["mean_ring_pt"], mfc="none", mec="#000000",
                    mew=1.2, zorder=6)
        ax.axvline(0.5, color="#000000", ls=(0, (4, 2.5)), lw=0.75, zorder=2)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0.00", "0.25", "0.50", "0.75", "1.00"])
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels([])
        style(ax)
        for yi, cat in enumerate(cats):
            yc = a_y0 + a_h - (yi + 0.5) * mm_per_row
            if cat == "Intermediate":
                T(a_x0 - 1.5, yc - lh(SZ_SMALL) / 2, a_labels[cat], ha="right", va="center_baseline")
                T(a_x0 - 1.5, yc + lh(SZ_TEXT) / 2 + 0.2, a_note, SZ_SMALL, ha="right", va="center_baseline")
            else:
                T(a_x0 - 1.5, yc, a_labels[cat], ha="right", va="center_baseline")
        T((a_x0 + a_x1) / 2, y_xt1, "Novice–expert centroid-proximity score", SZ_AXIS, ha="center",
          va="center_baseline")
        T(a_yt_x, a_y0 + a_h / 2, "External experience category", SZ_AXIS, ha="center", va="center", rotation=90)
        T(0.8, y_lbl1, "(A)", SZ_PANEL, ha="left", va="center_baseline", fontweight="bold")

        # ---- panel B (ARI by method) ----
        cx = add_ax(c_x0, c_y0, c_x1 - c_x0, c_h)
        style(cx)
        n = len(rows)
        cx.set_ylim(-0.5, n - 0.5)
        cx.set_xlim(*c_xlim)
        cx.spines["left"].set_visible(False)
        cx.tick_params(axis="y", length=0)
        for y in range(n):
            cx.axhline(y, color="#D9D9D9", lw=0.4, zorder=0)
        cx.axvline(0, color="#000000", lw=0.5, zorder=1)
        cx.axvline(1, color="#000000", lw=0.5, ls=(0, (1, 1.5)), zorder=1)
        mm_per_x = (c_x1 - c_x0) / (c_xlim[1] - c_xlim[0])
        for i, r in enumerate(rows):
            y = n - 1 - i
            off = _auto_offsets(r, cfg, mm_per_x, rh_c)
            for t in MS_TASK_ORDER_SHORT:
                v = r["tasks"].get(t, np.nan)
                if np.isfinite(v):
                    c, mk = ms_task_style(t)
                    cx.plot([v], [y + off[t]], ls="none", marker=mk, ms=cfg["marker_pt_c"], mfc=c, mec=c, mew=0,
                            zorder=4)
            if len(r["pooled"]):
                cx.errorbar([r["pooled"].mean()], [y + off["pooled"]], xerr=[_sd(r["pooled"])], fmt="D",
                            ms=cfg["marker_pt_c"], mfc="#000000", mec="#000000", ecolor="#000000", elinewidth=0.75,
                            capsize=1.8, capthick=0.75, zorder=5)
            T(c_x0 - 1.5, c_y0 + (i + 0.5) * rh_c, r["label"], ha="right", va="center_baseline")
        cx.set_yticks([])
        ticks = [-0.25, 0, 0.25, 0.5, 0.75, 1.0]
        cx.set_xticks(ticks)
        cx.set_xticklabels([ms_minus(f"{t:.2f}") for t in ticks])
        style(cx)
        T((c_x0 + c_x1) / 2, y_xt2, "Novice–expert ARI", SZ_AXIS, ha="center", va="center_baseline")
        T(0.8, y_lbl2, "(B)", SZ_PANEL, ha="left", va="center_baseline", fontweight="bold")
    return fig


def build_fig2(tables_dir, out_dir, method: str = PROPOSED) -> List[Path]:
    """Write Fig2_novice_expert_clustering.{svg,pdf,png,tif} to ``out_dir``."""
    fig = render(collect(tables_dir, method))
    files = ms_save(fig, Path(out_dir) / STEM)
    plt.close(fig)
    return files
