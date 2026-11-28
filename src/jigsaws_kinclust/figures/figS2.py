"""Supplementary Fig. S2 -- training and held-out loss trajectories.

One figure per trained method, plus a combined figure (one row per method): every active (non-zero) loss component, warm-up (Stage 1)
and joint (Stage 2) epochs stitched, mean +/- SD over folds and repetitions; solid =
training, dashed = held-out (monitoring only), dotted = stage transition.

Input: ``loss_histories`` in ``<results>/<task>/<folder>/config.json`` (written by
:mod:`jigsaws_kinclust.training`: ``{"rep_<r>_run_<f>": {"warmup": {...}, "joint": {...}}}``
with ``train_``/``val_`` ``total``, ``mse``, ``tcl``, ``var`` and ``kl`` series).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..evaluation.registry import ABLATIONS, PROPOSED, resolve_methods
from ..paths import INTEGRATED_TASK
from .style import method_slug, ms_save

STEM = "FigS2_training_losses"
METHODS = [PROPOSED, *ABLATIONS]

COLORS = {"reconstruction": "#0072B2", "dec_kl": "#009E73", "temporal_consistency": "#CC79A7",
          "variance": "#E69F00", "total": "#111111"}
LABELS = {"reconstruction": "Reconstruction", "dec_kl": "DEC (KL)", "temporal_consistency": "Temporal\nconsistency",
          "variance": "Variance", "total": "Total (weighted)"}
HISTORY_KEYS = {"reconstruction": ("train_mse", "val_mse"), "dec_kl": ("train_kl", "val_kl"),
                "temporal_consistency": ("train_tcl", "val_tcl"), "variance": ("train_var", "val_var"),
                "total": ("train_total", "val_total")}
PANEL_ORDER = ["reconstruction", "dec_kl", "temporal_consistency", "variance", "total"]

RC = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 9,
      "axes.labelsize": 9.5, "axes.titlesize": 10, "xtick.labelsize": 8.5,
      "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "axes.linewidth": 0.8, "lines.linewidth": 1.3,
      "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600, "figure.facecolor": "white",
      "axes.facecolor": "white", "legend.frameon": True, "legend.fancybox": False, "legend.borderpad": 0.4,
      "legend.labelspacing": 0.3, "legend.handlelength": 2.0}
SAVE_RC = {**RC, "svg.fonttype": "none"}          # SVG keeps text as editable text


def load_loss_histories(method_dir) -> List[Dict]:
    with open(Path(method_dir) / "config.json", "r", encoding="utf-8") as handle:
        histories = json.load(handle).get("loss_histories") or {}
    values = histories.values() if isinstance(histories, dict) else histories
    return [v for v in values if isinstance(v, dict)]


def _phase_len(histories, phase) -> int:
    return max((len(v) for h in histories for k, v in (h.get(phase) or {}).items()
                if isinstance(v, list) and k.startswith(("train_", "val_"))), default=0)


def _fit(raw, n) -> np.ndarray:
    raw = np.asarray(raw, dtype=float)
    if n == 0:
        return np.asarray([], dtype=float)
    if raw.size == 0:
        return np.full(n, np.nan)
    if raw.size < n:
        return np.pad(raw, (0, n - raw.size), constant_values=np.nan)
    return raw[:n]


def stitched(histories, key):
    """Rows = folds, columns = warm-up epochs followed by joint epochs."""
    nw, nj = _phase_len(histories, "warmup"), _phase_len(histories, "joint")
    if nw + nj == 0:
        return None, nw, nj
    m = np.asarray([np.concatenate([_fit((h.get("warmup") or {}).get(key, []), nw),
                                    _fit((h.get("joint") or {}).get(key, []), nj)]) for h in histories], dtype=float)
    if m.size == 0 or np.all(np.isnan(m)):
        return None, nw, nj
    return m, nw, nj


def _active(*ms) -> bool:
    """An unused loss is recorded as all zeros; such components get no panel."""
    return any(m is not None and np.any(np.isfinite(m) & (m != 0.0)) for m in ms)


def _band(ax, x, m, color, is_val):
    if m is None or np.all(np.isnan(m)):
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # DEC has no warm-up: all-NaN columns
        mean, sd = np.nanmean(m, axis=0), np.nanstd(m, axis=0, ddof=1)
    ok = ~np.isnan(mean)
    ax.plot(x[ok], mean[ok], color=color, linestyle="--" if is_val else "-", solid_capstyle="round")
    ax.fill_between(x[ok], mean[ok] - sd[ok], mean[ok] + sd[ok], color=color, alpha=0.15, linewidth=0)


def _format(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(0.8)
        ax.spines[s].set_color("#333333")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.3, color="#B0B0B0")
    ax.tick_params(axis="both", length=3.5, width=0.8, colors="#333333")


def _panels(histories):
    """Active components as (comp, train matrix, held-out matrix, n warm-up, n joint)."""
    panels = []
    for comp in PANEL_ORDER:
        tr, nw, nj = stitched(histories, HISTORY_KEYS[comp][0])
        va, _, _ = stitched(histories, HISTORY_KEYS[comp][1])
        if _active(tr, va):
            panels.append((comp, tr, va, nw, nj))
    return panels


def _draw_panel(ax, letter, comp, x, tr, va, nw):
    ax.text(-0.30, 1.04, f"({letter})", transform=ax.transAxes, fontsize=10.5, fontweight="bold",
            va="bottom", ha="left", color="#111111")
    _band(ax, x, tr, COLORS[comp], False)
    _band(ax, x, va, COLORS[comp], True)
    if nw > 0:
        ax.axvline(nw, color="#555555", linestyle=":", linewidth=1.4)
    ax.set_xlim(0, len(x))
    ax.set_ylabel(LABELS[comp])
    ax.set_xlabel("Epoch")
    _format(ax)


def _legend_items(stage: bool):
    handles = [Line2D([0], [0], color="black", linestyle="-", linewidth=1.5),
               Line2D([0], [0], color="black", linestyle="--", linewidth=1.5)]
    labels = ["Training", "Held-out\n(monitoring only)"]
    if stage:
        handles.append(Line2D([0], [0], color="#555555", linestyle=":", linewidth=1.4))
        labels.append("Stage 1 / Stage 2\ntransition")
    handles.append(Patch(facecolor="#BBBBBB", alpha=0.5, edgecolor="none"))
    labels.append("± 1 SD across runs")
    return handles, labels


def render(histories):
    """Supplement layout: panels in a 3-column grid at page width (165 mm); the shared
    legend fills the first free grid slot (bottom right for the five-panel full model)."""
    panels = _panels(histories)
    if not panels:
        return None
    nw = panels[0][3]
    x = np.arange(1, nw + panels[0][4] + 1)
    with plt.rc_context(RC):
        n_cols = 3
        n_rows = int(np.ceil((len(panels) + 1) / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(165 / 25.4, 2.45 * n_rows), squeeze=False)
        fig.subplots_adjust(left=0.085, right=0.985, bottom=0.10, top=0.93, wspace=0.52, hspace=0.55)
        axes = axes.flatten()
        for i, (comp, tr, va, _, _) in enumerate(panels):
            _draw_panel(axes[i], chr(ord("A") + i), comp, x, tr, va, nw)
        for ax in axes[len(panels):]:
            ax.axis("off")
        handles, labels = _legend_items(nw > 0)
        axes[len(panels)].legend(handles, labels, loc="center", frameon=False, handlelength=2.6,
                                 labelspacing=0.7, fontsize=8.5)
    return fig


def render_combined(per_method: Dict[str, List[Dict]]):
    """One row per method, one column per loss component (union of the active components; a
    component a method does not use is marked "Not used"), same panels as :func:`render`, one
    legend at the bottom."""
    rows = [(name, _panels(h)) for name, h in per_method.items()]
    rows = [(name, p) for name, p in rows if p]
    if not rows:
        return None
    comps = [c for c in PANEL_ORDER if any(p[0] == c for _, ps in rows for p in ps)]
    n_rows, n_cols = len(rows), len(comps)
    stage = any(ps[0][3] > 0 for _, ps in rows)
    with plt.rc_context(RC):
        fig_h = 3.0 * n_rows + 0.6
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.9 * n_cols + 0.5, fig_h), squeeze=False)
        fig.subplots_adjust(left=0.07,
                            right=0.985, bottom=0.85 / fig_h, top=1 - 0.35 / fig_h,
                            wspace=0.38, hspace=0.45)
        i = 0
        for r, (name, ps) in enumerate(rows):
            by_comp = {p[0]: p for p in ps}
            nw = ps[0][3]
            x = np.arange(1, nw + ps[0][4] + 1)
            for c, comp in enumerate(comps):
                ax = axes[r, c]
                if comp not in by_comp:
                    ax.axis("off")
                    ax.text(0.5, 0.5, f"{LABELS[comp]}:\nnot used", transform=ax.transAxes, ha="center",
                            va="center", color="#666666")
                    continue
                _, tr, va, _, _ = by_comp[comp]
                _draw_panel(ax, chr(ord("A") + i) if i < 26 else f"A{chr(ord('A') + i - 26)}", comp, x, tr, va, nw)
                i += 1
            pos = axes[r, 0].get_position()
            fig.text(0.006, (pos.y0 + pos.y1) / 2, name, rotation=90, ha="left", va="center",
                     fontsize=11, fontweight="bold", color="#222222")
        handles, labels = _legend_items(stage)
        fig.legend(handles, labels, loc="lower center", ncol=len(handles), frameon=False, fontsize=9.5,
                   bbox_to_anchor=(0.5, 0.0))
    return fig


def _save(fig, base: Path) -> List[Path]:
    return ms_save(fig, base, rc=SAVE_RC, bbox_inches="tight")


def build_figS2(results_dir, out_dir, methods: Optional[Dict[str, str]] = None,
                task: str = INTEGRATED_TASK) -> List[Path]:
    """One FigS2_training_losses_<method> per method with loss histories, plus the combined
    FigS2_training_losses_combined (one row per method), each as .svg/.pdf/.png/.tif/.pptx.

    ``methods`` maps display name -> result folder (default: proposed framework and ablations
    from the registry); folders are looked up in ``<results_dir>/<task>/``.
    """
    methods = methods if methods is not None else resolve_methods(names=METHODS)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files, found = [], {}
    for name, folder in methods.items():
        mdir = Path(results_dir) / task / folder
        if not (mdir / "config.json").is_file():
            print(f"[WARNING] Fig. S2: {name!r}: no config.json in {mdir}; skipped")
            continue
        histories = load_loss_histories(mdir)
        fig = render(histories) if histories else None
        if fig is None:
            print(f"[WARNING] Fig. S2: {name!r}: no loss histories; skipped")
            continue
        found[name] = histories
        files += _save(fig, out_dir / f"{STEM}_{method_slug(name)}")
        plt.close(fig)
    fig = render_combined(found) if found else None
    if fig is None:
        print("[WARNING] Fig. S2: no method has loss histories; combined figure skipped")
    else:
        if len(found) < len(methods):
            print(f"[WARNING] Fig. S2: combined figure has {len(found)} of {len(methods)} methods "
                  f"({', '.join(found)})")
        files += _save(fig, out_dir / f"{STEM}_combined")
        plt.close(fig)
    return files
