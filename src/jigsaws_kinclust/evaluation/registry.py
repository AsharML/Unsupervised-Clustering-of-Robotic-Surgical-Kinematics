"""Methods evaluated in the manuscript: display name -> result folder.

Result folders live at ``<root>/results/<task>/<folder>``. A JSON file mapping
display names to other folder names (for example the legacy notebook folders)
can be passed to :func:`resolve_methods` to override any entry.
"""

from __future__ import annotations

import json
from pathlib import Path

PROPOSED = "Proposed framework"
STAGE1 = "Proposed framework (Stage 1)"

METHODS = {
    # Proposed model and ablations (Sections 2.2-2.4).
    PROPOSED: "PatchTST_full_20s",
    "Proposed framework (10 s)": "PatchTST_full_10s",
    "No DEC": "PatchTST_no_dec_20s",
    "No temporal consistency": "PatchTST_no_tcl_20s",
    "No variance regularization": "PatchTST_no_vcreg_20s",
    "No masking": "PatchTST_no_mask_20s",
    # Stage-1 embeddings (before DEC); used by the cluster diagnostics.
    STAGE1: "PatchTST_full_20s_stage1",
    # Comparators (Section 2.4).
    "Window PCA (20 s)": "Window_PCA_20s",
    "Window UMAP (20 s)": "Window_UMAP_20s",
    "Window PCA (10 s)": "Window_PCA_10s",
    "Window UMAP (10 s)": "Window_UMAP_10s",
    "Stat PCA": "Stat_PCA",
    "Stat UMAP": "Stat_UMAP",
    "Stat PCA + LDLJ": "Stat_PCA_LDLJ",
    "Stat UMAP + LDLJ": "Stat_UMAP_LDLJ",
    "Stat UMAP (custom neighbours)": "Stat_UMAP_customNN",
    "Duration": "Duration",
}

ABLATIONS = ["No DEC", "No temporal consistency", "No variance regularization", "No masking",
             "Proposed framework (10 s)"]


def load_overrides(path) -> dict:
    """Read a JSON object ``{display name: folder}``."""
    with open(Path(path), "r", encoding="utf-8") as handle:
        overrides = json.load(handle)
    if not isinstance(overrides, dict):
        raise ValueError(f"{path} must hold a JSON object mapping display names to folders")
    return {str(k): str(v) for k, v in overrides.items()}


def resolve_methods(overrides: dict | None = None, names=None) -> dict:
    """Registry with ``overrides`` applied, optionally restricted to ``names``.

    Override keys that are not in :data:`METHODS` are added as extra methods.
    """
    methods = dict(METHODS)
    methods.update(overrides or {})
    if names is not None:
        unknown = [n for n in names if n not in methods]
        if unknown:
            raise KeyError(f"Unknown method(s) {unknown}; known: {list(methods)}")
        methods = {n: methods[n] for n in names}
    return methods
