"""Comparator representations (Section 2.4).

Every comparator is fitted inside each LOUO fold on training-surgeon data only,
applied unchanged to the held-out surgeon, and writes one vector per trial in
the same ``clustering_outputs_run<i>.npz`` format as ``training.py``.
"""

WINDOW_PCA_20S = "Window_PCA_20s"
WINDOW_UMAP_20S = "Window_UMAP_20s"
WINDOW_PCA_10S = "Window_PCA_10s"
WINDOW_UMAP_10S = "Window_UMAP_10s"
STAT_PCA = "Stat_PCA"
STAT_UMAP = "Stat_UMAP"
STAT_PCA_LDLJ = "Stat_PCA_LDLJ"
STAT_UMAP_LDLJ = "Stat_UMAP_LDLJ"
STAT_UMAP_CUSTOM_NN = "Stat_UMAP_customNN"
DURATION = "Duration"

# Window comparators: name -> (projection, window seconds).
WINDOW_METHODS = {
    WINDOW_PCA_20S: ("pca", 20),
    WINDOW_UMAP_20S: ("umap", 20),
    WINDOW_PCA_10S: ("pca", 10),
    WINDOW_UMAP_10S: ("umap", 10),
}
# Whole-trial statistical comparators: name -> (projection, include LDLJ, custom UMAP neighbours).
STAT_METHODS = {
    STAT_PCA: ("pca", False, False),
    STAT_UMAP: ("umap", False, False),
    STAT_PCA_LDLJ: ("pca", True, False),
    STAT_UMAP_LDLJ: ("umap", True, False),
    STAT_UMAP_CUSTOM_NN: ("umap", False, True),
}
COMPARATORS = (*WINDOW_METHODS, *STAT_METHODS, DURATION)


def run_comparator(paths, task: str, name: str, seeds=None, log=print):
    """Run comparator ``name`` for ``task``; returns the output directory."""
    from ..training import SEEDS
    seeds = tuple(SEEDS if seeds is None else seeds)
    if name in WINDOW_METHODS:
        from .window_projection import run_window_projection
        projection, seconds = WINDOW_METHODS[name]
        return run_window_projection(paths, task, name, projection, seconds, seeds, log=log)
    if name in STAT_METHODS:
        from .stat_features import run_stat_projection
        projection, ldlj, custom_nn = STAT_METHODS[name]
        return run_stat_projection(paths, task, name, projection, seeds, include_ldlj=ldlj,
                                   custom_neighbours=custom_nn, log=log)
    if name == DURATION:
        from .duration import run_duration
        return run_duration(paths, task, name, seeds, log=log)
    raise ValueError(f"Unknown comparator {name!r}; choose one of {COMPARATORS}.")
