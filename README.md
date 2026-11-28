# jigsaws-kinclust

Code for *Unsupervised Clustering of Robotic Surgical Kinematics Reveals Experience-Aligned Structure and Cross-Task Surgeon Profiles* (manuscript in preparation).

A channel-independent patch Transformer learns kinematic window embeddings from the JIGSAWS robotic kinematics. Training uses masked reconstruction, temporal consistency and variance regularization, followed by Deep Embedded Clustering on trial means. K-means fitted on training-fold trials then groups held-out surgeons' trials, and centroid proximity is aggregated into cross-task surgeon profiles. Experience labels are never used for fitting.

## Layout

| Path | Methods section |
|---|---|
| `src/jigsaws_kinclust/kinematics.py` | 2.1, Table 1, Supplementary S1: 134 derived channels from the raw JIGSAWS kinematics |
| `src/jigsaws_kinclust/windowing.py` | 2.1: 608-sample (20 s) and 304-sample (10 s) windows, terminal-window rule |
| `src/jigsaws_kinclust/dataset.py` | 2.1, 2.2.3: per-fold robust scaling, batches of complete trials |
| `src/jigsaws_kinclust/model.py` | 2.2: patching, masking, encoder, decoder, cross-channel integration, DEC layer |
| `src/jigsaws_kinclust/losses.py` | 2.3: Eqs. 3–5, 8–9 |
| `src/jigsaws_kinclust/training.py` | 2.3, 2.5.1: two-stage training, LOUO, seeds, ablation variants |
| `src/jigsaws_kinclust/comparators/` | 2.4: Duration, Window PCA/UMAP, Stat PCA/UMAP (+LDLJ, custom neighbours) |
| `src/jigsaws_kinclust/evaluation/` | 2.5: k-means, alignment, affinities, metrics, profiles, stability, consensus, cluster diagnostics |
| `src/jigsaws_kinclust/figures/` | Figs. 2–4, Supplementary Figs. S2 and S4, each as SVG (editable text), PDF, 600 dpi PNG, 600 dpi TIFF (RGB, LZW) and PPTX (native editable shapes for Figs. 3–4, a 600 dpi picture otherwise) |
| `scripts/` | Command-line launchers |

Everything runs from the original JIGSAWS release. `scripts/build_kinematics.py` reads the 76 raw columns per sample (column order from the JIGSAWS readme) and writes the 134 derived channels to `<root>/kinematics/<Task>F.pkl`.

## Setup

```
conda env create -f environment.yml
conda activate jigsaws-kinclust
pip install -e .[dev,figures]
```

## Data layout

Every script takes `--root` (each folder can be overridden, e.g. `--results-dir`):

```
<root>/JIGSAWS/<Task>/<Task>/kinematics/AllGestures/ raw JIGSAWS kinematics
<root>/JIGSAWS/<Task>/<Task>/transcriptions/        JIGSAWS gesture transcriptions
<root>/kinematics/<Task>F.pkl                       134-channel trial tables (written by build_kinematics.py)
<root>/metadata/C_<Task>.csv                        participant, trial, GRS items, experience label
<root>/windows/  <root>/results/                    written by the scripts
```

Tasks: `Knot_TyingF`, `Needle_PassingF`, `SuturingF` and the integrated set `ConcatF`.

## Reproducing the paper

```
# Derived kinematic channels from the raw JIGSAWS files
python scripts/build_kinematics.py --root <root>

# Proposed framework, ablations and the 10-s sensitivity (5 seeds x LOUO, all tasks)
python scripts/run_model.py --root <root> --variant full --seconds 20
python scripts/run_model.py --root <root> --variant no_dec --seconds 20     # also no_tcl, no_vcreg, no_mask
python scripts/run_model.py --root <root> --variant full --seconds 10

# Comparators
python scripts/run_comparator.py --root <root> --method all

# Evaluation tables, cluster diagnostics, figures
python scripts/run_evaluation.py --root <root> --out <tables>
python scripts/run_diagnostics.py --root <root> --out <diagnostics>
python scripts/figures/make_figures.py --tables <tables> --results <root>/results --out <figures>
```

Each fold writes `results/<task>/<method>/clustering_outputs_run<i>.npz`, where i runs over repetitions × held-out surgeons. Stage-1 embeddings go to `<method>_stage1`. `run_evaluation.py --folders map.json` points the evaluation at differently named result folders.

## Tests

```
pytest
```
