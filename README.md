# Skill without labels: unsupervised clustering of robotic surgical kinematics

Code for the manuscript *"Unsupervised Clustering of Robotic Surgical
Kinematics Reveals Experience-Aligned Structure and Cross-Task Surgeon
Profiles"* (M. A. Jamal, R. Behbahani Nejad and M. Nazarahari, University of
Alberta; not yet published).

The study asks whether robotic-motion representations learned **without any
skill or experience labels** group surgical performances by surgeon experience,
when tested on surgeons the model never saw. It uses the JIGSAWS da Vinci
kinematics (suturing, needle passing and knot tying; 8 surgeons, 103 trials):

- **Label-free representation.** A channel-independent patch Transformer
  learns 20-s window embeddings from 134 kinematic channels with masked
  reconstruction, temporal consistency and variance regularization, then
  Deep Embedded Clustering refines the trial embeddings.
- **Novice-expert structure in held-out surgeons.** Under leave-one-surgeon-out
  evaluation, trial clusters agreed almost perfectly with the novice-expert
  distinction (ARI 0.989, balanced accuracy 99.8%), and near-perfectly within
  each task.
- **Beyond simpler representations.** Every comparator agreed less: trial
  duration, PCA/UMAP projections of the same windows, and whole-trial
  kinematic statistics (strongest: ARI 0.738).
- **What it depends on.** Removing temporal consistency or variance
  regularization collapsed agreement; removing DEC or masking, or halving the
  window length, did not.
- **Surgeon profiles.** Centroid proximity aggregated across tasks gives
  cross-task surgeon profiles that were stable over repetitions. A separately
  fitted three-cluster solution did not reliably recover the intermediate
  category.

Experience labels are used only after clustering, to align and score clusters.

<p align="center">
  <img src="assets/social_preview.png" width="780" alt="Project card: trial consensus matrix at K = 2 showing two stable blocks that match novice and expert surgeons">
</p>

Until the paper is published, please contact the authors before reusing the
code or results.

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
