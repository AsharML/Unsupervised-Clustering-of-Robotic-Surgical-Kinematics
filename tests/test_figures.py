"""Smoke tests for the manuscript figures: a tiny loss history (S2) and, when an evaluation
output folder is given via JIGSAWS_EVAL_TABLES, every table-based figure."""

import json
import os
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")

from jigsaws_kinclust.figures import build_fig2, build_fig3, build_fig4, build_figS2, build_figS4  # noqa: E402
from jigsaws_kinclust.figures import fig3, fig4  # noqa: E402

FORMATS = {".svg", ".pdf", ".png", ".tif", ".pptx"}


def test_figS2_from_loss_histories(tmp_path):
    phase = lambda keys: {k: [1.0, 0.8, 0.6] for k in keys}
    hist = {"warmup": phase(["train_total", "val_total", "train_mse", "val_mse", "train_tcl", "val_tcl",
                             "train_var", "val_var"]),
            "joint": phase(["train_total", "val_total", "train_mse", "val_mse", "train_kl", "val_kl",
                            "train_tcl", "val_tcl", "train_var", "val_var"])}
    mdir = tmp_path / "res" / "ConcatF" / "run"
    mdir.mkdir(parents=True)
    (mdir / "config.json").write_text(json.dumps({"loss_histories": {"rep_0_run_0": hist, "rep_0_run_1": hist}}))
    no_dec = {ph: {k: v for k, v in d.items() if "kl" not in k} for ph, d in hist.items()}
    ndir = tmp_path / "res" / "ConcatF" / "run_nodec"
    ndir.mkdir(parents=True)
    (ndir / "config.json").write_text(json.dumps({"loss_histories": {"rep_0_run_0": no_dec}}))
    files = build_figS2(tmp_path / "res", tmp_path / "out",
                        {"Proposed framework": "run", "No DEC": "run_nodec", "Missing": "absent"})
    assert all(f.is_file() and f.stat().st_size > 0 for f in files)
    for stem in ("FigS2_training_losses_Proposed_framework", "FigS2_training_losses_No_DEC",
                 "FigS2_training_losses_combined"):
        assert {f.suffix for f in files if f.stem == stem} == FORMATS
    assert "<text" in (tmp_path / "out" / "FigS2_training_losses_combined.svg").read_text(encoding="utf-8")


def test_figS2_nothing_to_plot(tmp_path):
    assert build_figS2(tmp_path / "res", tmp_path / "out", {"Proposed framework": "absent"}) == []


def test_native_pptx_exports(tmp_path):
    from pptx import Presentation
    P3 = [dict(kind="rect", x=1, y=1, w=5, h=5, fill="#3182BD", edge="#FFFFFF", lw=1.0, hatch=False),
          dict(kind="rect", x=7, y=1, w=5, h=5, fill="#FFFFFF", edge="#000000", lw=0.5, hatch=True),
          dict(kind="cbar", x=13, y=1, w=3, h=10),
          dict(kind="line", x1=0, y1=12, x2=20, y2=12, lw=1.0, color="#000000"),
          dict(kind="text", x=5, y=15, s="Surgeon", size=10, bold=True, color="#000000", ha="center",
               va="center", rot=0),
          dict(kind="text", x=2, y=8, s="Rotated", size=9, bold=False, color="#000000", ha="center",
               va="center", rot=90)]
    out3 = fig3.save_pptx(P3, 40, 30, tmp_path / "f3.pptx")
    assert len(Presentation(out3).slides[0].shapes) == len(P3)

    import pandas as pd
    mat = pd.DataFrame([[1.0, 0.2], [0.2, 1.0]])
    mats = {"mat2": fig4.export_matrix(mat, tmp_path / "m_matrixA_only", 10)}
    assert all(p.is_file() for p in mats["mat2"].values())
    P4 = [dict(kind="matrix", x=1, y=1, w=10, h=10, key="mat2"),
          dict(kind="text", x=6, y=13, runs=[("Consensus at ", False), ("K", "eq"), (" = 2", False)], size=9,
               bold=False, color="#000000", ha="center", va="center", rot=0)]
    out4 = fig4.save_pptx(P4, 30, 30, tmp_path / "f4.pptx", mats)
    slide = Presentation(out4).slides[0]
    assert [sh.name for sh in slide.shapes] == ["matrix_mat2"]      # the K label sits in mc:AlternateContent
    assert b"oMath" in slide.part.blob


@pytest.mark.skipif(not os.environ.get("JIGSAWS_EVAL_TABLES"), reason="set JIGSAWS_EVAL_TABLES to an evaluation output")
@pytest.mark.parametrize("build", [build_fig2, build_fig3, build_fig4, build_figS4])
def test_table_figures(build, tmp_path):
    files = build(Path(os.environ["JIGSAWS_EVAL_TABLES"]), tmp_path)
    if build is build_figS4 and not files:
        pytest.skip("no ablation consensus tables in JIGSAWS_EVAL_TABLES")
    assert all(f.is_file() and f.stat().st_size > 0 for f in files)
    main = [f for f in files if "_matrix" not in f.stem]
    assert {f.suffix for f in main} == FORMATS
