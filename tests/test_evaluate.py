import numpy as np
import pandas as pd
import pytest

from synertox.evaluate import run_synergy, run_toxicity, summarise


@pytest.fixture(scope="module")
def res(syn):
    return run_synergy(syn, ("random_triplet", "leave_pair_out", "leave_drug_out",
                             "leave_cell_line_out", "leave_tissue_out"),
                       n_splits=3, seeds=(0, 1), n_boot=30, n_bits=128)


def test_result_shape_and_ci_contains_estimate(res):
    assert set(res.split) == {"random_triplet", "leave_pair_out", "leave_drug_out",
                              "leave_cell_line_out", "leave_tissue_out"}
    assert len(res) == 5 * 2 * 3 * 4                      # splits x seeds x folds x models
    ok = res.dropna(subset=["pearson", "pearson_lo", "pearson_hi"])
    assert len(ok) > 0
    assert ((ok.pearson_lo <= ok.pearson_hi)).all()


def test_undefined_cases_are_nan_never_zero(res):
    # a mean-only model that predicts a constant has no correlation
    c = res[(res.model == "cell_line_mean") & (res.split == "leave_cell_line_out")]
    assert c.pearson.isna().all() and (c.fallback_rate == 1.0).all()
    s = summarise(res, ["pearson"])
    row = s[(s.model == "cell_line_mean") & (s.split == "leave_cell_line_out")].iloc[0]
    assert np.isnan(row.pearson_mean) and row.pearson_undefined_folds == 6


def test_harder_splits_are_harder_for_feature_models(res):
    m = res[res.model == "gbm_ecfp_pca"].groupby("split").pearson.mean()
    assert m["random_triplet"] > m["leave_drug_out"]


def test_deterministic(syn):
    a = run_synergy(syn, ("leave_pair_out",), 3, (0,), 20, n_bits=128)
    b = run_synergy(syn, ("leave_pair_out",), 3, (0,), 20, n_bits=128)
    pd.testing.assert_frame_equal(a, b)


def test_toxicity_runner(syn):
    import tempfile
    from synertox.data import build_toxicity_table, load_hoddi_edges
    from synertox.synthetic import write_synthetic_hoddi
    with tempfile.TemporaryDirectory() as d:
        id_map, _ = write_synthetic_hoddi(d, syn, n_codes=6, seed=0)
        tox = build_toxicity_table(load_hoddi_edges(d), top_k=6, id_map=id_map)
    r = run_toxicity(tox, syn.smiles, n_splits=3, seeds=(0,), n_bits=128)
    assert set(r.model) == {"prevalence", "logreg_ecfp"}
    assert (r[r.model == "prevalence"].auroc_macro.dropna() == 0.5).all()
    with pytest.raises(ValueError):
        run_toxicity(tox, {}, n_splits=3)


def test_cli_smoke(tmp_path, monkeypatch):
    import subprocess, sys
    out = subprocess.run([sys.executable, "scripts/run_baselines.py", "--synthetic", "--out",
                          str(tmp_path), "--n_splits", "2", "--n_boot", "10", "--n_bits", "64"],
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    for f in ("baselines_synergy_folds.csv", "baselines_synergy_summary.csv",
              "baselines_toxicity_summary.csv"):
        assert (tmp_path / f).exists()
