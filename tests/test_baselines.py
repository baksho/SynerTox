import numpy as np
import pytest

from synertox.baselines import (CellLineMean, FeatureRegressor, LogRegTox, PairMean,
                                PrevalenceTox, gbm, synergy_models)
from synertox.features import ExpressionPCA, Featurizer
from synertox.metrics import pearson
from synertox.splits import make_splits


def swap(df):
    return df.rename(columns={"drug_a": "drug_b", "drug_b": "drug_a"})


def test_pair_and_cell_means_are_exact(syn):
    df = syn.rows
    m = PairMean().fit(df)
    k = df.iloc[0]
    sel = df[(df.drug_a == k.drug_a) & (df.drug_b == k.drug_b)]
    assert np.isclose(m.predict(df.iloc[[0]])[0], sel.y.mean())
    assert np.isclose(m.predict(swap(df.iloc[[0]]))[0], sel.y.mean())      # order does not matter
    c = CellLineMean().fit(df)
    assert np.isclose(c.predict(df.iloc[[0]])[0], df[df.cell_line == k.cell_line].y.mean())


def test_unseen_falls_back_to_global_mean_and_reports_rate(syn):
    f = make_splits(syn.rows, "leave_cell_line_out", 3, 0)[0]
    tr, te = syn.rows.iloc[f.train], syn.rows.iloc[f.test]
    m = CellLineMean().fit(tr)
    assert np.allclose(m.predict(te), tr.y.mean()) and m.fallback_rate_ == 1.0
    p = PairMean().fit(tr)
    p.predict(te)
    assert p.fallback_rate_ == 0.0                                          # pairs all seen


def test_feature_models_exactly_symmetric_in_drug_order(syn):
    feat = Featurizer(syn.smiles, n_bits=128)
    f = make_splits(syn.rows, "leave_pair_out", 3, 0)[0]
    tr, te = syn.rows.iloc[f.train], syn.rows.iloc[f.test]
    for name, make in synergy_models(feat, syn.expression).items():
        m = make().fit(tr)
        assert np.array_equal(m.predict(te), m.predict(swap(te))), name


def test_pca_fit_on_training_cell_lines_only(syn):
    cells = sorted(syn.expression.index)
    train = cells[:8]
    a = ExpressionPCA(3).fit(syn.expression, train)
    changed = syn.expression.copy()
    changed.loc[cells[8:]] += 100.0                       # perturb only held-out cell lines
    b = ExpressionPCA(3).fit(changed, train)
    assert np.allclose(a.mu_, b.mu_) and np.allclose(a.pca_.components_, b.pca_.components_)
    assert a.transform(train).shape == (8, 3)


def test_planted_signal_is_learned_but_not_by_means(syn):
    feat = Featurizer(syn.smiles, n_bits=256)
    f = make_splits(syn.rows, "random_triplet", 4, 0)[0]
    tr, te = syn.rows.iloc[f.train], syn.rows.iloc[f.test]
    r = {n: pearson(te.y, make().fit(tr).predict(te))
         for n, make in synergy_models(feat, syn.expression).items()}
    assert r["gbm_ecfp_pca"] > 0.6 and r["mlp_ecfp_pca"] > 0.6
    assert abs(r["cell_line_mean"]) < 0.35 or np.isnan(r["cell_line_mean"])


def test_label_shuffle_control_is_near_zero(syn):
    feat = Featurizer(syn.smiles, n_bits=256)
    f = make_splits(syn.rows, "leave_pair_out", 4, 0)[0]
    tr, te = syn.rows.iloc[f.train].copy(), syn.rows.iloc[f.test]
    tr["y"] = np.random.default_rng(0).permutation(tr.y.to_numpy())
    m = FeatureRegressor("g", gbm(0), feat, syn.expression).fit(tr)
    assert abs(pearson(te.y, m.predict(te))) < 0.2


def test_toxicity_baselines(syn):
    from synertox.data import build_toxicity_table, load_hoddi_edges
    import tempfile
    from synertox.synthetic import write_synthetic_hoddi
    with tempfile.TemporaryDirectory() as d:
        id_map, _ = write_synthetic_hoddi(d, syn, n_codes=6, seed=0)
        tox = build_toxicity_table(load_hoddi_edges(d), top_k=6, id_map=id_map)
    pairs = tox.pairs
    assert set(pairs.drug_a) | set(pairs.drug_b) <= set(syn.smiles)          # ids line up
    feat = Featurizer(syn.smiles, n_bits=128)
    prev = PrevalenceTox().fit(pairs, tox.Y)
    assert np.allclose(prev.predict(pairs)[0], tox.Y.mean(0))
    lr = LogRegTox(feat).fit(pairs, tox.Y)
    assert np.array_equal(lr.predict(pairs), lr.predict(swap(pairs)))
    # a code with a single class in training falls back to its prevalence
    Y = tox.Y.copy()
    Y[:, 0] = 0
    lr2 = LogRegTox(feat).fit(pairs, Y)
    assert np.allclose(lr2.predict(pairs)[:, 0], 0.0)
