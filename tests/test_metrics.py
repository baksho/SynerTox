import numpy as np
from scipy import stats

from synertox.metrics import (bootstrap_ci, macro, pearson, per_code_classification, rmse,
                              spearman)


def test_values_match_scipy_and_hand_rmse():
    rng = np.random.default_rng(0)
    y, p = rng.normal(size=50), rng.normal(size=50)
    assert np.isclose(pearson(y, p), stats.pearsonr(y, p)[0])
    assert np.isclose(spearman(y, p), stats.spearmanr(y, p)[0])
    assert np.isclose(rmse([0, 0], [3, 4]), np.sqrt(12.5))


def test_undefined_is_nan_not_zero():
    assert np.isnan(pearson([1, 2, 3], [5, 5, 5]))
    assert np.isnan(pearson([1, 2], [1, 2]))
    assert np.isnan(spearman([1, 1, 1], [1, 2, 3]))
    assert np.isnan(rmse([], []))


def test_per_code_nan_without_both_classes_and_macro_skips_them():
    Y = np.array([[1, 0], [0, 0], [1, 0], [0, 0]])
    P = np.array([[.9, .1], [.2, .2], [.8, .3], [.1, .4]])
    rows = per_code_classification(Y, P, ["a", "b"])
    assert rows[0]["auroc"] == 1.0 and np.isnan(rows[1]["auroc"]) and rows[1]["n_pos"] == 0
    assert macro(rows, "auroc") == 1.0
    assert np.isnan(macro([{"x": np.nan}], "x"))


def test_bootstrap_row_covers_true_correlation_roughly():
    rng = np.random.default_rng(1)
    x = rng.normal(size=400)
    y = x + rng.normal(size=400)
    est, lo, hi, n = bootstrap_ci(y, x, pearson, "row", n_boot=300, seed=0)
    assert lo < est < hi and n == 300 and hi - lo < 0.2


def test_group_bootstrap_wider_than_row_when_groups_share_effects():
    rng = np.random.default_rng(2)
    g = np.repeat(np.arange(15), 40)
    shift = rng.normal(size=15)[g] * 2
    y = shift + rng.normal(size=g.size)
    p = shift * 0.8 + rng.normal(size=15)[g] + rng.normal(size=g.size)   # agreement is group-level
    _, lo_r, hi_r, _ = bootstrap_ci(y, p, pearson, "row", n_boot=300, seed=0)
    _, lo_g, hi_g, _ = bootstrap_ci(y, p, pearson, "group", groups=g, n_boot=300, seed=0)
    assert (hi_g - lo_g) > (hi_r - lo_r)


def test_drug_bootstrap_is_deterministic_and_returns_nan_when_hopeless():
    rng = np.random.default_rng(3)
    a = rng.integers(0, 8, 120).astype(str)
    b = (rng.integers(0, 8, 120) + 8).astype(str)
    y, p = rng.normal(size=120), rng.normal(size=120)
    r1 = bootstrap_ci(y, p, pearson, "drug", drug_a=a, drug_b=b, n_boot=100, seed=5)
    r2 = bootstrap_ci(y, p, pearson, "drug", drug_a=a, drug_b=b, n_boot=100, seed=5)
    assert r1 == r2
    # constant predictions: every draw undefined -> NaN interval, estimate NaN
    est, lo, hi, n = bootstrap_ci(y, np.ones(120), pearson, "row", n_boot=50, seed=0)
    assert np.isnan(est) and np.isnan(lo) and np.isnan(hi) and n == 0
