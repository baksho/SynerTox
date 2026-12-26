"""Metrics and uncertainty. Undefined metrics are NaN, never 0."""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score


def _clean(y, p):
    y, p = np.asarray(y, float).ravel(), np.asarray(p, float).ravel()
    if y.shape != p.shape:
        raise ValueError("y and p differ in length")
    keep = np.isfinite(y) & np.isfinite(p)
    return y[keep], p[keep]


def pearson(y, p):
    y, p = _clean(y, p)
    if len(y) < 3 or np.ptp(y) == 0 or np.ptp(p) == 0:
        return np.nan
    return float(stats.pearsonr(y, p)[0])


def spearman(y, p):
    y, p = _clean(y, p)
    if len(y) < 3 or np.ptp(y) == 0 or np.ptp(p) == 0:
        return np.nan
    return float(stats.spearmanr(y, p)[0])


def rmse(y, p):
    y, p = _clean(y, p)
    return float(np.sqrt(np.mean((y - p) ** 2))) if len(y) else np.nan


REGRESSION = {"pearson": pearson, "spearman": spearman, "rmse": rmse}


def regression_metrics(y, p) -> dict:
    return {k: f(y, p) for k, f in REGRESSION.items()}


def per_code_classification(Y, P, codes) -> "list[dict]":
    """AUROC and AUPR per code; NaN when the test set has no positives or no negatives."""
    Y, P = np.asarray(Y), np.asarray(P, float)
    out = []
    for j, c in enumerate(codes):
        y, p = Y[:, j], P[:, j]
        npos = int(y.sum())
        ok = 0 < npos < len(y)
        out.append({"code": c, "n_pos": npos, "n": len(y),
                    "auroc": float(roc_auc_score(y, p)) if ok else np.nan,
                    "aupr": float(average_precision_score(y, p)) if ok else np.nan})
    return out


def macro(rows, key):
    v = np.array([r[key] for r in rows], float)
    return float(np.nanmean(v)) if np.isfinite(v).any() else np.nan


def bootstrap_ci(y, p, metric, unit, *, drug_a=None, drug_b=None, groups=None,
                 n_boot=200, seed=0, alpha=0.05):
    """Percentile CI by resampling `unit` with replacement.

    unit='row'  : rows (understates variance when rows share drugs/cell lines).
    unit='group': `groups` (e.g. cell lines or pair keys): all rows of a drawn group enter.
    unit='drug' : drugs drawn with replacement from the test drugs; a row enters
                  m[drug_a] * m[drug_b] times (m = number of draws of that drug).
    Returns (estimate, lo, hi, n_valid_draws). NaN draws are dropped and counted out.
    """
    y, p = np.asarray(y, float).ravel(), np.asarray(p, float).ravel()
    n = len(y)
    rng = np.random.default_rng(seed)
    est = metric(y, p)
    vals = []
    if unit == "row":
        draws = (rng.integers(0, n, n) for _ in range(n_boot))
    elif unit == "group":
        g = np.asarray(groups, object)
        labels = np.array(sorted(set(g)), dtype=object)
        where = {lab: np.flatnonzero(g == lab) for lab in labels}
        draws = (np.concatenate([where[l] for l in rng.choice(labels, len(labels))])
                 for _ in range(n_boot))
    elif unit == "drug":
        a, b = np.asarray(drug_a, object), np.asarray(drug_b, object)
        drugs = np.array(sorted(set(a) | set(b)), dtype=object)
        index = {d: i for i, d in enumerate(drugs)}
        ia = np.array([index[x] for x in a])
        ib = np.array([index[x] for x in b])

        def one():
            m = np.bincount(rng.integers(0, len(drugs), len(drugs)), minlength=len(drugs))
            return np.repeat(np.arange(n), m[ia] * m[ib])
        draws = (one() for _ in range(n_boot))
    else:
        raise ValueError("unit must be 'row', 'group' or 'drug'")
    for idx in draws:
        if len(idx) == 0:
            continue
        v = metric(y[idx], p[idx])
        if np.isfinite(v):
            vals.append(v)
    if len(vals) < max(10, n_boot // 5):
        return est, np.nan, np.nan, len(vals)
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return est, float(lo), float(hi), len(vals)
