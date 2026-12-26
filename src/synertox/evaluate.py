"""Run baselines over the split generators and summarise. One row per (split, seed, fold, model)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .baselines import LogRegTox, PrevalenceTox, synergy_models
from .data import SynergyData, ToxicityData
from .features import Featurizer
from .metrics import (bootstrap_ci, macro, pearson, per_code_classification, regression_metrics,
                      rmse)
from .splits import make_splits, pair_keys

# which resampling unit matches each split's held-out axis
UNIT = {"random_triplet": "row", "leave_pair_out": "pair", "leave_drug_out": "drug",
        "leave_cell_line_out": "cell_line", "leave_tissue_out": "tissue"}


def _ci(kind, te, y, p, metric, n_boot, seed):
    u = UNIT[kind]
    if u == "row":
        return bootstrap_ci(y, p, metric, "row", n_boot=n_boot, seed=seed)
    if u == "drug":
        return bootstrap_ci(y, p, metric, "drug", drug_a=te["drug_a"], drug_b=te["drug_b"],
                            n_boot=n_boot, seed=seed)
    g = pair_keys(te) if u == "pair" else te[u].astype(str).to_numpy(object)
    return bootstrap_ci(y, p, metric, "group", groups=g, n_boot=n_boot, seed=seed)


def run_synergy(data: SynergyData, splits=("random_triplet", "leave_pair_out", "leave_drug_out",
                                           "leave_cell_line_out"),
                n_splits=5, seeds=(0,), n_boot=200, models=None, split_kw=None, n_bits=1024):
    """Baselines on every split. Returns a DataFrame of per-fold results."""
    df = data.rows.reset_index(drop=True)
    feat = Featurizer(data.smiles, n_bits=n_bits)
    split_kw = split_kw or {}
    recs = []
    for kind in splits:
        for seed in seeds:
            factories = models or synergy_models(feat, data.expression, seed=seed)
            for fold in make_splits(df, kind, n_splits, seed, **split_kw.get(kind, {})):
                tr, te = df.iloc[fold.train], df.iloc[fold.test]
                y = te["y"].to_numpy(float)
                for name, make in factories.items():
                    m = make().fit(tr)
                    p = m.predict(te)
                    rec = {"split": kind, "seed": seed, "fold": fold.fold, "model": name,
                           "n_train": len(tr), "n_test": len(te),
                           "fallback_rate": getattr(m, "fallback_rate_", np.nan),
                           **regression_metrics(y, p)}
                    for metric_name, metric in (("pearson", pearson), ("rmse", rmse)):
                        _, lo, hi, _ = _ci(kind, te, y, p, metric, n_boot, seed)
                        rec[f"{metric_name}_lo"], rec[f"{metric_name}_hi"] = lo, hi
                    recs.append(rec)
    return pd.DataFrame(recs)


def run_toxicity(tox: ToxicityData, smiles: dict, splits=("leave_pair_out", "leave_drug_out"),
                 n_splits=5, seeds=(0,), n_bits=1024):
    """Toxicity baselines on pair-level multi-label data. Macro metrics skip undefined codes."""
    pairs = tox.pairs.reset_index(drop=True)
    missing = (set(pairs["drug_a"]) | set(pairs["drug_b"])) - set(smiles)
    keep = ~(pairs["drug_a"].isin(missing) | pairs["drug_b"].isin(missing)).to_numpy()
    if not keep.any():
        raise ValueError("no HODDI drug has a SMILES in `smiles`; map ids first")
    pairs, Y = pairs[keep].reset_index(drop=True), tox.Y[keep]
    feat = Featurizer({d: smiles[d] for d in set(pairs["drug_a"]) | set(pairs["drug_b"])},
                      n_bits=n_bits)
    recs = []
    for kind in splits:
        for seed in seeds:
            for fold in make_splits(pairs, kind, n_splits, seed):
                tr, te = pairs.iloc[fold.train], pairs.iloc[fold.test]
                for model in (PrevalenceTox(), LogRegTox(feat)):
                    model.fit(tr, Y[fold.train])
                    rows = per_code_classification(Y[fold.test], model.predict(te), tox.codes)
                    recs.append({"split": kind, "seed": seed, "fold": fold.fold,
                                 "model": model.name, "n_train": len(tr), "n_test": len(te),
                                 "n_codes_defined": int(np.isfinite([r["auroc"] for r in rows]).sum()),
                                 "auroc_macro": macro(rows, "auroc"),
                                 "aupr_macro": macro(rows, "aupr")})
    return pd.DataFrame(recs)


def summarise(results: pd.DataFrame, metrics) -> pd.DataFrame:
    """Mean and SD of per-fold metrics over folds and seeds, plus how many folds were undefined."""
    g = results.groupby(["split", "model"])
    out = {}
    for m in metrics:
        out[f"{m}_mean"] = g[m].mean()
        out[f"{m}_sd"] = g[m].std()
        out[f"{m}_undefined_folds"] = g[m].apply(lambda s: int(s.isna().sum()))
    return pd.DataFrame(out).reset_index()


def time_fits(data: SynergyData, n_bits=512, n_splits=5, kind="leave_pair_out", seed=0):
    """Wall-clock seconds to fit+predict each synergy baseline on one fold of `kind`."""
    import time
    df = data.rows.reset_index(drop=True)
    feat = Featurizer(data.smiles, n_bits=n_bits)
    fold = make_splits(df, kind, n_splits, seed)[0]
    tr, te = df.iloc[fold.train], df.iloc[fold.test]
    out = {}
    for name, make in synergy_models(feat, data.expression, seed=seed).items():
        t = time.time()
        make().fit(tr).predict(te)
        out[name] = time.time() - t
    return out, feat.bad


def project_minutes(times: dict, n_splits, n_split_kinds, n_seeds) -> float:
    """Rough total: per-fit time x folds x split kinds x seeds. An extrapolation from one fold."""
    return sum(times.values()) * n_splits * n_split_kinds * n_seeds / 60
