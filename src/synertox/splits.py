"""Split generators with explicit leakage checks.

Rows are (drug_a, drug_b, [cell_line], ...). Pairs are unordered: (A,B) and (B,A) are one pair.
Every generator returns a list of `Fold`s of integer row positions (0..len(df)-1).
Group folds are balanced by number of groups, not by number of rows.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Fold:
    kind: str
    fold: int
    train: np.ndarray
    test: np.ndarray
    info: dict = field(default_factory=dict)


def pair_key(a, b) -> str:
    """Order-free key for a drug pair."""
    a, b = str(a), str(b)
    return f"{a}|{b}" if a <= b else f"{b}|{a}"


def pair_keys(df: pd.DataFrame) -> np.ndarray:
    return np.array([pair_key(a, b) for a, b in zip(df["drug_a"], df["drug_b"])], dtype=object)


def _chunks(items, n_splits: int, seed: int):
    items = np.array(sorted(set(items)), dtype=object)
    if len(items) < n_splits:
        raise ValueError(f"need at least n_splits={n_splits} groups, found {len(items)}")
    rng = np.random.default_rng(seed)
    rng.shuffle(items)
    return np.array_split(items, n_splits)


def _group_folds(kind, groups: np.ndarray, n_splits: int, seed: int) -> list[Fold]:
    folds = []
    for k, chunk in enumerate(_chunks(groups, n_splits, seed)):
        test_mask = np.isin(groups, chunk)
        folds.append(Fold(kind, k, np.flatnonzero(~test_mask), np.flatnonzero(test_mask),
                          {"held_out_groups": sorted(map(str, chunk))}))
    return folds


def random_triplet(df, n_splits=5, seed=0) -> list[Fold]:
    """Optimistic reference only: random rows, so pairs, drugs and cell lines leak freely."""
    n = len(df)
    if n < n_splits:
        raise ValueError("fewer rows than folds")
    perm = np.random.default_rng(seed).permutation(n)
    return [Fold("random_triplet", k, np.sort(np.setdiff1d(perm, c)), np.sort(c), {})
            for k, c in enumerate(np.array_split(perm, n_splits))]


def leave_pair_out(df, n_splits=5, seed=0) -> list[Fold]:
    """Held-out drug pairs (in either order); their drugs and cell lines may still be seen."""
    return _group_folds("leave_pair_out", pair_keys(df), n_splits, seed)


def leave_cell_line_out(df, n_splits=5, seed=0) -> list[Fold]:
    return _group_folds("leave_cell_line_out", df["cell_line"].astype(str).to_numpy(object),
                        n_splits, seed)


def leave_tissue_out(df, n_splits=5, seed=0) -> list[Fold]:
    if "tissue" not in df:
        raise ValueError("leave_tissue_out needs a 'tissue' column")
    return _group_folds("leave_tissue_out", df["tissue"].astype(str).to_numpy(object),
                        n_splits, seed)


def leave_drug_out(df, n_splits=5, seed=0, mode="any") -> list[Fold]:
    """Hold out a chunk H of drugs. Training rows contain no drug of H.

    mode='any' : test rows have at least one drug in H (the partner may be a training drug).
    mode='both': test rows have both drugs in H (the double-cross setting; both unseen).
    Rows with a drug in H that are not test rows are dropped from training too.
    With 'any', one row can appear in two different folds' test sets (one per held-out drug).
    """
    if mode not in ("any", "both"):
        raise ValueError("mode must be 'any' or 'both'")
    a, b = df["drug_a"].astype(str).to_numpy(object), df["drug_b"].astype(str).to_numpy(object)
    drugs = np.concatenate([a, b])
    folds = []
    for k, chunk in enumerate(_chunks(drugs, n_splits, seed)):
        in_a, in_b = np.isin(a, chunk), np.isin(b, chunk)
        test_mask = (in_a | in_b) if mode == "any" else (in_a & in_b)
        train_mask = ~(in_a | in_b)
        folds.append(Fold(f"leave_drug_out_{mode}", k, np.flatnonzero(train_mask),
                          np.flatnonzero(test_mask),
                          {"held_out_drugs": sorted(map(str, chunk)),
                           "n_dropped": int(len(df) - train_mask.sum() - test_mask.sum())}))
    return folds


SPLITS = {"random_triplet": random_triplet, "leave_pair_out": leave_pair_out,
          "leave_drug_out": leave_drug_out, "leave_cell_line_out": leave_cell_line_out,
          "leave_tissue_out": leave_tissue_out}


def make_splits(df, kind, n_splits=5, seed=0, **kw) -> list[Fold]:
    if kind not in SPLITS:
        raise ValueError(f"unknown split {kind!r}; choose from {sorted(SPLITS)}")
    folds = SPLITS[kind](df.reset_index(drop=True), n_splits=n_splits, seed=seed, **kw)
    for f in folds:
        if kind != "random_triplet":
            assert_no_leakage(df.reset_index(drop=True), f)
    return folds


def assert_no_leakage(df: pd.DataFrame, fold: Fold) -> None:
    """Raise AssertionError if the fold violates the disjointness its kind promises."""
    tr, te = fold.train, fold.test
    if len(tr) == 0 or len(te) == 0:
        raise AssertionError(f"{fold.kind} fold {fold.fold}: empty train or test")
    if np.intersect1d(tr, te).size:
        raise AssertionError(f"{fold.kind} fold {fold.fold}: train and test share rows")
    d_tr, d_te = df.iloc[tr], df.iloc[te]
    if fold.kind == "leave_pair_out":
        both = set(pair_keys(d_tr)) & set(pair_keys(d_te))
        if both:
            raise AssertionError(f"pair leakage: {sorted(both)[:3]}")
    elif fold.kind in ("leave_cell_line_out", "leave_tissue_out"):
        col = "cell_line" if fold.kind == "leave_cell_line_out" else "tissue"
        both = set(d_tr[col].astype(str)) & set(d_te[col].astype(str))
        if both:
            raise AssertionError(f"{col} leakage: {sorted(both)[:3]}")
    elif fold.kind.startswith("leave_drug_out"):
        held = set(fold.info["held_out_drugs"])
        tr_drugs = set(d_tr["drug_a"].astype(str)) | set(d_tr["drug_b"].astype(str))
        if held & tr_drugs:
            raise AssertionError(f"drug leakage: {sorted(held & tr_drugs)[:3]}")
        n_held = (d_te["drug_a"].astype(str).isin(held).astype(int)
                  + d_te["drug_b"].astype(str).isin(held).astype(int))
        need = 2 if fold.kind.endswith("both") else 1
        if (n_held < need).any():
            raise AssertionError("a test row has too few held-out drugs for this mode")


def holdout_group(df, train_idx, axis, frac=0.2, seed=0):
    """Carve a validation set out of `train_idx` along the same axis as the outer split.

    axis in {'pair', 'cell_line', 'tissue', 'drug'}. Returns (inner_train, validation).
    For 'drug', validation rows contain a held-out drug and training rows contain none.
    """
    sub = df.iloc[train_idx]
    rng = np.random.default_rng(seed)
    if axis == "drug":
        a, b = sub["drug_a"].astype(str).to_numpy(object), sub["drug_b"].astype(str).to_numpy(object)
        drugs = np.array(sorted(set(a) | set(b)), dtype=object)
        n = max(1, int(round(frac * len(drugs))))
        held = rng.choice(drugs, size=n, replace=False)
        val = np.isin(a, held) | np.isin(b, held)
        keep = ~val
    else:
        g = pair_keys(sub) if axis == "pair" else sub[axis].astype(str).to_numpy(object)
        groups = np.array(sorted(set(g)), dtype=object)
        n = max(1, int(round(frac * len(groups))))
        val = np.isin(g, rng.choice(groups, size=n, replace=False))
        keep = ~val
    if not keep.any() or not val.any():
        raise ValueError("holdout produced an empty set; use a smaller frac or more groups")
    return np.asarray(train_idx)[keep], np.asarray(train_idx)[val]


def describe_splits(df, kinds, n_splits=5, seed=0, **kw) -> pd.DataFrame:
    """One row per fold: sizes and number of held-out units. Building the folds already runs
    the leakage assertions, so a returned table means every listed fold passed them."""
    rows = []
    for kind in kinds:
        for f in make_splits(df, kind, n_splits, seed, **kw.get(kind, {})):
            te = df.iloc[f.test]
            rows.append({"split": kind, "fold": f.fold, "n_train": len(f.train),
                         "n_test": len(f.test),
                         "test_pairs": len(set(pair_keys(te))),
                         "test_cell_lines": te["cell_line"].nunique(),
                         "held_out_drugs": len(f.info.get("held_out_drugs", [])) or np.nan,
                         "dropped": f.info.get("n_dropped", 0)})
    return pd.DataFrame(rows)
