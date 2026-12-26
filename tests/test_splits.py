import numpy as np
import pytest

from synertox.splits import (assert_no_leakage, holdout_group, make_splits, pair_keys)

KINDS = ["random_triplet", "leave_pair_out", "leave_drug_out", "leave_cell_line_out",
         "leave_tissue_out"]


@pytest.mark.parametrize("kind", KINDS)
def test_folds_disjoint_rows_and_deterministic(syn, kind):
    df = syn.rows
    f1, f2 = make_splits(df, kind, 3, 0), make_splits(df, kind, 3, 0)
    for a, b in zip(f1, f2):
        assert np.array_equal(a.train, b.train) and np.array_equal(a.test, b.test)
        assert not np.intersect1d(a.train, a.test).size
    other = make_splits(df, kind, 3, 1)
    assert any(not np.array_equal(a.test, b.test) for a, b in zip(f1, other))


@pytest.mark.parametrize("kind", ["leave_pair_out", "leave_cell_line_out", "leave_tissue_out"])
def test_group_splits_cover_each_row_once_and_axis_disjoint(syn, kind):
    df = syn.rows
    folds = make_splits(df, kind, 3, 0)
    seen = np.concatenate([f.test for f in folds])
    assert sorted(seen) == list(range(len(df)))
    col = {"leave_pair_out": pair_keys(df), "leave_cell_line_out": df.cell_line.to_numpy(),
           "leave_tissue_out": df.tissue.to_numpy()}[kind]
    for f in folds:
        assert not set(col[f.train]) & set(col[f.test])
        assert len(f.train) + len(f.test) == len(df)


def test_pair_split_is_order_invariant(syn):
    df = syn.rows
    sw = df.rename(columns={"drug_a": "drug_b", "drug_b": "drug_a"})
    for a, b in zip(make_splits(df, "leave_pair_out", 3, 0), make_splits(sw, "leave_pair_out", 3, 0)):
        assert np.array_equal(a.test, b.test)


@pytest.mark.parametrize("mode", ["any", "both"])
def test_drug_split_semantics(syn, mode):
    df = syn.rows
    for f in make_splits(df, "leave_drug_out", 3, 0, mode=mode):
        held = set(f.info["held_out_drugs"])
        tr, te = df.iloc[f.train], df.iloc[f.test]
        assert not held & (set(tr.drug_a) | set(tr.drug_b))
        n = te.drug_a.isin(held).astype(int) + te.drug_b.isin(held).astype(int)
        assert (n >= (2 if mode == "both" else 1)).all()
        # no row with a held-out drug may sit in train, and 'both' drops mixed rows
        mixed = (df.drug_a.isin(held) ^ df.drug_b.isin(held)).sum()
        assert f.info["n_dropped"] == (mixed if mode == "both" else 0)


def test_drug_any_covers_every_row_with_a_held_out_drug(syn):
    df = syn.rows
    n_in = sum(len(f.test) for f in make_splits(df, "leave_drug_out", 3, 0))
    # every row has two drugs that land in (up to) two folds: n_in is between n and 2n
    assert len(df) <= n_in <= 2 * len(df)


def test_assert_no_leakage_catches_a_planted_leak(syn):
    df = syn.rows
    f = make_splits(df, "leave_cell_line_out", 3, 0)[0]
    f.train = np.append(f.train, f.test[0])
    with pytest.raises(AssertionError):
        assert_no_leakage(df, f)
    g = make_splits(df, "leave_pair_out", 3, 0)[0]
    pk = pair_keys(df)
    twin = np.flatnonzero(pk == pk[g.test[0]])
    assert len(twin) >= 2                       # the pair appears with several cell lines
    g.train = np.append(g.train, twin[0])       # same pair, other row, now in train too
    g.test = g.test[g.test != twin[0]]
    with pytest.raises(AssertionError, match="pair leakage"):
        assert_no_leakage(df, g)

    h = make_splits(df, "leave_drug_out", 3, 0)[0]
    held = h.info["held_out_drugs"][0]
    leak = np.flatnonzero((df.drug_a == held) | (df.drug_b == held))
    h.train = np.append(h.train, leak[0])
    h.test = h.test[h.test != leak[0]]
    with pytest.raises(AssertionError, match="drug leakage"):
        assert_no_leakage(df, h)


def test_too_many_folds_errors(syn):
    with pytest.raises(ValueError):
        make_splits(syn.rows, "leave_tissue_out", 50, 0)


def test_tissue_needs_column(syn):
    with pytest.raises(ValueError):
        make_splits(syn.rows.drop(columns="tissue"), "leave_tissue_out", 3, 0)


def test_unknown_kind(syn):
    with pytest.raises(ValueError):
        make_splits(syn.rows, "nope")


@pytest.mark.parametrize("axis,col", [("cell_line", "cell_line"), ("tissue", "tissue")])
def test_holdout_group_disjoint(syn, axis, col):
    df = syn.rows
    f = make_splits(df, "leave_cell_line_out", 3, 0)[0]
    tr, val = holdout_group(df, f.train, axis, 0.3, 0)
    assert not set(df.iloc[tr][col]) & set(df.iloc[val][col])
    assert len(tr) + len(val) == len(f.train) and not np.intersect1d(tr, f.test).size


def test_holdout_group_drug_and_pair(syn):
    df = syn.rows
    f = make_splits(df, "leave_pair_out", 3, 0)[0]
    tr, val = holdout_group(df, f.train, "pair", 0.3, 0)
    assert not set(pair_keys(df.iloc[tr])) & set(pair_keys(df.iloc[val]))
    tr, val = holdout_group(df, f.train, "drug", 0.3, 0)
    held = (set(df.iloc[val].drug_a) | set(df.iloc[val].drug_b)) - (
        set(df.iloc[tr].drug_a) | set(df.iloc[tr].drug_b))
    assert held and not (set(df.iloc[tr].drug_a) | set(df.iloc[tr].drug_b)) & held
