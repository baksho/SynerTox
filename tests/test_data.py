import numpy as np
import pandas as pd
import pytest

from synertox.data import (build_synergy_table, build_toxicity_table, exclude_drugs,
                           load_hoddi_edges)

ASP, ASP_NA, ALA = "CC(=O)Oc1ccccc1C(=O)O", "CC(=O)Oc1ccccc1C(=O)[O-].[Na+]", "CC(N)C(=O)O"


def raw_frame():
    e1, e2 = np.arange(4.0), np.arange(4.0) + 1
    return pd.DataFrame({"Drug1": [ASP, ALA, ASP_NA], "Drug2": [ALA, ASP, ALA],
                         "Cell_Line_ID": ["c1", "c1", "c2"], "Cell_Line": [e1, e1, e2],
                         "Y": [1.0, 2.0, 3.0]})


def test_synergy_table_canonical_and_symmetric():
    d = build_synergy_table(raw_frame())
    assert (d.rows.drug_a <= d.rows.drug_b).all()
    assert len(set(d.rows.drug_a) | set(d.rows.drug_b)) == 2         # aspirin == its sodium salt
    assert d.rows.iloc[0][["drug_a", "drug_b"]].tolist() == d.rows.iloc[1][["drug_a", "drug_b"]].tolist()
    assert d.expression.shape == (2, 4) and set(d.smiles) == set(d.rows.drug_a) | set(d.rows.drug_b)


def test_missing_column_error_lists_real_columns():
    with pytest.raises(ValueError, match="Cell_Line_ID"):
        build_synergy_table(raw_frame().rename(columns={"Y": "score"}))


def test_conflicting_expression_for_one_cell_line_errors():
    raw = raw_frame()
    raw.at[1, "Cell_Line"] = np.zeros(4)
    with pytest.raises(ValueError, match="two different expression"):
        build_synergy_table(raw)


def test_nan_label_errors():
    raw = raw_frame()
    raw.loc[0, "Y"] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        build_synergy_table(raw)


def edges():
    rows = [("r1", "A", "B", "x"), ("r1", "B", "A", "y"), ("r2", "A", "B", "x"),
            ("r3", "A", "C", "x"), ("r4", "C", "B", "z"), ("r5", "A", "A", "x")]
    return pd.DataFrame(rows, columns=["report_id", "source", "target", "SE_label"])


def test_toxicity_table_matches_brute_force():
    t = build_toxicity_table(edges())
    got = {(a, b): {c for c, v in zip(t.codes, y) if v}
           for a, b, y in zip(t.pairs.drug_a, t.pairs.drug_b, t.Y)}
    assert got == {("A", "B"): {"x", "y"}, ("A", "C"): {"x"}, ("B", "C"): {"z"}}   # self-pair dropped
    assert t.code_counts["x"] == 2
    assert t.pairs.set_index(["drug_a", "drug_b"]).loc[("A", "B"), "n_reports"] == 2


def test_top_k_and_min_reports_and_id_map():
    t = build_toxicity_table(edges(), top_k=1)
    assert t.codes == ["x"] and t.Y.shape[1] == 1
    t2 = build_toxicity_table(edges(), min_reports=2)
    assert list(zip(t2.pairs.drug_a, t2.pairs.drug_b)) == [("A", "B")] and t2.codes == ["x"]
    t3 = build_toxicity_table(edges(), id_map={"A": "ZZ"})
    assert set(t3.pairs.drug_a) | set(t3.pairs.drug_b) == {"ZZ", "db:B", "db:C"}
    assert (t3.pairs.drug_a <= t3.pairs.drug_b).all()


def test_missing_columns_error():
    with pytest.raises(ValueError, match="SE_label"):
        build_toxicity_table(edges().drop(columns="SE_label"))


def test_exclude_drugs():
    t = build_toxicity_table(edges())
    keep = exclude_drugs(t.pairs, ["C"])
    assert list(zip(t.pairs.drug_a[keep], t.pairs.drug_b[keep])) == [("A", "B")]


def test_loader_reads_all_files_and_refuses_lfs_pointer(tmp_path):
    edges().iloc[:3].to_csv(tmp_path / "a.csv", index=False)
    edges().iloc[3:].to_csv(tmp_path / "b.csv", index=False)
    assert len(load_hoddi_edges(tmp_path)) == 6
    (tmp_path / "c.csv").write_text("version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 1\n")
    with pytest.raises(RuntimeError, match="LFS"):
        load_hoddi_edges(tmp_path)
    with pytest.raises(FileNotFoundError):
        load_hoddi_edges(tmp_path / "nothing")
