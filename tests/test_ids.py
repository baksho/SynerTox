import pytest

pytest.importorskip("rdkit")
from synertox.ids import canonical_drug_table, smiles_to_keys  # noqa: E402


def test_salt_merges_at_key14_not_full_key():
    a, b = smiles_to_keys("CC(=O)Oc1ccccc1C(=O)O"), smiles_to_keys("CC(=O)Oc1ccccc1C(=O)[O-].[Na+]")
    assert a[0] == b[0] and a[1] != b[1]


def test_stereoisomers_merge_at_key14():
    keys = {smiles_to_keys(s)[0] for s in ("C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O", "CC(N)C(=O)O")}
    assert len(keys) == 1


def test_two_drawings_of_cisplatin_agree():
    assert smiles_to_keys("N.N.Cl[Pt]Cl") == smiles_to_keys("[NH3][Pt]([NH3])(Cl)Cl")


@pytest.mark.parametrize("bad", ["not_a_smiles", "", None])
def test_invalid_gives_none(bad):
    assert smiles_to_keys(bad) == (None, None)


def test_table_falls_back_to_raw_id():
    t = canonical_drug_table(["CC(=O)Oc1ccccc1C(=O)O", "zzz"])
    assert t.loc[0, "drug_id"] == "BSYNRYMUTXBXSQ" and t.loc[1, "drug_id"] == "raw:zzz"
    assert list(t["has_key"]) == [True, False]
