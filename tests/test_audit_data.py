"""Guards the committed audit CSVs so the numbers quoted in the README stay true."""
from pathlib import Path

import pandas as pd

D = Path(__file__).resolve().parents[1] / "data" / "audit"


def test_pair_counts():
    cov = pd.read_csv(D / "pair_coverage_oneil.csv", keep_default_na=False)
    assert len(cov) == 583
    assert cov.n_rows.sum() == 23052
    assert (cov.co_reports >= 1).sum() == 69
    assert (cov.co_reports >= 5).sum() == 26
    assert (cov.co_reports >= 20).sum() == 2
    assert (cov.co_reports >= 100).sum() == 0


def test_drug_counts():
    d = pd.read_csv(D / "overlap_report_oncopolypharmacology.csv", keep_default_na=False)
    assert len(d) == 38
    assert (d.in_hoddi_14.astype(str) == "True").sum() == 25
    assert (d.in_hoddi_full.astype(str) == "True").sum() == 10
