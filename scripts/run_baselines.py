#!/usr/bin/env python3
"""Run the Stage-2 baselines and write results/ CSVs.

  python scripts/run_baselines.py --synthetic              # harness check, no data needed
  python scripts/run_baselines.py --oneil tdc              # real O'Neil via TDC (e.g. on Colab)
  python scripts/run_baselines.py --oneil tdc --hoddi_dir HODDI/dataset/HODDI_v2/HODDI/GNN/positive_samples \
         --drugbank_smiles HODDI/dataset/HODDI_v2/dictionary/DrugBankID2SMILES.csv

The real-data paths are untested (the data is not reachable from the development sandbox).
Synthetic results only show that the harness runs; they say nothing about drugs.
"""
import argparse
import sys
import tempfile
from pathlib import Path

import pandas as pd

from synertox.data import build_toxicity_table, load_hoddi_edges, load_oneil_tdc
from synertox.evaluate import run_synergy, run_toxicity, summarise
from synertox.hoddi import build_id_map, smiles_by_drug_id


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--synthetic", action="store_true")
    g.add_argument("--oneil", choices=["tdc"])
    ap.add_argument("--hoddi_dir")
    ap.add_argument("--drugbank_smiles", help="HODDI DrugBankID2SMILES.csv (two columns: id, smiles)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--n_splits", type=int, default=5)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--n_boot", type=int, default=200)
    ap.add_argument("--top_k", type=int, default=30)
    ap.add_argument("--n_bits", type=int, default=None, help="ECFP bits (default 1024 real, 256 synthetic)")
    a = ap.parse_args()
    out = Path(a.out)
    n_bits = a.n_bits or (256 if a.synthetic else 1024)
    out.mkdir(parents=True, exist_ok=True)

    if a.synthetic:
        from synertox.synthetic import make_synergy, write_synthetic_hoddi
        data = make_synergy()
        tmp = Path(tempfile.mkdtemp())
        id_map, _ = write_synthetic_hoddi(tmp, data)
        hoddi_dir, extra_smiles = tmp, {}
    else:
        data = load_oneil_tdc()
        hoddi_dir, id_map, extra_smiles = a.hoddi_dir, None, {}
        if a.hoddi_dir:
            if not a.drugbank_smiles:
                sys.exit("--hoddi_dir needs --drugbank_smiles to put HODDI drugs on canonical ids")
            m = pd.read_csv(a.drugbank_smiles, dtype=str)
            if m.shape[1] < 2:
                sys.exit(f"{a.drugbank_smiles}: need an id column and a SMILES column; got {list(m.columns)}")
            id_map, canon = build_id_map(m)
            extra_smiles = smiles_by_drug_id(canon)

    print(f"[synergy] {len(data.rows)} rows, {data.rows[['drug_a','drug_b']].drop_duplicates().shape[0]} pairs, "
          f"{data.expression.shape[0]} cell lines")
    splits = ["random_triplet", "leave_pair_out", "leave_drug_out", "leave_cell_line_out"]
    if "tissue" in data.rows:
        splits.append("leave_tissue_out")
    res = run_synergy(data, splits, a.n_splits, tuple(a.seeds), a.n_boot, n_bits=n_bits)
    res.to_csv(out / "baselines_synergy_folds.csv", index=False)
    summ = summarise(res, ["pearson", "spearman", "rmse"])
    summ.to_csv(out / "baselines_synergy_summary.csv", index=False)
    print(summ.round(3).to_string(index=False))

    if hoddi_dir:
        tox = build_toxicity_table(load_hoddi_edges(hoddi_dir), top_k=a.top_k, id_map=id_map)
        print(f"[toxicity] {len(tox.pairs)} pairs, {len(tox.codes)} codes")
        smiles = {**extra_smiles, **data.smiles}   # HODDI-only drugs need their own SMILES
        tres = run_toxicity(tox, smiles, n_splits=a.n_splits, seeds=tuple(a.seeds), n_bits=n_bits)
        tres.to_csv(out / "baselines_toxicity_folds.csv", index=False)
        tsum = summarise(tres, ["auroc_macro", "aupr_macro"])
        tsum.to_csv(out / "baselines_toxicity_summary.csv", index=False)
        print(tsum.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
