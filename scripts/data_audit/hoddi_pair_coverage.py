#!/usr/bin/env python3
"""
How much adverse-event evidence does HODDI hold for the drug pairs of a synergy dataset?

Input
  --gnn_dir : HODDI "GNN" folder (contains positive_samples/ with files like 10_drug.csv;
              each row = one drug pair inside one FAERS report, with an SE code)
  --pairs   : pairs_<study>.csv written by overlap_check.py

Reports, for the synergy drug pairs that HODDI can see:
  * pairs with >= 1 / 5 / 20 / 100 co-reports (distinct FAERS report ids in which both
    drugs of the pair were reported together)
  * the share of synergy rows (n_rows) covered at those thresholds
  * number of distinct side-effect codes per covered pair and the share of 'serious' edges
  * per-drug report counts for the matched drugs

Usage (Colab):
    python hoddi_pair_coverage.py \
        --gnn_dir HODDI/dataset/HODDI_v2/HODDI/GNN \
        --pairs reports/pairs_oncopolypharmacology.csv --out reports/pair_coverage_oneil.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

WANT = ["report_id", "source", "target", "SE_label", "hyperedge_label", "serious"]


def load_edges(folder: Path) -> pd.DataFrame:
    files = sorted(folder.glob("*.csv"))
    if not files:
        sys.exit(f"[error] no CSV files in {folder}")
    frames = []
    for f in files:
        with open(f, "rb") as fh:
            if fh.read(40).startswith(b"version https://git-lfs"):
                sys.exit(f"[error] {f} is a Git LFS pointer. Run `git lfs pull` in the HODDI repo.")
        header = pd.read_csv(f, nrows=0).columns
        missing = [c for c in ("report_id", "source", "target") if c not in header]
        if missing:
            sys.exit(f"[error] {f} lacks columns {missing}; columns = {list(header)}")
        frames.append(pd.read_csv(f, usecols=[c for c in WANT if c in header], dtype=str))
    df = pd.concat(frames, ignore_index=True)
    print(f"[HODDI] {len(files)} files, {len(df)} edge rows, "
          f"{df['report_id'].nunique()} distinct reports, columns = {list(df.columns)}")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gnn_dir", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", default="pair_coverage.csv")
    ap.add_argument("--split", default="positive_samples",
                    help="sub-folder of --gnn_dir to read (default: positive_samples)")
    args = ap.parse_args()

    edges = load_edges(Path(args.gnn_dir) / args.split)
    a, b = edges["source"].astype(str), edges["target"].astype(str)
    edges["key"] = a.where(a <= b, b) + "|" + b.where(a <= b, a)
    edges["serious_flag"] = (edges["serious"].astype(str) == "1") if "serious" in edges else False

    pairs = pd.read_csv(args.pairs, dtype=str, keep_default_na=False)
    pairs["n_rows"] = pairs["n_rows"].astype(int)
    pairs["pair_idx"] = range(len(pairs))

    # all candidate HODDI edge keys for each synergy pair (a drug can map to several DrugBank ids)
    recs = []
    for r in pairs.itertuples():
        ids_a = [x for x in r.hoddi_ids_a.split(";") if x]
        ids_b = [x for x in r.hoddi_ids_b.split(";") if x]
        for x in ids_a:
            for y in ids_b:
                lo, hi = (x, y) if x <= y else (y, x)
                recs.append((r.pair_idx, f"{lo}|{hi}"))
    keys = pd.DataFrame(recs, columns=["pair_idx", "key"]).drop_duplicates()
    n_pairs = len(pairs)
    n_both = int(((pairs["hoddi_ids_a"] != "") & (pairs["hoddi_ids_b"] != "")).sum())
    print(f"\n[pairs] unique synergy drug pairs: {n_pairs}; both drugs matched to HODDI: {n_both}")

    m = keys.merge(edges[["key", "report_id", "SE_label", "serious_flag"]]
                   if "SE_label" in edges else edges[["key", "report_id", "serious_flag"]],
                   on="key", how="inner")
    agg = m.groupby("pair_idx").agg(
        co_reports=("report_id", "nunique"),
        n_SE=("SE_label", "nunique") if "SE_label" in m else ("report_id", "size"),
        serious_share=("serious_flag", "mean"))
    cov = pairs.merge(agg, left_on="pair_idx", right_index=True, how="left")
    cov[["co_reports", "n_SE"]] = cov[["co_reports", "n_SE"]].fillna(0).astype(int)

    total_rows = cov["n_rows"].sum()
    print(f"[coverage] synergy rows in total: {total_rows}")
    for t in (1, 5, 20, 100):
        sel = cov["co_reports"] >= t
        print(f"  pairs with >= {t:3d} co-reports: {int(sel.sum()):5d} / {n_pairs} "
              f"({sel.mean():.1%} of pairs, {cov.loc[sel, 'n_rows'].sum() / total_rows:.1%} of synergy rows)")
    hit = cov[cov["co_reports"] > 0]
    if len(hit):
        print(f"[covered pairs] distinct SE codes per pair: median {hit['n_SE'].median():.0f}, "
              f"max {hit['n_SE'].max()}; share of 'serious' edges (mean over pairs): "
              f"{hit['serious_share'].mean():.2f}")

    # per-drug evidence for matched drugs
    long = pd.concat([edges[["source", "report_id"]].rename(columns={"source": "drug"}),
                      edges[["target", "report_id"]].rename(columns={"target": "drug"})])
    per_drug = long.groupby("drug")["report_id"].nunique()
    ids = set(";".join(pd.concat([pairs["hoddi_ids_a"], pairs["hoddi_ids_b"]])).split(";")) - {""}
    counts = per_drug.reindex(sorted(ids)).fillna(0).astype(int)
    print(f"\n[drugs] matched HODDI drugs: {len(ids)}; "
          f"with 0 reports: {int((counts == 0).sum())}; report-count quantiles "
          f"(min/25%/median/75%/max): {counts.min()}/{int(counts.quantile(.25))}/"
          f"{int(counts.median())}/{int(counts.quantile(.75))}/{counts.max()}")

    cov.drop(columns=["pair_idx"]).to_csv(args.out, index=False)
    print(f"\nPer-pair table written to {args.out}")


if __name__ == "__main__":
    main()
