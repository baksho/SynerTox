# Data audit scripts

Two stand-alone scripts used for the feasibility audit (needs `rdkit`, `pandas`, and `PyTDC` installed with `--no-deps` on Python 3.13).

```bash
git clone https://github.com/TIML-Group/HODDI.git
python overlap_check.py --hoddi_dir HODDI/dataset/HODDI_v2/dictionary --tdc oncopolypharmacology --outdir reports
python hoddi_pair_coverage.py --gnn_dir HODDI/dataset/HODDI_v2/HODDI/GNN \
    --pairs reports/pairs_oncopolypharmacology.csv --out reports/pair_coverage_oneil.csv
```

Outputs from the run used in the README are committed in `data/audit/`.
