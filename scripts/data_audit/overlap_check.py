#!/usr/bin/env python3
"""
Drug-overlap check: synergy benchmark drugs vs. HODDI (FAERS) drugs.

Question answered: how many drugs in the synergy dataset also appear in the
HODDI pharmacovigilance dataset, and what share of synergy rows (drug pairs x
cell line) involve drugs covered by HODDI?

Matching is done on structure, not names: SMILES -> largest fragment (strips
salts) -> InChIKey. Two levels are reported:
  * "connectivity" = first 14 characters of the InChIKey (ignores stereo,
    isotopes, charge state differences) -- the main number
  * "full"         = the complete 27-character InChIKey (stricter)

Usage (Colab), TDC route (no manual downloads):
    python overlap_check.py --hoddi_dir HODDI/dataset/HODDI_v2/dictionary \\
                            --tdc oncopolypharmacology drugcomb

Usage (Colab), benchmark-folder route:
    python overlap_check.py --hoddi_dir HODDI/dataset/HODDI_v2/dictionary \
                            --synergy_dir synergy_data_v0.2.0

Expected files (names as documented/observed; the script auto-detects columns):
    <hoddi_dir>/DrugBankID2SMILES.csv     DrugBank ID + SMILES
    <hoddi_dir>/unique_drugbank_ids.csv   DrugBank IDs present in HODDI
    <synergy_dir>/x_data/drug_SMILES.tsv  drug id + SMILES
    <synergy_dir>/y_data/synergy.tsv      DrugID_row, DrugID_col, DepMapID, ...
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
DB_RE = re.compile(r"^DB\d{5}$")
_chooser = rdMolStandardize.LargestFragmentChooser()


def read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        sys.exit(f"[error] file not found: {path}")
    with open(path, "rb") as fh:
        head = fh.read(60)
    if head.startswith(b"version https://git-lfs"):
        sys.exit(
            f"[error] {path} is a Git LFS pointer, not real data. "
            "Run `git lfs install && git lfs pull` inside the repo."
        )
    # explicit delimiter: sniffing is unreliable (it split a one-column ID file on the letter 'D')
    sep = "\t" if path.suffix.lower() == ".tsv" else ","
    df = pd.read_csv(path, sep=sep)
    if df.shape[0] == 0:
        sys.exit(f"[error] {path} is empty")
    return df


def find_smiles_col(df: pd.DataFrame, where: str) -> str:
    cands = [c for c in df.columns if "smiles" in str(c).lower() or "smile" in str(c).lower()]
    if not cands:
        sys.exit(f"[error] no SMILES-like column in {where}; columns = {list(df.columns)}")
    return cands[0]


def find_drugbank_col(df: pd.DataFrame, where: str) -> str:
    best, best_n = None, 0
    for c in df.columns:
        n = df[c].astype(str).str.strip().str.match(DB_RE).sum()
        if n > best_n:
            best, best_n = c, n
    if best is None:
        sys.exit(f"[error] no DrugBank-ID column (DBxxxxx) in {where}; columns = {list(df.columns)}")
    return best


_md = rdMolStandardize.MetalDisconnector()
# transition metals + lanthanides/heavy metals: kept (bonds disconnected), not stripped as counter-ions
_COMPLEX_METALS = set(range(21, 31)) | set(range(39, 49)) | set(range(57, 81))


def _parse(smi):
    """Parse a SMILES; fall back to lenient sanitization for hypervalent/odd valences
    (e.g. explicit-H platinum drugs), which strict parsing rejects."""
    mol = Chem.MolFromSmiles(smi)
    if mol is not None:
        return mol
    mol = Chem.MolFromSmiles(smi, sanitize=False)
    if mol is None:
        return None
    try:
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol, Chem.SANITIZE_ALL ^ Chem.SANITIZE_PROPERTIES)
    except Exception:
        return None
    return mol


def smiles_to_keys(smi):
    """Return (connectivity_key, full_key) or (None, None) if no InChIKey can be made.

    Normalisation: explicit H removed; metal complexes get their metal-ligand bonds
    disconnected (so differently drawn cisplatin, etc. agree); everything else keeps only
    its largest fragment (strips salts/solvents)."""
    if not isinstance(smi, str) or not smi.strip():
        return None, None
    mol = _parse(smi.strip())
    if mol is None:
        return None, None
    try:
        mol = Chem.RemoveHs(mol, sanitize=False)
        if any(a.GetAtomicNum() in _COMPLEX_METALS for a in mol.GetAtoms()):
            mol = _md.Disconnect(mol)
        else:
            mol = _chooser.choose(mol)
        key = inchi.MolToInchiKey(mol)
    except Exception:
        return None, None
    if not key:
        return None, None
    return key[:14], key


def add_keys(df: pd.DataFrame, smiles_col: str) -> pd.DataFrame:
    keys = df[smiles_col].map(smiles_to_keys)
    df = df.copy()
    df["key14"] = keys.map(lambda t: t[0])
    df["keyfull"] = keys.map(lambda t: t[1])
    return df


def load_tdc(name: str):
    """Load a TDC DrugSyn dataset; return (synergy rows, unique-drug table).

    Assumes the two drug columns are named Drug1 / Drug2 and hold SMILES (as in TDC's
    DrugSyn). If the real layout differs, the script stops and prints the columns.
    """
    from tdc.multi_pred import DrugSyn
    df = DrugSyn(name=name).get_data()
    cols = {str(c).lower(): c for c in df.columns}
    if "drug1" not in cols or "drug2" not in cols:
        sys.exit(f"[error] TDC '{name}': no Drug1/Drug2 columns; columns = {list(df.columns)}")
    c1, c2 = cols["drug1"], cols["drug2"]
    sample = pd.concat([df[c1], df[c2]]).dropna().astype(str).drop_duplicates().head(50)
    ok = sample.map(lambda x: Chem.MolFromSmiles(x) is not None).mean()
    if ok < 0.8:
        sys.exit(f"[error] TDC '{name}': {c1}/{c2} do not look like SMILES "
                 f"({ok:.0%} parse). columns = {list(df.columns)}; "
                 f"example = {sample.iloc[0][:60]!r}")
    syn = pd.DataFrame({"DrugID_row": df[c1].astype(str), "DrugID_col": df[c2].astype(str)})
    uniq = pd.Series(pd.concat([syn["DrugID_row"], syn["DrugID_col"]]).unique(), name="smiles")
    drugs = pd.DataFrame({"smiles_id": uniq, "smiles": uniq})
    print(f"[TDC] {name}: {len(df)} rows, columns = {list(df.columns)}")
    return syn, drugs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hoddi_dir", required=True)
    ap.add_argument("--synergy_dir", default=None,
                    help="folder with x_data/drug_SMILES.tsv and y_data/synergy.tsv")
    ap.add_argument("--tdc", nargs="+", default=None,
                    help="instead of --synergy_dir: TDC DrugSyn dataset names, "
                         "e.g. --tdc oncopolypharmacology drugcomb")
    ap.add_argument("--outdir", default=".", help="where to write overlap_report_<study>.csv")
    ap.add_argument("--study", default=None,
                    help="optional: report only this study; by default every study is reported")
    ap.add_argument("--study_col", default=None,
                    help="column of synergy.tsv that names the study; auto-detected if omitted")
    args = ap.parse_args()

    if (args.synergy_dir is None) == (args.tdc is None):
        sys.exit("[error] give exactly one of --synergy_dir or --tdc")
    hdir = Path(args.hoddi_dir)

    # ---------------- HODDI side ----------------
    smi_h = read_table(hdir / "DrugBankID2SMILES.csv")
    ids_h = read_table(hdir / "unique_drugbank_ids.csv")
    id_col_h = find_drugbank_col(smi_h, "DrugBankID2SMILES.csv")
    smi_col_h = find_smiles_col(smi_h, "DrugBankID2SMILES.csv")
    id_col_universe = find_drugbank_col(ids_h, "unique_drugbank_ids.csv")

    universe = set(ids_h[id_col_universe].astype(str).str.strip())
    smi_h[id_col_h] = smi_h[id_col_h].astype(str).str.strip()
    hod = smi_h[smi_h[id_col_h].isin(universe)].drop_duplicates(subset=[id_col_h])
    print(f"[HODDI] drugs in unique_drugbank_ids: {len(universe)}; "
          f"with a SMILES row: {len(hod)}")
    hod = add_keys(hod, smi_col_h)
    n_bad = hod["key14"].isna().sum()
    print(f"[HODDI] unparsable SMILES: {n_bad} ({n_bad / max(len(hod), 1):.1%})")
    if n_bad:
        raw = hod.loc[hod["key14"].isna(), smi_col_h]
        empty = raw.isna() | raw.astype(str).str.strip().isin(["", "nan", "None"])
        print(f"[HODDI]   of which empty/missing: {int(empty.sum())}; "
              f"non-empty but RDKit cannot parse: {int((~empty).sum())}")
        print("[HODDI]   examples of non-empty unparsable (first 5, truncated):",
              [str(x)[:60] for x in raw[~empty].head(5)])
    hod14 = set(hod["key14"].dropna())
    hodfull = set(hod["keyfull"].dropna())
    key2ids = (hod.dropna(subset=["key14"]).groupby("key14")[id_col_h]
               .apply(lambda x: ";".join(sorted(set(x)))).to_dict())

    if args.tdc:
        outdir = Path(args.outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        for name in args.tdc:
            syn_t, drugs_t = load_tdc(name)
            drugs_t = add_keys(drugs_t, "smiles")
            drugs_t["in_hoddi_14"] = drugs_t["key14"].isin(hod14)
            drugs_t["in_hoddi_full"] = drugs_t["keyfull"].isin(hodfull)
            report(name, syn_t, drugs_t, "smiles_id", "smiles",
                   outdir / f"overlap_report_{re.sub(r'[^A-Za-z0-9_.-]', '_', name)}.csv", key2ids)
        return

    # ---------------- synergy side (benchmark-folder route) ----------------
    sdir = Path(args.synergy_dir)
    drugs = read_table(sdir / "x_data" / "drug_SMILES.tsv")
    syn = read_table(sdir / "y_data" / "synergy.tsv")
    smi_col_s = find_smiles_col(drugs, "drug_SMILES.tsv")
    for need in ("DrugID_row", "DrugID_col"):
        if need not in syn.columns:
            sys.exit(f"[error] synergy.tsv lacks column {need}; columns = {list(syn.columns)}")
    # drug id column: the one in drug_SMILES.tsv whose values appear in the synergy drug columns
    all_ids = set(syn["DrugID_row"].astype(str)) | set(syn["DrugID_col"].astype(str))
    id_col_s = max(drugs.columns, key=lambda c: drugs[c].astype(str).isin(all_ids).sum())
    if drugs[id_col_s].astype(str).isin(all_ids).sum() == 0:
        sys.exit(f"[error] no drug-ID column in drug_SMILES.tsv matches synergy.tsv IDs; "
                 f"columns = {list(drugs.columns)}")
    drugs = drugs.drop_duplicates(subset=[id_col_s]).copy()
    drugs[id_col_s] = drugs[id_col_s].astype(str)
    drugs = add_keys(drugs, smi_col_s)
    drugs["in_hoddi_14"] = drugs["key14"].isin(hod14)
    drugs["in_hoddi_full"] = drugs["keyfull"].isin(hodfull)

    # which subsets to report: every study separately (if a study column exists) + the whole file
    print(f"[info] synergy.tsv columns: {list(syn.columns)}")
    study_cands = [c for c in syn.columns
                   if str(c).lower() in {"study", "source", "dataset", "data_source", "studyname"}]
    study_col = args.study_col or (study_cands[0] if study_cands else None)
    groups = {"ALL": syn}
    if study_col is not None:
        if study_col not in syn.columns:
            sys.exit(f"[error] --study_col {study_col} not in columns {list(syn.columns)}")
        vals = syn[study_col].astype(str)
        if args.study is not None:
            keep = [v for v in vals.unique() if v.upper() == args.study.upper()]
            if not keep:
                sys.exit(f"[error] no rows with {study_col} == {args.study}. "
                         f"Values: {sorted(vals.unique())[:30]}")
            groups = {}
        for v in sorted(vals.unique()):
            if args.study is None or v.upper() == args.study.upper():
                groups[v] = syn[vals == v]
    elif args.study is not None:
        sys.exit("[error] --study given but synergy.tsv has no study-like column "
                 f"(pass --study_col). Columns = {list(syn.columns)}")
    else:
        print("[info] no study-like column found; only the whole file is reported.")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for label, sub in groups.items():
        report(label, sub, drugs, id_col_s, smi_col_s,
               outdir / f"overlap_report_{re.sub(r'[^A-Za-z0-9_.-]', '_', label)}.csv", key2ids)


def report(label, syn, drugs, id_col_s, smi_col_s, out_path, key2ids):
    syn_ids = set(syn["DrugID_row"].astype(str)) | set(syn["DrugID_col"].astype(str))
    used = drugs[drugs[id_col_s].isin(syn_ids)]
    print(f"\n==================== {label}  (rows: {len(syn)}) ====================")
    print(f"[synergy] drugs used: {len(syn_ids)}; with SMILES row: {len(used)}; "
          f"unparsable SMILES: {used['key14'].isna().sum()}")
    for lvl, col in (("connectivity (14)", "in_hoddi_14"), ("full (27)", "in_hoddi_full")):
        print(f"[synergy] drugs found in HODDI, {lvl}: {int(used[col].sum())} / {len(used)} "
              f"({used[col].mean():.1%})")
    for lvl, col in (("connectivity (14)", "in_hoddi_14"), ("full (27)", "in_hoddi_full")):
        flag = dict(zip(drugs[id_col_s], drugs[col]))
        a = syn["DrugID_row"].astype(str).map(flag).fillna(False).astype(bool)
        b = syn["DrugID_col"].astype(str).map(flag).fillna(False).astype(bool)
        print(f"[synergy rows] {lvl}: both drugs in HODDI {(a & b).mean():.1%}, "
              f"at least one {(a | b).mean():.1%}")
    used = used.copy()
    used["hoddi_drugbank_ids"] = used["key14"].map(key2ids).fillna("")
    used[[id_col_s, smi_col_s, "key14", "in_hoddi_14", "in_hoddi_full",
          "hoddi_drugbank_ids"]].to_csv(out_path, index=False)
    print(f"Per-drug report: {out_path}")

    # unique unordered drug pairs with their HODDI ids (input for hoddi_pair_coverage.py)
    a = syn["DrugID_row"].astype(str)
    b = syn["DrugID_col"].astype(str)
    pairs = (pd.DataFrame({"drug_a": a.where(a <= b, b), "drug_b": b.where(a <= b, a)})
             .groupby(["drug_a", "drug_b"]).size().rename("n_rows").reset_index())
    id_map = dict(zip(used[id_col_s], used["hoddi_drugbank_ids"]))
    pairs["hoddi_ids_a"] = pairs["drug_a"].map(id_map).fillna("")
    pairs["hoddi_ids_b"] = pairs["drug_b"].map(id_map).fillna("")
    pairs_path = out_path.with_name(out_path.name.replace("overlap_report_", "pairs_"))
    pairs.to_csv(pairs_path, index=False)
    print(f"Drug-pair table ({len(pairs)} unique pairs): {pairs_path}")
    print("Unmatched drugs (connectivity level), first 40:",
          used[~used["in_hoddi_14"]][id_col_s].tolist()[:40])


if __name__ == "__main__":
    main()
