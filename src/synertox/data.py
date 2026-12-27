"""Loaders and table builders for the synergy (O'Neil via TDC) and toxicity (HODDI) data.

Real-data caveat: `build_synergy_table` and `load_hoddi_edges` are tested on synthetic
stand-ins only. The TDC column names and the HODDI layout were inspected in the data audit
(HODDI columns: report_id, source, target, SE_label, hyperedge_label, serious) but TDC's exact
frame was not available to this code. Both functions stop with the real columns on a mismatch.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .ids import canonical_drug_table


# ----------------------------------------------------------------------------- synergy
@dataclass
class SynergyData:
    rows: pd.DataFrame            # drug_a <= drug_b (canonical ids), cell_line, [tissue], y
    smiles: dict                  # drug_id -> SMILES (first seen)
    expression: pd.DataFrame      # index = cell_line, columns = genes/features
    drug_table: pd.DataFrame      # canonical_drug_table output (audit trail)


def build_synergy_table(raw: pd.DataFrame, *, drug1="Drug1", drug2="Drug2",
                        cell_id="Cell_Line_ID", cell_expr="Cell_Line", y="Y",
                        tissue=None) -> SynergyData:
    """Turn a TDC-style DrugSyn frame into canonical tables.

    Drug columns hold SMILES; `cell_expr` holds one expression vector per row; `cell_id` names
    the cell line. Drug ids are structure-based (see ids.py), so one compound drawn two ways is
    one drug. Within each row the two ids are sorted, so (A,B) and (B,A) are the same pair.
    """
    need = [drug1, drug2, cell_id, cell_expr, y] + ([tissue] if tissue else [])
    missing = [c for c in need if c not in raw.columns]
    if missing:
        raise ValueError(f"missing columns {missing}; the frame has {list(raw.columns)}")
    if raw[[drug1, drug2, cell_id, y]].isna().any().any():
        raise ValueError("NaN in drug, cell-line or label columns; clean the frame first")

    table = canonical_drug_table(pd.concat([raw[drug1], raw[drug2]]))
    sm2id = dict(zip(table["smiles"], table["drug_id"]))
    a = raw[drug1].astype(str).map(sm2id).to_numpy(object)
    b = raw[drug2].astype(str).map(sm2id).to_numpy(object)
    lo, hi = np.where(a <= b, a, b), np.where(a <= b, b, a)
    rows = pd.DataFrame({"drug_a": lo, "drug_b": hi,
                         "cell_line": raw[cell_id].astype(str).to_numpy(),
                         "y": raw[y].astype(float).to_numpy()})
    if tissue:
        rows["tissue"] = raw[tissue].astype(str).to_numpy()

    expr = {}
    for cid, vec in zip(raw[cell_id].astype(str), raw[cell_expr]):
        v = np.asarray(vec, dtype=float).ravel()
        if cid in expr and not np.array_equal(expr[cid], v):
            raise ValueError(f"cell line {cid!r} has two different expression vectors")
        expr[cid] = v
    dims = {len(v) for v in expr.values()}
    if len(dims) != 1:
        raise ValueError(f"expression vectors differ in length: {sorted(dims)}")
    expression = pd.DataFrame.from_dict(expr, orient="index")
    if not np.isfinite(expression.to_numpy()).all():
        raise ValueError("non-finite values in expression")

    smiles = {}
    for s, d in sm2id.items():
        smiles.setdefault(d, s)
    return SynergyData(rows, smiles, expression, table)


def load_oneil_tdc(**kw) -> SynergyData:
    """O'Neil via TDC `DrugSyn('oncopolypharmacology')`. Needs PyTDC and ~1.6 GB download.
    UNTESTED on the real file: on a column mismatch, build_synergy_table lists the real columns,
    and any column name can be overridden through **kw (drug1=..., cell_expr=..., ...)."""
    from tdc.multi_pred import DrugSyn
    raw = DrugSyn(name="oncopolypharmacology").get_data()
    return build_synergy_table(raw, **kw)


# ---------------------------------------------------------------------------- toxicity
HODDI_COLS = ["report_id", "source", "target", "SE_label", "hyperedge_label", "serious"]


def load_hoddi_edges(folder) -> pd.DataFrame:
    """Read every CSV in a HODDI `positive_samples` folder (one row = a drug pair in one FAERS
    report with one side-effect code). Refuses Git-LFS pointer files."""
    folder = Path(folder)
    files = sorted(folder.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no CSV files in {folder}")
    frames = []
    for f in files:
        with open(f, "rb") as fh:
            if fh.read(40).startswith(b"version https://git-lfs"):
                raise RuntimeError(f"{f} is a Git LFS pointer; run `git lfs pull` in the HODDI repo")
        header = list(pd.read_csv(f, nrows=0).columns)
        missing = [c for c in ("report_id", "source", "target", "SE_label") if c not in header]
        if missing:
            raise ValueError(f"{f} lacks columns {missing}; it has {header}")
        frames.append(pd.read_csv(f, usecols=[c for c in HODDI_COLS if c in header], dtype=str))
    return pd.concat(frames, ignore_index=True)


@dataclass
class ToxicityData:
    pairs: pd.DataFrame       # drug_a <= drug_b, n_reports
    Y: np.ndarray             # (n_pairs, K) uint8
    codes: list               # side-effect codes, column order of Y
    code_counts: pd.Series    # pairs carrying each code, over ALL pairs (before top-K)


def build_toxicity_table(edges: pd.DataFrame, top_k=30, min_reports=1,
                         min_pairs_per_code=1, id_map=None) -> ToxicityData:
    """Pair-level multi-label table from HODDI edges.

    y[pair, code] = 1 if `code` was reported with that pair in >= min_reports distinct reports.
    Closed-world assumption (a design choice, see docs/DESIGN.md): a code never reported for a
    pair that appears in HODDI counts as 0. The top_k codes are those carried by the most pairs.
    id_map (optional dict DrugBank id -> canonical drug id) puts HODDI drugs on the same ids as
    the synergy data; unmapped ids become 'db:<id>' so they stay distinct.
    """
    for c in ("report_id", "source", "target", "SE_label"):
        if c not in edges.columns:
            raise ValueError(f"edges lack column {c!r}; they have {list(edges.columns)}")
    s, t = edges["source"].astype(str), edges["target"].astype(str)
    if id_map is not None:
        s = s.map(lambda x: id_map.get(x, f"db:{x}"))
        t = t.map(lambda x: id_map.get(x, f"db:{x}"))
    lo, hi = s.where(s <= t, t), t.where(s <= t, s)
    e = pd.DataFrame({"drug_a": lo, "drug_b": hi, "report_id": edges["report_id"].astype(str),
                      "code": edges["SE_label"].astype(str)})
    e = e[e["drug_a"] != e["drug_b"]]
    per = e.groupby(["drug_a", "drug_b", "code"])["report_id"].nunique().rename("n").reset_index()
    per = per[per["n"] >= min_reports]
    n_reports = (e.groupby(["drug_a", "drug_b"])["report_id"].nunique().rename("n_reports"))
    pair_index = per[["drug_a", "drug_b"]].drop_duplicates().set_index(["drug_a", "drug_b"])
    pairs = pair_index.join(n_reports).reset_index()
    code_counts = per.groupby("code").size().sort_values(ascending=False)
    code_counts = code_counts[code_counts >= min_pairs_per_code]
    codes = list(code_counts.index[:top_k])
    row_of = {(a, b): i for i, (a, b) in enumerate(zip(pairs["drug_a"], pairs["drug_b"]))}
    col_of = {c: j for j, c in enumerate(codes)}
    Y = np.zeros((len(pairs), len(codes)), dtype=np.uint8)
    for a, b, c in zip(per["drug_a"], per["drug_b"], per["code"]):
        if c in col_of:
            Y[row_of[(a, b)], col_of[c]] = 1
    return ToxicityData(pairs, Y, codes, code_counts)


def exclude_drugs(pairs: pd.DataFrame, drugs) -> np.ndarray:
    """Boolean keep-mask: False for any pair containing a drug in `drugs`.
    Use it to drop HODDI pairs of held-out synergy drugs from toxicity training."""
    drugs = set(map(str, drugs))
    return ~(pairs["drug_a"].astype(str).isin(drugs) | pairs["drug_b"].astype(str).isin(drugs)).to_numpy()


def audit_summary(data: SynergyData, expected=None) -> pd.DataFrame:
    """Observed counts next to the Stage-0 audit values, with a match flag.
    A mismatch means the drug matching or the data version differs from the audit."""
    expected = expected or {"rows": 23052, "drugs": 38, "pairs": 583}
    r = data.rows
    obs = {"rows": len(r), "drugs": len(set(r.drug_a) | set(r.drug_b)),
           "pairs": len(r[["drug_a", "drug_b"]].drop_duplicates()),
           "cell_lines": r.cell_line.nunique(), "expression_dim": data.expression.shape[1],
           "drugs_without_key": int((~data.drug_table.has_key).sum())}
    return pd.DataFrame([{"quantity": k, "observed": v, "audit": expected.get(k),
                          "match": (v == expected[k]) if k in expected else None}
                         for k, v in obs.items()])


# ---------------------------------------------------------------------------- raw-data cache
# Dataverse file id used by PyTDC 1.1.15 for this dataset (tdc/metadata.py), for the manual route.
TDC_FILE_IDS = {"oncopolypharmacology": 4167358}


def _tdc_download(name="oncopolypharmacology", data_dir="data", report_every=15):
    """Download a TDC DrugSyn set, printing the size of `data_dir` while it runs (TDC itself
    prints no progress). Runs the download in a thread so progress can be reported."""
    import os
    import threading
    import time
    from tdc.multi_pred import DrugSyn
    box = {}

    def work():
        try:
            box["raw"] = DrugSyn(name=name).get_data()
        except BaseException as e:      # surfaced in the caller
            box["err"] = e

    def mb():
        if not os.path.isdir(data_dir):
            return 0.0
        return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(data_dir)
                   for f in fs) / 1e6

    th = threading.Thread(target=work, daemon=True)
    th.start()
    t0 = time.time()
    while th.is_alive():
        print(f"  downloading/loading {name}: {time.time() - t0:5.0f}s, {data_dir}/ = {mb():.0f} MB",
              flush=True)
        th.join(report_every)
    if "err" in box:
        bad = _remove_html_downloads(data_dir)
        if bad:
            raise RuntimeError(
                "TDC saved an HTML page instead of the dataset (the data host answered with an "
                "error or a block page), so the download failed. Removed the bad file(s) so a "
                "retry downloads again. What the server sent:\n" + "\n".join(
                    f"  {f}: {text!r}" for f, text in bad) +
                "\nIf it keeps failing: open https://dataverse.harvard.edu/api/access/datafile/"
                f"{TDC_FILE_IDS.get(name, '<id>')} in your own browser, save the file as "
                f"'{name}.pkl' into your raw-data folder on Drive, and re-run; it is then loaded "
                "from there.") from box["err"]
        raise box["err"]
    return box["raw"]


def _remove_html_downloads(data_dir, max_bytes=100_000):
    """Delete small files in `data_dir` that start like HTML; return [(path, first 300 chars)]."""
    import os
    out = []
    if not os.path.isdir(data_dir):
        return out
    for r, _, fs in os.walk(data_dir):
        for f in fs:
            path = os.path.join(r, f)
            if os.path.getsize(path) > max_bytes:
                continue
            with open(path, "rb") as fh:
                head = fh.read(300)
            if head.lstrip()[:1] == b"<":
                out.append((path, head.decode("utf-8", "replace")))
                os.remove(path)
    return out


def load_oneil_raw(cache_dir, name="oncopolypharmacology", refresh=False):
    """Raw TDC frame, cached as a pickle in `cache_dir` (e.g. on Google Drive).
    First call downloads and saves; later calls (any session) just read the file."""
    cache = Path(cache_dir) / f"{name}_raw.pkl"
    manual = Path(cache_dir) / f"{name}.pkl"     # TDC's own file, if you downloaded it yourself
    if manual.exists() and not cache.exists() and not refresh:
        print(f"loading manually placed file {manual}")
        raw = pd.read_pickle(manual)
        raw.to_pickle(cache)
        return raw
    if cache.exists() and not refresh:
        print(f"loading cached {cache} ({cache.stat().st_size / 1e6:.0f} MB)")
        return pd.read_pickle(cache)
    raw = _tdc_download(name)
    cache.parent.mkdir(parents=True, exist_ok=True)
    raw.to_pickle(cache)
    print(f"cached to {cache}")
    return raw


# ---------------------------------------------------------------------------- PyTDC install
_PIP_NAME = {"sklearn": "scikit-learn", "pkg_resources": "setuptools<81", "cv2": "opencv-python",
             "yaml": "pyyaml", "dateutil": "python-dateutil", "PIL": "pillow"}


def ensure_tdc(max_installs=12, _try_import=None, _pip=None):
    """Make `from tdc.multi_pred import DrugSyn` importable.

    PyTDC's normal install can fail on new Python versions, and `--no-deps` leaves its
    dependencies out. This installs PyTDC without dependencies if needed, then installs each
    module the import reports missing (checked in a clean Python 3.13 environment: setuptools<81
    for pkg_resources, fuzzywuzzy, huggingface_hub, tiledbsoma, cellxgene_census, gget).
    Returns the list of pip names it installed. Raises if the import still fails.
    """
    import re
    import subprocess
    import sys

    def try_import():
        import importlib
        for m in [k for k in sys.modules if k == "tdc" or k.startswith("tdc.")]:
            del sys.modules[m]
        importlib.invalidate_caches()
        importlib.import_module("tdc.multi_pred")

    def pip(*args):
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args],
                           capture_output=True, text=True)
        return r.returncode == 0, (r.stdout + r.stderr)[-800:]

    try_import = _try_import or try_import
    pip = _pip or pip
    installed = []
    for _ in range(max_installs + 1):
        try:
            try_import()
            return installed
        except ModuleNotFoundError as e:
            missing = (e.name or "").split(".")[0]
            if missing == "tdc":
                ok, out = pip("PyTDC", "--no-deps")
                name = "PyTDC"
            else:
                name = _PIP_NAME.get(missing, missing)
                ok, out = pip(name)
            if not ok or not missing:
                raise RuntimeError(f"pip install {name} failed:\n{out}") from e
            installed.append(name)
    raise RuntimeError(f"PyTDC still not importable after installing {installed}")
