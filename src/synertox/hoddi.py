"""Fetching and locating HODDI files (Git LFS) and mapping DrugBank ids to canonical drug ids."""
from __future__ import annotations

import glob
import os
import subprocess

import pandas as pd

from .ids import canonical_drug_table

HODDI_URL = "https://github.com/TIML-Group/HODDI.git"


def _run(cmd, cwd=None, env=None):
    r = subprocess.run(cmd, cwd=cwd, env={**os.environ, **(env or {})},
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{(r.stdout + r.stderr)[-1500:]}")
    return r.stdout


def clone_hoddi(dest="/content/HODDI", url=HODDI_URL):
    """Clone WITHOUT downloading LFS objects (files are pointers until `pull_lfs`)."""
    if not os.path.isdir(os.path.join(dest, ".git")):
        _run(["git", "clone", "-q", url, dest], env={"GIT_LFS_SKIP_SMUDGE": "1"})
    return dest


def find_hoddi_paths(root) -> dict:
    """Discover (never assume) where the positive samples and SMILES tables are."""
    pos = sorted({os.path.dirname(p) for p in
                  glob.glob(os.path.join(root, "**", "positive_samples", "*.csv"), recursive=True)})
    smi = sorted(set(glob.glob(os.path.join(root, "**", "*[Ss][Mm][Ii][Ll][Ee][Ss]*.csv"),
                               recursive=True)))
    return {"positive_dirs": pos, "smiles_files": smi}


def pull_lfs(root, paths):
    """`git lfs pull` only the given files/folders (absolute or relative to root)."""
    inc = ",".join(os.path.relpath(p, root) + ("/*" if os.path.isdir(p) else "") for p in paths)
    _run(["git", "lfs", "pull", f"--include={inc}"], cwd=root)


def build_id_map(table: pd.DataFrame, id_col=None, smiles_col=None):
    """DrugBank id -> canonical drug id, from a table with an id and a SMILES column.

    Defaults to the first two columns; the caller should print the table head and override if
    that is wrong. Drugs without a usable structure are left out (they stay `db:<id>` in
    build_toxicity_table). Returns (id_map, canonical_table).
    """
    id_col = id_col or table.columns[0]
    smiles_col = smiles_col or table.columns[1]
    smi = table[smiles_col].fillna("").astype(str)
    t = canonical_drug_table(smi)
    sm2id = dict(zip(t["smiles"], t["drug_id"]))
    id_map = {i: sm2id[s] for i, s in zip(table[id_col].astype(str), smi)
              if s in sm2id and not str(sm2id[s]).startswith("raw:")}
    return id_map, t


def smiles_by_drug_id(canon_table: pd.DataFrame) -> dict:
    """drug_id -> SMILES for drugs with a usable structure (first SMILES seen per id)."""
    out = {}
    for d, smi in zip(canon_table["drug_id"], canon_table["smiles"]):
        if not str(d).startswith("raw:"):
            out.setdefault(d, smi)
    return out
