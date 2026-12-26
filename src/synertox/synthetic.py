"""Synthetic stand-ins with planted structure, for testing the harness without the real data.

Not science: a synthetic result says the code works, nothing about drugs. Synergy depends on
latent drug factors derived from the molecular fingerprint and on latent cell-line factors that
generate the expression, so feature models CAN learn it and the harness can be checked.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import SynergyData, build_synergy_table
from .ids import canonical_drug_table

_SUBS = ["C", "CC", "O", "N", "Cl", "F", "C(=O)O", "OC", "C#N", "S(=O)(=O)N",
         "C(F)(F)F", "N(C)C", "C(=O)N", "Br", "CCO", "C(C)C"]
_TEMPLATES = ["c1ccc({0})cc1{1}", "c1cc({0})ncc1{1}", "C1CC({0})CCC1{1}",
              "c1ccc2cc({0})ccc2c1{1}", "c1cc({0})sc1{1}", "c1cc({0})oc1{1}"]


def make_smiles(n: int, seed: int = 0) -> list:
    """n distinct valid SMILES (distinct by connectivity key)."""
    rng = np.random.default_rng(seed)
    out, seen = [], set()
    for _ in range(50 * n):
        s = rng.choice(_TEMPLATES).format(rng.choice(_SUBS), rng.choice(_SUBS))
        k = canonical_drug_table([s]).iloc[0]
        if k["has_key"] and k["key14"] not in seen:
            seen.add(k["key14"])
            out.append(s)
        if len(out) == n:
            return out
    raise RuntimeError("could not build enough distinct SMILES")


def _latents(smiles, dim, seed):
    from .features import Featurizer
    feat = Featurizer({f"d{i}": s for i, s in enumerate(smiles)}, n_bits=256)
    R = np.random.default_rng(seed + 1).normal(size=(256, dim))
    U = feat.F @ R
    return (U - U.mean(0)) / U.std(0)


def make_synergy(n_drugs=24, n_cells=20, n_tissues=4, n_genes=60, density=0.5,
                 noise=0.5, seed=0) -> SynergyData:
    """TDC-style raw frame -> SynergyData through the real builder."""
    rng = np.random.default_rng(seed)
    smiles = make_smiles(n_drugs, seed)
    U = _latents(smiles, 3, seed)
    tissue = np.arange(n_cells) % n_tissues
    centers = rng.normal(size=(n_tissues, 3)) * 1.5
    Z = centers[tissue] + rng.normal(size=(n_cells, 3)) * 0.4
    W = rng.normal(size=(3, n_genes))
    expr = Z @ W + rng.normal(size=(n_cells, n_genes)) * 0.3
    t_off = rng.normal(size=n_tissues)
    rows = []
    for i in range(n_drugs):
        for j in range(i + 1, n_drugs):
            for c in range(n_cells):
                if rng.random() < density:
                    a, b = (i, j) if rng.random() < 0.5 else (j, i)   # random order on purpose
                    y = (2 * U[i] @ U[j] + 1.5 * (U[i] + U[j]) @ Z[c] + t_off[tissue[c]]
                         + rng.normal() * noise)
                    rows.append((smiles[a], smiles[b], f"CL{c:02d}", expr[c], f"T{tissue[c]}", y))
    raw = pd.DataFrame(rows, columns=["Drug1", "Drug2", "Cell_Line_ID", "Cell_Line", "Tissue", "Y"])
    return build_synergy_table(raw, tissue="Tissue")


def write_synthetic_hoddi(folder, data: SynergyData, n_codes=12, max_reports=6, seed=0):
    """Write HODDI-layout CSVs (positive_samples style) for the drugs of `data`.
    Returns (id_map DrugBank->canonical id, true per-code weights)."""
    rng = np.random.default_rng(seed)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    ids = sorted(data.smiles)
    U = _latents([data.smiles[d] for d in ids], 3, seed)
    db = {d: f"DB{idx:05d}" for idx, d in enumerate(ids)}
    W, bias = rng.normal(size=(n_codes, 3)), rng.normal(size=n_codes) - 1.0
    recs, rid = [], 0
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            if rng.random() > 0.6:
                continue
            p = 1 / (1 + np.exp(-(bias + W @ (U[i] + U[j]))))
            for _ in range(rng.integers(1, max_reports + 1)):
                rid += 1
                for k in np.flatnonzero(rng.random(n_codes) < p):
                    recs.append((f"R{rid}", db[ids[i]], db[ids[j]], f"C{k:07d}", "1", "1"))
    df = pd.DataFrame(recs, columns=["report_id", "source", "target", "SE_label",
                                     "hyperedge_label", "serious"])
    half = len(df) // 2
    df.iloc[:half].to_csv(folder / "10_drug.csv", index=False)
    df.iloc[half:].to_csv(folder / "11_drug.csv", index=False)
    return {v: k for k, v in db.items()}, W
