"""Canonical drug identity from structure.

SMILES -> (explicit H removed; metal complexes get metal-ligand bonds disconnected; otherwise
largest fragment kept) -> RDKit InChIKey. The first 14 characters (connectivity) are the main
match level: they merge stereoisomers and salts. The full 27-character key is stricter.
Same logic as scripts/data_audit/overlap_check.py, which stays stand-alone on purpose.
"""
from __future__ import annotations

import pandas as pd

_COMPLEX_METALS = set(range(21, 31)) | set(range(39, 49)) | set(range(57, 81))


def _rdkit():
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import inchi
        from rdkit.Chem.MolStandardize import rdMolStandardize
    except ImportError as e:  # pragma: no cover
        raise ImportError("rdkit is required for structure-based IDs: pip install rdkit") from e
    RDLogger.DisableLog("rdApp.*")
    return Chem, inchi, rdMolStandardize


def _parse(smi: str):
    """Parse a SMILES; fall back to lenient sanitisation for hypervalent/odd valences."""
    Chem, _, _ = _rdkit()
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
    """Return (connectivity_key, full_key), or (None, None) if no InChIKey can be made."""
    if not isinstance(smi, str) or not smi.strip():
        return None, None
    Chem, inchi, std = _rdkit()
    mol = _parse(smi.strip())
    if mol is None:
        return None, None
    try:
        mol = Chem.RemoveHs(mol, sanitize=False)
        if any(a.GetAtomicNum() in _COMPLEX_METALS for a in mol.GetAtoms()):
            mol = std.MetalDisconnector().Disconnect(mol)
        else:
            mol = std.LargestFragmentChooser().choose(mol)
        key = inchi.MolToInchiKey(mol)
    except Exception:
        return None, None
    if not key:
        return None, None
    return key[:14], key


def canonical_drug_table(smiles) -> pd.DataFrame:
    """One row per distinct input SMILES with columns smiles, key14, keyfull, drug_id, has_key.

    drug_id is the 14-character key, so different SMILES of one compound share an id.
    A SMILES with no usable key gets drug_id 'raw:<smiles>': it stays a separate drug and is
    flagged by has_key=False, never silently merged.
    """
    uniq = pd.Series(pd.unique(pd.Series(list(smiles)).dropna().astype(str)), name="smiles")
    keys = uniq.map(smiles_to_keys)
    out = pd.DataFrame({"smiles": uniq,
                        "key14": keys.map(lambda t: t[0]),
                        "keyfull": keys.map(lambda t: t[1])})
    out["has_key"] = out["key14"].notna()
    out["drug_id"] = out["key14"].where(out["has_key"], "raw:" + out["smiles"])
    return out
