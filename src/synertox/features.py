"""Structure and expression features for the baselines (no learned encoders yet)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .pooling import symmetric_pool


class Featurizer:
    """ECFP (Morgan, count-free bit vectors) per drug id, pooled symmetrically per pair."""

    def __init__(self, smiles: dict, n_bits: int = 1024, radius: int = 2):
        from rdkit import Chem
        from rdkit.Chem import rdFingerprintGenerator
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
        self.ids = sorted(smiles)
        self.index = {d: i for i, d in enumerate(self.ids)}
        fps, self.bad = [], []
        for d in self.ids:
            m = Chem.MolFromSmiles(smiles[d])
            if m is None:                     # lenient parse via ids.py for odd valences
                from .ids import _parse
                m = _parse(smiles[d])
            if m is None:
                self.bad.append(d)
                fps.append(np.zeros(n_bits, dtype=np.uint8))
            else:
                fps.append(gen.GetFingerprintAsNumPy(m).astype(np.uint8))
        self.F = np.vstack(fps).astype(np.float32)
        self.n_bits = n_bits

    def pair(self, drug_a, drug_b) -> np.ndarray:
        ia = np.array([self.index[d] for d in drug_a])
        ib = np.array([self.index[d] for d in drug_b])
        return symmetric_pool(self.F[ia], self.F[ib])          # [fa+fb ; fa*fb]


class ExpressionPCA:
    """Standardise and project expression; fitted on the TRAINING cell lines only."""

    def __init__(self, n_components: int = 10):
        self.n_components = n_components

    def fit(self, expression: pd.DataFrame, cell_lines):
        from sklearn.decomposition import PCA
        X = expression.loc[sorted(set(map(str, cell_lines)))].to_numpy(float)
        self.mu_ = X.mean(0)
        self.sd_ = X.std(0)
        self.sd_[self.sd_ == 0] = 1.0
        k = max(1, min(self.n_components, X.shape[0] - 1, X.shape[1]))
        self.pca_ = PCA(n_components=k, random_state=0).fit((X - self.mu_) / self.sd_)
        self.expression_ = expression
        return self

    def transform(self, cell_lines) -> np.ndarray:
        X = self.expression_.loc[list(map(str, cell_lines))].to_numpy(float)
        return self.pca_.transform((X - self.mu_) / self.sd_)
