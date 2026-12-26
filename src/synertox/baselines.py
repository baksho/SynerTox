"""Stage-2 baselines. Every model: fit on a training frame, predict a test frame.

Synergy frames have columns drug_a, drug_b, cell_line, y. The feature models use a symmetric
pair representation, so predict(A,B) == predict(B,A) exactly (tested).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import ExpressionPCA, Featurizer
from .splits import pair_keys


class PairMean:
    """Mean synergy of the same unordered pair in training; global mean for unseen pairs."""
    name = "pair_mean"

    def fit(self, df):
        self.mean_ = df["y"].groupby(pair_keys(df)).mean().to_dict()
        self.global_ = float(df["y"].mean())
        return self

    def predict(self, df):
        out = np.array([self.mean_.get(k, np.nan) for k in pair_keys(df)], float)
        self.fallback_rate_ = float(np.isnan(out).mean())
        return np.where(np.isnan(out), self.global_, out)


class CellLineMean:
    """Mean synergy of the cell line in training; global mean for unseen cell lines."""
    name = "cell_line_mean"

    def fit(self, df):
        self.mean_ = df["y"].groupby(df["cell_line"].astype(str)).mean().to_dict()
        self.global_ = float(df["y"].mean())
        return self

    def predict(self, df):
        out = df["cell_line"].astype(str).map(self.mean_).to_numpy(float)
        self.fallback_rate_ = float(np.isnan(out).mean())
        return np.where(np.isnan(out), self.global_, out)


class FeatureRegressor:
    """ECFP pair features + expression PCA -> a scikit-learn regressor."""

    def __init__(self, name, make_estimator, featurizer: Featurizer,
                 expression: pd.DataFrame, n_pca: int = 10):
        self.name, self.make_estimator = name, make_estimator
        self.feat, self.expression, self.n_pca = featurizer, expression, n_pca

    def _X(self, df):
        return np.hstack([self.feat.pair(df["drug_a"], df["drug_b"]),
                          self.pca_.transform(df["cell_line"])])

    def fit(self, df):
        self.pca_ = ExpressionPCA(self.n_pca).fit(self.expression, df["cell_line"])
        self.est_ = self.make_estimator().fit(self._X(df), df["y"].to_numpy(float))
        return self

    def predict(self, df):
        return np.asarray(self.est_.predict(self._X(df)), float)


def gbm(seed=0):
    from sklearn.ensemble import HistGradientBoostingRegressor
    return lambda: HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1,
                                                 random_state=seed)


def mlp(seed=0):
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return lambda: make_pipeline(StandardScaler(), MLPRegressor(
        hidden_layer_sizes=(256, 64), early_stopping=True, max_iter=300, random_state=seed))


def synergy_models(featurizer, expression, seed=0, n_pca=10) -> dict:
    return {"pair_mean": lambda: PairMean(), "cell_line_mean": lambda: CellLineMean(),
            "gbm_ecfp_pca": lambda: FeatureRegressor("gbm_ecfp_pca", gbm(seed), featurizer,
                                                     expression, n_pca),
            "mlp_ecfp_pca": lambda: FeatureRegressor("mlp_ecfp_pca", mlp(seed), featurizer,
                                                     expression, n_pca)}


# ---------------------------------------------------------------------------- toxicity
class PrevalenceTox:
    """Per-code training prevalence, the same for every pair."""
    name = "prevalence"

    def fit(self, pairs, Y):
        self.p_ = np.asarray(Y, float).mean(0)
        return self

    def predict(self, pairs):
        return np.tile(self.p_, (len(pairs), 1))


class LogRegTox:
    """One logistic regression per code on symmetric ECFP pair features.
    A code with a single class in training falls back to its prevalence."""
    name = "logreg_ecfp"

    def __init__(self, featurizer: Featurizer, C: float = 0.1):
        self.feat, self.C = featurizer, C

    def fit(self, pairs, Y):
        from sklearn.linear_model import LogisticRegression
        X, Y = self.feat.pair(pairs["drug_a"], pairs["drug_b"]), np.asarray(Y)
        self.models_, self.prior_ = [], Y.mean(0)
        for j in range(Y.shape[1]):
            self.models_.append(None if len(np.unique(Y[:, j])) < 2 else
                                LogisticRegression(C=self.C, max_iter=500).fit(X, Y[:, j]))
        return self

    def predict(self, pairs):
        X = self.feat.pair(pairs["drug_a"], pairs["drug_b"])
        return np.column_stack([np.full(len(X), self.prior_[j]) if m is None
                                else m.predict_proba(X)[:, 1]
                                for j, m in enumerate(self.models_)])
