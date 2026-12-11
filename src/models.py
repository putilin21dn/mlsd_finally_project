"""Baseline ladder. Every rung is a Scorer: fitted transformer + estimator + optional calibrator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import CATEGORICAL, FEATURES, FeatureTransformer

COMPLEXITY = {"constant": 0, "rule": 1, "logistic": 2, "hgb": 3}


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


@dataclass
class PlattCalibrator:
    a: float = 1.0
    b: float = 0.0

    def fit(self, p: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p)[:, None], y)
        self.a, self.b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        return self

    def __call__(self, p: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-(self.a * _logit(p) + self.b)))


@dataclass
class Scorer:
    name: str
    params: dict[str, Any]
    transformer: FeatureTransformer
    estimator: Any = None
    calibrator: PlattCalibrator | None = None
    feature_names: tuple[str, ...] = field(default=FEATURES)

    @property
    def complexity(self) -> int:
        return COMPLEXITY[self.name.split("_")[0]]

    def predict_click(self, raw: Mapping[str, np.ndarray], calibrated: bool = True) -> np.ndarray:
        """P(click) at the positions given in `raw`."""
        n = len(raw["text_sim"])
        if self.name == "constant":
            p = np.full(n, self.transformer.ctr_prior)
        elif self.name == "rule":
            p = np.asarray(raw["text_sim"], dtype=np.float64)
        else:
            p = self.estimator.predict_proba(self.transformer.transform(raw))[:, 1]
        if calibrated and self.calibrator is not None:
            p = self.calibrator(p)
        return p

    def rank_scores(self, raw: Mapping[str, np.ndarray]) -> np.ndarray:
        """Monotone in P(click); callers pass every candidate at the same fixed position."""
        if self.name == "constant":
            return np.zeros(len(raw["text_sim"]))
        return self.predict_click(raw, calibrated=False)


def fit_scorer(name: str, params: dict[str, Any], raw: Mapping[str, np.ndarray], y: np.ndarray,
               ctr_smoothing: float, seed: int, hgb_constraints: dict[str, Any] | None = None) -> Scorer:
    tr = FeatureTransformer(ctr_smoothing).fit(raw, y)
    if name in ("constant", "rule"):
        return Scorer(name, params, tr)
    X = tr.transform(raw)
    cat_idx = [FEATURES.index(c) for c in CATEGORICAL]
    num_idx = [i for i in range(len(FEATURES)) if i not in cat_idx]
    if name == "logistic":
        pre = ColumnTransformer([
            ("num", StandardScaler(), num_idx),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_idx),
        ])
        est = _NanSafe(Pipeline([("pre", pre), ("lr", LogisticRegression(C=params["C"], max_iter=params["max_iter"]))]))
    elif name.startswith("hgb"):
        c = hgb_constraints or {}
        inter = [[FEATURES.index(f) for f in group] for group in c.get("interaction_cst", [])] or None
        mono = [int(c.get("monotonic_cst", {}).get(f, 0)) for f in FEATURES]
        est = HistGradientBoostingClassifier(
            categorical_features=cat_idx, early_stopping=False, random_state=seed,
            interaction_cst=inter, monotonic_cst=mono, **params
        )
    else:
        raise ValueError(name)
    est.fit(X, y)
    return Scorer(name, params, tr, est)


class _NanSafe:
    """Logistic pipeline cannot take NaN: the unknown category code becomes an unseen level."""

    def __init__(self, pipe: Pipeline):
        self.pipe = pipe

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_NanSafe":
        self.pipe.fit(np.where(np.isnan(X), -1.0, X), y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.pipe.predict_proba(np.where(np.isnan(X), -1.0, X))


class FoldedLinear:
    """Same logistic model without sklearn dispatch: scaler folded into weights, one-hot as a table."""

    def __init__(self, pipe: Pipeline):
        pre, lr = pipe.named_steps["pre"], pipe.named_steps["lr"]
        scaler, ohe = pre.named_transformers_["num"], pre.named_transformers_["cat"]
        self.num_idx = np.asarray(pre.transformers_[0][2])
        self.cat_col = int(pre.transformers_[1][2][0])
        coef, n = lr.coef_[0], len(self.num_idx)
        self.w = coef[:n] / scaler.scale_
        self.b = float(lr.intercept_[0] - np.sum(coef[:n] * scaler.mean_ / scaler.scale_))
        levels = ohe.categories_[0]
        self.table = np.zeros(int(levels.max()) + 2)  # last slot: unknown level, weight 0
        for level, w in zip(levels, coef[n:]):
            if level >= 0:
                self.table[int(level)] = w

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        code = X[:, self.cat_col]
        unknown = len(self.table) - 1
        ok = ~np.isnan(code) & (code >= 0) & (code < unknown)
        idx = np.where(ok, code, unknown).astype(np.int64)
        return X[:, self.num_idx] @ self.w + self.b + self.table[idx]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = 1.0 / (1.0 + np.exp(-self.decision_function(X)))
        return np.column_stack([1.0 - p, p])


def fold_linear(scorer: Scorer) -> Scorer:
    if not isinstance(scorer.estimator, _NanSafe):
        raise TypeError("only the logistic rung can be folded")
    return Scorer("logistic_folded", scorer.params, scorer.transformer, FoldedLinear(scorer.estimator.pipe), scorer.calibrator)
