"""Feature engineering + leakage-safe preprocessing pipelines.

Engineered features use ONLY approved prediction-time inputs (no target, no failure-mode flags, no IDs).
They are stateless row-wise formulas, so they cannot leak across folds. Data-dependent steps
(scaling, one-hot categories) are fitted inside each training fold via sklearn Pipeline.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C


class PhysicsFeatures(BaseEstimator, TransformerMixin):
    """Append domain features to the raw input frame.

    temp_diff_K   = process - air temperature            (heat-dissipation margin)
    power_W       = torque * rpm * 2*pi/60               (mechanical power)
    strain_minNm  = tool wear * torque                   (overstrain proxy)
    strain_ratio  = strain / Type-specific limit         (>1 means beyond documented limit)
    """

    def fit(self, X, y=None):  # stateless
        self._check(X)
        return self

    @staticmethod
    def _check(X):
        missing = [c for c in C.FEATURES if c not in X.columns]
        if missing:
            raise ValueError(f"missing input columns: {missing}")

    def transform(self, X):
        self._check(X)
        X = X[C.FEATURES].copy()
        X["temp_diff_K"] = X["Process temperature [K]"] - X["Air temperature [K]"]
        X["power_W"] = X["Torque [Nm]"] * X["Rotational speed [rpm]"] * 2 * math.pi / 60
        X["strain_minNm"] = X["Tool wear [min]"] * X["Torque [Nm]"]
        X["strain_ratio"] = X["strain_minNm"] / X["Type"].map(C.OSF_LIMITS).astype(float)
        return X

    def get_feature_names_out(self, input_features=None):
        return np.array(C.FEATURES + C.ENGINEERED_FEATURES)


def numeric_columns(feature_set: str) -> list[str]:
    if feature_set == "raw":
        return list(C.NUMERIC_FEATURES)
    if feature_set == "engineered":
        return list(C.NUMERIC_FEATURES) + list(C.ENGINEERED_FEATURES)
    raise ValueError("feature_set must be 'raw' or 'engineered'")


def build_pipeline(estimator, feature_set: str = "engineered", scale: bool = True) -> Pipeline:
    """[PhysicsFeatures] -> ColumnTransformer(OneHot(Type), Scaler?(numeric)) -> estimator."""
    num = numeric_columns(feature_set)
    pre = ColumnTransformer(
        [
            ("type", OneHotEncoder(categories=[["L", "M", "H"]], handle_unknown="error", sparse_output=False), ["Type"]),
            ("num", StandardScaler() if scale else "passthrough", num),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    steps = []
    if feature_set == "engineered":
        steps.append(("fe", PhysicsFeatures()))
    steps += [("prep", pre), ("model", clone(estimator))]
    return Pipeline(steps)


def transformed_feature_names(pipe: Pipeline) -> list[str]:
    return list(pipe.named_steps["prep"].get_feature_names_out())
