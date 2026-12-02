"""Model zoo, repeated-CV benchmarking, feature-set ablation and bounded hyperparameter search.

Everything here fits ONLY on the training partition. Preprocessing lives inside the Pipeline, so it is
re-fitted within every CV fold (no leakage from validation/test or from held-out folds).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import RandomizedSearchCV, RepeatedStratifiedKFold, StratifiedKFold, cross_validate
from sklearn.svm import SVC

from . import config as C
from .features import PhysicsFeatures, build_pipeline

SEED = C.RANDOM_SEED
SCORING = {
    "average_precision": "average_precision",
    "roc_auc": "roc_auc",
    "recall": make_scorer(recall_score, zero_division=0),
    "precision": make_scorer(precision_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "balanced_accuracy": "balanced_accuracy",
}
CW = [None, "balanced"]

# name -> (default estimator, needs_scaling, search space for `model__*`)
def model_zoo() -> dict:
    return {
        "dummy_prior": (DummyClassifier(strategy="prior"), False, {}),
        "logistic_regression": (
            LogisticRegression(max_iter=5000, random_state=SEED), True,
            {"C": loguniform(1e-2, 1e3), "class_weight": CW}),
        "random_forest": (
            RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=SEED), False,
            {"max_depth": [4, 6, 8, 12, None], "min_samples_leaf": randint(1, 12),
             "max_features": ["sqrt", 0.5, 0.8], "class_weight": CW + ["balanced_subsample"]}),
        "hist_gradient_boosting": (
            HistGradientBoostingClassifier(early_stopping=False, random_state=SEED), False,
            {"learning_rate": loguniform(0.02, 0.3), "max_leaf_nodes": randint(6, 40),
             "min_samples_leaf": randint(10, 60), "l2_regularization": loguniform(1e-3, 10),
             "max_iter": [100, 200, 300], "class_weight": CW}),
        "svm_rbf": (
            SVC(kernel="rbf", random_state=SEED), True,
            {"C": loguniform(0.1, 300), "gamma": loguniform(1e-3, 1.0), "class_weight": CW}),
    }


def cv_evaluate(pipe, X, y, n_splits=C.CV_FOLDS, n_repeats=C.CV_REPEATS) -> dict:
    """Repeated stratified CV on TRAINING data. Returns mean/std per metric + fit time."""
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=SEED)
    t = time.time()
    r = cross_validate(pipe, X, y, cv=cv, scoring=SCORING, n_jobs=1, error_score="raise")
    out = {"n_fits": n_splits * n_repeats, "wall_time_s": round(time.time() - t, 1)}
    for k in SCORING:
        v = r[f"test_{k}"]
        out[f"{k}_mean"], out[f"{k}_std"] = float(v.mean()), float(v.std())
    return out


def ablation(X, y, log=print) -> pd.DataFrame:
    """Default-hyperparameter CV for every model x feature set (raw vs engineered)."""
    rows = []
    for name, (est, scale, _) in model_zoo().items():
        for fs in (["raw"] if name == "dummy_prior" else ["raw", "engineered"]):
            res = cv_evaluate(build_pipeline(est, fs, scale), X, y)
            rows.append({"model": name, "feature_set": fs, **res})
            log(f"  [ablation] {name:24s} {fs:10s} AP={res['average_precision_mean']:.3f}±{res['average_precision_std']:.3f}  ({res['wall_time_s']}s)")
    return pd.DataFrame(rows)


def choose_feature_set(abl: pd.DataFrame) -> str:
    """Pre-declared rule: feature set with the higher mean CV Average Precision across the learned models."""
    a = abl[abl.model != "dummy_prior"].groupby("feature_set")["average_precision_mean"].mean()
    return str(a.idxmax())


def tune_model(name, X, y, feature_set, log=print):
    est, scale, space = model_zoo()[name]
    pipe = build_pipeline(est, feature_set, scale)
    t = time.time()
    rs = RandomizedSearchCV(
        pipe, {f"model__{k}": v for k, v in space.items()}, n_iter=C.TUNE_ITER, scoring="average_precision",
        cv=StratifiedKFold(C.TUNE_CV_FOLDS, shuffle=True, random_state=SEED), random_state=SEED,
        n_jobs=1, refit=True, error_score="raise")
    rs.fit(X, y)
    secs = round(time.time() - t, 1)
    log(f"  [tune] {name:24s} best CV AP={rs.best_score_:.3f}  params={rs.best_params_}  ({secs}s)")
    return rs, secs


def rule_reference_scores(X: pd.DataFrame) -> np.ndarray:
    """NOT a learned model: the documented HDF/PWF/OSF generating rules as a 0/1 alarm (reference only)."""
    F = PhysicsFeatures().transform(X)
    hdf = (F.temp_diff_K < 8.6) & (F["Rotational speed [rpm]"] < 1380)
    pwf = (F.power_W < 3500) | (F.power_W > 9000)
    osf = F.strain_ratio > 1
    return (hdf | pwf | osf).astype(float).to_numpy()
