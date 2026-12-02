"""Explainability: permutation importance, model-specific importance, SHAP (global + local).

Explanations describe MODEL behaviour, not physical causation. Reference data is stated in each output.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from . import config as C
from .features import transformed_feature_names


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def permutation_raw(pipe, X, y, n_repeats=30) -> pd.DataFrame:
    """Permute the 6 RAW input columns of the full pipeline; drop in Average Precision."""
    r = permutation_importance(pipe, X, y, scoring="average_precision", n_repeats=n_repeats, random_state=C.RANDOM_SEED, n_jobs=1)
    return pd.DataFrame({"feature": X.columns, "ap_drop_mean": r.importances_mean, "ap_drop_std": r.importances_std}).sort_values("ap_drop_mean", ascending=False)


def permutation_transformed(pipe, X, y, n_repeats=30) -> pd.DataFrame:
    """Permute columns AFTER feature engineering (estimator-level view, incl. engineered features)."""
    Xt = pipe[:-1].transform(X)
    r = permutation_importance(pipe.named_steps["model"], Xt, y, scoring="average_precision", n_repeats=n_repeats, random_state=C.RANDOM_SEED, n_jobs=1)
    return pd.DataFrame({"feature": Xt.columns, "ap_drop_mean": r.importances_mean, "ap_drop_std": r.importances_std}).sort_values("ap_drop_mean", ascending=False)


def impurity_importance(pipe) -> pd.DataFrame | None:
    est = pipe.named_steps["model"]
    if not hasattr(est, "feature_importances_"):
        return None
    return pd.DataFrame({"feature": transformed_feature_names(pipe), "impurity_importance": est.feature_importances_}).sort_values("impurity_importance", ascending=False)


def plot_permutation(raw_df, tr_df, fname):
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    for a, d, t in ((ax[0], raw_df, "raw input columns"), (ax[1], tr_df, "after feature engineering")):
        d = d.iloc[::-1]
        a.barh(d.feature, d.ap_drop_mean, xerr=d.ap_drop_std, color="#4C72B0")
        a.set(xlabel="drop in Average Precision when permuted", title=f"Permutation importance (validation) — {t}")
        a.grid(axis="x", alpha=.3)
    fig.savefig(C.FIGURES_DIR / fname, dpi=130, bbox_inches="tight"); plt.close(fig)


def _explainer(est, Xt_bg: pd.DataFrame):
    import shap
    name = type(est).__name__
    if name in ("RandomForestClassifier", "ExtraTreesClassifier", "HistGradientBoostingClassifier"):
        try:
            return shap.TreeExplainer(est), ("probability of failure" if name != "HistGradientBoostingClassifier" else "log-odds (raw margin)"), "TreeExplainer"
        except Exception:  # noqa: BLE001
            pass
    if name == "LogisticRegression":
        return shap.LinearExplainer(est, Xt_bg), "log-odds", "LinearExplainer"
    bg = shap.sample(Xt_bg, 100, random_state=C.RANDOM_SEED)
    f = lambda A: est.predict_proba(pd.DataFrame(A, columns=Xt_bg.columns))[:, 1]  # noqa: E731
    return shap.Explainer(f, bg), "probability of failure", "model-agnostic Explainer"


def _values(expl, Xt):
    v = expl(Xt) if not hasattr(expl, "shap_values") else expl.shap_values(Xt)
    v = getattr(v, "values", v)
    if isinstance(v, list):
        v = v[1]
    v = np.asarray(v)
    if v.ndim == 3:
        v = v[:, :, 1]
    return v


def shap_global(pipe, X, fname_beeswarm, n=500) -> dict:
    """SHAP on a validation sample. Returns status + mean|SHAP| table; saves a beeswarm plot."""
    try:
        import shap  # noqa: F401
    except ImportError:
        return {"status": "skipped: shap not installed"}
    try:
        est = pipe.named_steps["model"]
        Xt = pipe[:-1].transform(X)
        Xs = Xt.sample(min(n, len(Xt)), random_state=C.RANDOM_SEED)
        expl, scale, kind = _explainer(est, Xs)
        v = _values(expl, Xs)
        import shap
        plt = _plt()
        shap.summary_plot(v, Xs, show=False, max_display=12)
        plt.title(f"SHAP summary (validation sample n={len(Xs)}; scale: {scale})", fontsize=9)
        plt.savefig(C.FIGURES_DIR / fname_beeswarm, dpi=130, bbox_inches="tight"); plt.close("all")
        tbl = pd.DataFrame({"feature": Xs.columns, "mean_abs_shap": np.abs(v).mean(axis=0)}).sort_values("mean_abs_shap", ascending=False)
        return {"status": "ran", "explainer": kind, "scale": scale, "n_rows": int(len(Xs)), "reference_data": "validation sample", "table": tbl}
    except Exception as e:  # noqa: BLE001
        return {"status": f"failed: {type(e).__name__}: {e}"}


def shap_local(pipe, cases: dict[str, pd.DataFrame], bg_X, fname) -> dict:
    """cases: label -> 1-row raw frame (e.g. TP/FP/FN from the test set). Saves a 3-panel contribution plot."""
    try:
        import shap  # noqa: F401
        est = pipe.named_steps["model"]
        bg = pipe[:-1].transform(bg_X.sample(min(300, len(bg_X)), random_state=C.RANDOM_SEED))
        expl, scale, kind = _explainer(est, bg)
        plt = _plt()
        fig, axes = plt.subplots(len(cases), 1, figsize=(8.5, 3.3 * len(cases))); fig.subplots_adjust(hspace=0.6)
        axes = np.atleast_1d(axes); out = {}
        for ax, (lab, row) in zip(axes, cases.items()):
            Xt = pipe[:-1].transform(row)
            v = _values(expl, Xt)[0]
            order = np.argsort(np.abs(v))[::-1][:6][::-1]
            ax.barh([f"{Xt.columns[i]}={Xt.iloc[0, i]:.3g}" for i in order], v[order], color=["#C44E52" if x > 0 else "#4C72B0" for x in v[order]])
            ax.set_title(f"{lab}", fontsize=10); ax.set_xlabel(f"SHAP ({scale})"); ax.tick_params(axis="y", labelsize=9)
            out[lab] = {Xt.columns[i]: float(v[i]) for i in np.argsort(np.abs(v))[::-1][:6]}
        fig.savefig(C.FIGURES_DIR / fname, dpi=130, bbox_inches="tight"); plt.close(fig)
        return {"status": "ran", "explainer": kind, "scale": scale, "top_contributions": out}
    except Exception as e:  # noqa: BLE001
        return {"status": f"failed: {type(e).__name__}: {e}"}
