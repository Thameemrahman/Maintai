"""Metrics, threshold selection, bootstrap CIs, cost scenarios, error analysis and plots."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.calibration import calibration_curve

from . import config as C


def get_scores(model, X) -> np.ndarray:
    """Positive-class probability if available, else raw decision score (ranking only)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def _div(a, b):
    return float(a / b) if b else 0.0


def metrics_at(y, s, thr: float, beta: float = C.THRESHOLD_BETA) -> dict:
    """All headline metrics. Positive class = failure (1). Prediction rule: score >= thr."""
    y = np.asarray(y); s = np.asarray(s)
    pred = (s >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    prec, rec = _div(tp, tp + fp), _div(tp, tp + fn)
    spec = _div(tn, tn + fp)
    fb = _div((1 + beta**2) * prec * rec, beta**2 * prec + rec)
    out = {
        "n": int(len(y)), "positives": int(y.sum()), "threshold": float(thr),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "precision": prec, "recall": rec, "specificity": spec,
        "f1": _div(2 * prec * rec, prec + rec), f"f{beta:g}": fb,
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "accuracy_(not_primary)": _div(tp + tn, len(y)),
        "average_precision": average_precision_score(y, s),
        "roc_auc": roc_auc_score(y, s),
        "prevalence": float(y.mean()),
    }
    return out


def select_threshold(y, s, beta: float = C.THRESHOLD_BETA) -> tuple[float, pd.DataFrame]:
    """Pick the threshold maximising F-beta using ONLY the supplied (validation) data.

    Candidates = distinct scores. Ties -> larger threshold (fewer alarms). Returns (thr, table).
    """
    y = np.asarray(y); s = np.asarray(s)
    cands = np.unique(s)
    if len(cands) > 400:  # keep the table readable; resolution stays far finer than needed
        cands = np.unique(np.quantile(s, np.linspace(0, 1, 400)))
    rows = [metrics_at(y, s, t, beta) for t in cands]
    tbl = pd.DataFrame(rows)[["threshold", "precision", "recall", "f1", f"f{beta:g}", "fp", "fn", "tp"]]
    best = tbl[f"f{beta:g}"].max()
    thr = float(tbl.loc[tbl[f"f{beta:g}"] >= best - 1e-12, "threshold"].max())
    return thr, tbl


def bootstrap_ci(y, s, thr, n_boot: int = 1000, seed: int = C.RANDOM_SEED, alpha: float = 0.05) -> dict:
    """Percentile bootstrap CIs for headline metrics (resampling test rows; frozen threshold)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y); s = np.asarray(s); n = len(y)
    keys = ["precision", "recall", "f1", "average_precision", "roc_auc", "balanced_accuracy"]
    acc = {k: [] for k in keys}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if y[i].sum() == 0 or y[i].sum() == n:
            continue
        m = metrics_at(y[i], s[i], thr)
        for k in keys:
            acc[k].append(m[k])
    return {k: [float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))] for k, v in acc.items()}


def cost_scenarios(m: dict, ratios=C.ILLUSTRATIVE_COST_RATIOS) -> pd.DataFrame:
    """ILLUSTRATIVE relative costs: FP cost = 1 unit, FN cost = r units. Not real industrial costs."""
    n, pos = m["n"], m["positives"]
    rows = []
    for r in ratios:
        rows.append({
            "FN:FP cost ratio (illustrative)": r,
            "model_cost": m["fp"] + r * m["fn"],
            "never_flag_cost": r * pos,
            "flag_all_cost": n - pos,
        })
    return pd.DataFrame(rows)


def calibration_table(y, p, n_bins: int = 5) -> pd.DataFrame:
    frac, mean_p = calibration_curve(y, p, n_bins=n_bins, strategy="quantile")
    return pd.DataFrame({"mean_predicted": mean_p, "observed_failure_rate": frac})


def calibration_summary(y, p) -> dict:
    return {"brier": float(brier_score_loss(y, p)),
            "brier_of_constant_prevalence_forecast": float(brier_score_loss(y, np.full(len(y), np.mean(y))))}


def error_analysis(df_part: pd.DataFrame, s, thr: float) -> tuple[pd.DataFrame, dict]:
    """Per-row outcome table + failure-mode breakdown. Failure-mode columns used POST-HOC only."""
    d = df_part.reset_index(drop=True).copy()
    d["score"] = np.asarray(s)
    d["predicted"] = (d["score"] >= thr).astype(int)
    d["outcome"] = np.select(
        [(d[C.TARGET] == 1) & (d.predicted == 1), (d[C.TARGET] == 0) & (d.predicted == 1),
         (d[C.TARGET] == 1) & (d.predicted == 0)], ["TP", "FP", "FN"], "TN")
    pos = d[d[C.TARGET] == 1].copy()
    pos["no_mode_flag"] = (pos[C.FAILURE_MODES].sum(axis=1) == 0).astype(int)
    summ = {"recall_by_failure_mode (post-hoc; modes may overlap)": {}}
    for m in C.FAILURE_MODES + ["no_mode_flag"]:
        sub = pos[pos[m] == 1]
        summ["recall_by_failure_mode (post-hoc; modes may overlap)"][m] = {
            "n_failures": int(len(sub)), "detected": int((sub.predicted == 1).sum()),
            "recall": _div((sub.predicted == 1).sum(), len(sub))}
    fn_rows, fp_rows = d[d.outcome == "FN"], d[d.outcome == "FP"]
    cols = C.NUMERIC_FEATURES
    summ["feature_medians"] = {o: d.loc[d.outcome == o, cols].median().round(2).to_dict() for o in ["TP", "FP", "FN", "TN"] if (d.outcome == o).any()}
    summ["fn_mode_mix"] = {m: int(fn_rows[m].sum()) for m in C.FAILURE_MODES}
    summ["fn_without_any_mode_flag"] = int((fn_rows[C.FAILURE_MODES].sum(axis=1) == 0).sum())
    summ["fp_by_type"] = fp_rows["Type"].value_counts().to_dict()
    return d, summ


# ------------------------------- plots ---------------------------------
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_pr_roc(curves: dict, fname: str):
    """curves: label -> (y, s). Draws PR (with prevalence line) and ROC."""
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for lab, (y, s) in curves.items():
        p, r, _ = precision_recall_curve(y, s)
        ax[0].plot(r, p, label=f"{lab} (AP={average_precision_score(y, s):.3f})")
        fpr, tpr, _ = roc_curve(y, s)
        ax[1].plot(fpr, tpr, label=f"{lab} (AUC={roc_auc_score(y, s):.3f})")
    prev = float(np.mean(list(curves.values())[0][0]))
    ax[0].axhline(prev, ls="--", c="grey", label=f"prevalence = {prev:.3f}")
    ax[0].set(xlabel="Recall (failure)", ylabel="Precision (failure)", title="Precision-Recall (positive = failure)")
    ax[1].plot([0, 1], [0, 1], ls="--", c="grey"); ax[1].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    for a in ax: a.legend(fontsize=8); a.grid(alpha=.3)
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIGURES_DIR / fname, dpi=130, bbox_inches="tight"); plt.close(fig)


def plot_confusion(m: dict, title: str, fname: str):
    plt = _plt()
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14, color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Pred: OK", "Pred: failure"]); ax.set_yticks([0, 1], ["Actual: OK", "Actual: failure"])
    ax.set_title(f"{title}\nthreshold={m['threshold']:.4f}", fontsize=9)
    fig.savefig(C.FIGURES_DIR / fname, dpi=130, bbox_inches="tight"); plt.close(fig)


def plot_threshold_sweep(tbl: pd.DataFrame, thr: float, fname: str, beta: float = C.THRESHOLD_BETA):
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(tbl.threshold, tbl.precision, label="precision"); ax[0].plot(tbl.threshold, tbl.recall, label="recall")
    ax[0].plot(tbl.threshold, tbl[f"f{beta:g}"], label=f"F{beta:g}"); ax[0].axvline(thr, c="k", ls="--", label="chosen")
    ax[0].set(xlabel="threshold (validation)", title="Metrics vs threshold"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax[1].plot(tbl.threshold, tbl.fp, label="false positives"); ax[1].plot(tbl.threshold, tbl.fn, label="false negatives")
    ax[1].axvline(thr, c="k", ls="--"); ax[1].set(xlabel="threshold (validation)", title="Error counts vs threshold"); ax[1].legend(); ax[1].grid(alpha=.3)
    fig.savefig(C.FIGURES_DIR / fname, dpi=130, bbox_inches="tight"); plt.close(fig)


def plot_calibration(y, p, fname: str):
    plt = _plt()
    frac, mp = calibration_curve(y, p, n_bins=5, strategy="quantile")
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.plot(mp, frac, "o-", label="model"); ax.plot([0, 1], [0, 1], "--", c="grey", label="perfect")
    ax.set(xlabel="mean predicted score", ylabel="observed failure rate", title="Calibration (quantile bins)"); ax.legend(); ax.grid(alpha=.3)
    fig.savefig(C.FIGURES_DIR / fname, dpi=130, bbox_inches="tight"); plt.close(fig)
