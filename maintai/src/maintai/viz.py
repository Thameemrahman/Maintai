"""Matplotlib figures for the Streamlit app (pure functions; no model logic)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config as C  # noqa: E402

GREEN, AMBER, RED, BLUE = "#2E8B57", "#E0A400", "#C44E52", "#4C72B0"


def gauge_fig(p: float, thr: float, band_factor: float):
    """Log-scale risk bar with Low / Elevated / High zones and the machine's score marked."""
    fig, ax = plt.subplots(figsize=(8, 1.7))
    lo, hi = 1e-4, 1.0
    ax.axvspan(lo, band_factor * thr, color=GREEN, alpha=.25); ax.axvspan(band_factor * thr, thr, color=AMBER, alpha=.3); ax.axvspan(thr, hi, color=RED, alpha=.25)
    ax.axvline(thr, color="k", ls="--", lw=1)
    ax.plot([min(max(p, lo * 1.3), 0.93)], [0.5], marker="v", color="k", ms=14, clip_on=False)
    ax.set_xscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(0, 1); ax.set_yticks([])
    ax.text(np.sqrt(lo * band_factor * thr), 0.12, "Low", ha="center", fontsize=9)
    ax.text(np.sqrt(band_factor * thr * thr), 0.12, "Elevated", ha="center", fontsize=9)
    ax.text(np.sqrt(thr * hi), 0.12, "High (flag)", ha="center", fontsize=9)
    ax.set_xlabel("failure score (log scale)  |  dashed line = decision threshold"); ax.set_title(f"This machine: score {p:.4f}", fontsize=10)
    fig.tight_layout(); return fig


def whatif_fig(predictor, record: dict, feature: str, n: int = 60):
    """Sweep ONE numeric input across its training range (others fixed); plot predicted failure score."""
    lo, hi = predictor.ranges[feature]
    xs = np.linspace(lo, hi, n)
    rows = [{**record, feature: float(x)} for x in xs]
    ys = predictor.predict_frame(rows)["failure_probability"].to_numpy()
    cur = predictor.predict_one(record)["failure_probability"]
    fig, ax = plt.subplots(figsize=(7, 3.3))
    ax.plot(xs, ys, color=BLUE, lw=2); ax.axhline(predictor.threshold, color="k", ls="--", lw=1, label=f"threshold {predictor.threshold:.3f}")
    ax.axvline(record[feature], color=RED, ls=":", label="current value"); ax.plot([record[feature]], [cur], "o", color=RED)
    ax.fill_between(xs, 0, ys, where=ys >= predictor.threshold, color=RED, alpha=.15)
    ax.set(xlabel=feature, ylabel="failure score", title=f"What-if: change only '{feature}'", ylim=(0, 1.02)); ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); return fig


PAIRS = {
    "Torque vs rotational speed": ("Rotational speed [rpm]", "Torque [Nm]"),
    "Torque vs tool wear": ("Tool wear [min]", "Torque [Nm]"),
    "Temperature gap vs rotational speed": ("Rotational speed [rpm]", "temp_diff_K"),
}


def position_fig(df: pd.DataFrame, record: dict, pair: str):
    """Where this machine sits among the 10,000 historical machines (failures in red)."""
    d = df.copy(); d["temp_diff_K"] = d["Process temperature [K]"] - d["Air temperature [K]"]
    xk, yk = PAIRS[pair]
    ok, bad = d[d[C.TARGET] == 0], d[d[C.TARGET] == 1]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.scatter(ok[xk], ok[yk], s=3, c=BLUE, alpha=.25, label="no failure"); ax.scatter(bad[xk], bad[yk], s=10, c=RED, alpha=.8, label="failure")
    rec = dict(record); rec["temp_diff_K"] = rec["Process temperature [K]"] - rec["Air temperature [K]"]
    ax.scatter([rec[xk]], [rec[yk]], s=220, marker="*", c="gold", edgecolors="k", zorder=5, label="this machine")
    ax.set(xlabel=xk, ylabel=yk, title=f"{pair} (historical data)"); ax.legend(fontsize=8); ax.grid(alpha=.3)
    fig.tight_layout(); return fig


def confusion_fig(m: dict):
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    ax.imshow([[1, 0], [0, 1]], cmap="RdYlGn", alpha=.35, vmin=-.4, vmax=1.4)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=20, fontweight="bold")
    ax.set_xticks([0, 1], ["Model: OK", "Model: failure"]); ax.set_yticks([0, 1], ["Actually OK", "Actually failed"])
    ax.set_title("Test-set confusion matrix", fontsize=10); fig.tight_layout(); return fig


def model_bars_fig(vc: pd.DataFrame):
    names = {"dummy_prior": "Dummy", "logistic_regression": "Logistic Reg.", "random_forest": "Random Forest", "hist_gradient_boosting": "Hist. GB",
             "svm_rbf": "SVM (RBF)", "REFERENCE_documented_rules(not learned)": "Hard-coded rules"}
    d = vc.copy(); d["label"] = d["model"].map(names).fillna(d["model"]); d = d.sort_values("val_ap")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh(d["label"], d["val_ap"], color=[GREEN if "Forest" in l else ("#B0B0B0" if "rules" in l or l == "Dummy" else BLUE) for l in d["label"]])
    for y, v in enumerate(d["val_ap"]): ax.text(v + .01, y, f"{v:.3f}", va="center", fontsize=9)
    ax.set(xlim=(0, 1.08), xlabel="validation Average Precision (higher = better)", title="Model comparison (validation data)"); ax.grid(axis="x", alpha=.3)
    fig.tight_layout(); return fig
