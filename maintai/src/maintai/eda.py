"""EDA figures. All plots are generated from the raw data; saved under reports/figures/."""
from __future__ import annotations

import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config as C  # noqa: E402

NUM = C.NUMERIC_FEATURES
SHORT = {c: c.split(" [")[0] for c in NUM}
CLR = {0: "#4C72B0", 1: "#C44E52"}


def _save(fig, name):
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    p = C.FIGURES_DIR / name
    fig.savefig(p, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return p


def fig_class_balance(df):
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    vc = df[C.TARGET].value_counts().sort_index()
    ax[0].bar(["No failure (0)", "Failure (1)"], vc.values, color=[CLR[0], CLR[1]])
    for i, v in enumerate(vc.values):
        ax[0].text(i, v, f"{v}\n({100*v/len(df):.2f}%)", ha="center", va="bottom")
    ax[0].set_title("Target class balance"); ax[0].set_ylim(0, vc.max() * 1.15)
    m = df[C.FAILURE_MODES].sum().sort_values(ascending=False)
    ax[1].bar(m.index, m.values, color="#8172B2")
    for i, v in enumerate(m.values):
        ax[1].text(i, v, str(v), ha="center", va="bottom")
    ax[1].set_title("Failure-mode flag counts (post-hoc analysis only; modes can co-occur)")
    ax[1].title.set_fontsize(9)
    return _save(fig, "01_class_balance.png")


def fig_distributions(df):
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, c in zip(axes.ravel(), NUM):
        for k in (0, 1):
            ax.hist(df.loc[df[C.TARGET] == k, c], bins=40, density=True, alpha=0.55,
                    color=CLR[k], label=("failure" if k else "no failure"))
        ax.set_title(SHORT[c]); ax.set_xlabel(c)
    ax = axes.ravel()[-1]
    ax.axis("off")
    ax.legend(*axes.ravel()[0].get_legend_handles_labels(), loc="center", fontsize=12)
    fig.suptitle("Feature distributions by class (density-normalised)")
    return _save(fig, "02_distributions_by_class.png")


def fig_boxplots(df):
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.8))
    for ax, c in zip(axes, NUM):
        data = [df.loc[df[C.TARGET] == k, c] for k in (0, 1)]
        ax.boxplot(data, tick_labels=["ok", "fail"], showfliers=True, flierprops=dict(markersize=2))
        ax.set_title(SHORT[c])
    fig.suptitle("Boxplots by class (outliers kept: they are informative, see audit)")
    return _save(fig, "03_boxplots_by_class.png")


def fig_failure_rates(df):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    g = df.groupby("Type")[C.TARGET].agg(["mean", "sum", "count"]).loc[["L", "M", "H"]]
    axes[0].bar(g.index, g["mean"] * 100, color="#55A868")
    for i, (m, s, n) in enumerate(zip(g["mean"], g["sum"], g["count"])):
        axes[0].text(i, m * 100, f"{m*100:.2f}%\n({s}/{n})", ha="center", va="bottom", fontsize=8)
    axes[0].set_title("Failure rate by product Type"); axes[0].set_ylabel("%")
    for ax, c, q in ((axes[1], "Tool wear [min]", 10), (axes[2], "Torque [Nm]", 10)):
        b = pd.cut(df[c], bins=q)
        r = df.groupby(b, observed=True)[C.TARGET].mean() * 100
        ax.bar(range(len(r)), r.values, color="#CCB974")
        ax.set_xticks(range(len(r)))
        ax.set_xticklabels([f"{i.left:.0f}-{i.right:.0f}" for i in r.index], rotation=60, fontsize=7)
        ax.set_title(f"Failure rate by {SHORT[c]} bin (equal-width)"); ax.set_ylabel("%")
    return _save(fig, "04_failure_rates.png")


def fig_correlation(df):
    cols = NUM + [C.TARGET]
    cm = df[cols].corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="coolwarm", vmin=-1, vmax=1)
    labs = [SHORT.get(c, c) for c in cols]
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(labs, rotation=45, ha="right")
    ax.set_yticks(range(len(cols))); ax.set_yticklabels(labs)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{cm.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, shrink=0.8); ax.set_title("Pearson correlation (features + target)")
    return _save(fig, "05_correlation.png")


def fig_physical_structure(df):
    """Scatter plots showing the physics-driven failure regions (HDF/PWF/OSF)."""
    y = df[C.TARGET] == 1
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    ax = axes[0]
    ax.scatter(df.loc[~y, "Rotational speed [rpm]"], df.loc[~y, "Torque [Nm]"], s=3, c=CLR[0], alpha=.3, label="no failure")
    ax.scatter(df.loc[y, "Rotational speed [rpm]"], df.loc[y, "Torque [Nm]"], s=8, c=CLR[1], alpha=.8, label="failure")
    ax.set_xlabel("rpm"); ax.set_ylabel("Torque [Nm]"); ax.set_title("Torque vs speed"); ax.legend()
    ax = axes[1]
    td = df["Process temperature [K]"] - df["Air temperature [K]"]
    ax.scatter(df.loc[~y, "Rotational speed [rpm]"], td[~y], s=3, c=CLR[0], alpha=.3)
    ax.scatter(df.loc[y, "Rotational speed [rpm]"], td[y], s=8, c=CLR[1], alpha=.8)
    ax.axhline(8.6, ls="--", c="k", lw=1); ax.axvline(1380, ls="--", c="k", lw=1)
    ax.set_xlabel("rpm"); ax.set_ylabel("Process - Air temp [K]"); ax.set_title("HDF region: dT<8.6 K and rpm<1380")
    ax = axes[2]
    ax.scatter(df.loc[~y, "Tool wear [min]"], df.loc[~y, "Torque [Nm]"], s=3, c=CLR[0], alpha=.3)
    ax.scatter(df.loc[y, "Tool wear [min]"], df.loc[y, "Torque [Nm]"], s=8, c=CLR[1], alpha=.8)
    ax.set_xlabel("Tool wear [min]"); ax.set_ylabel("Torque [Nm]"); ax.set_title("Overstrain / tool-wear region")
    return _save(fig, "06_physical_structure.png")


def fig_sequence(df, window=(0, 1500)):
    """Row-order structure: air temperature & tool wear are strongly autocorrelated in UDI order."""
    d = df.sort_values("UDI")
    lo, hi = window
    w = d.iloc[lo:hi]
    fig, axes = plt.subplots(3, 1, figsize=(13, 7.5), sharex=True)
    for ax, c in zip(axes, ["Air temperature [K]", "Tool wear [min]", "Torque [Nm]"]):
        ax.plot(w["UDI"], w[c], lw=.7, c="#4C72B0")
        f = w[w[C.TARGET] == 1]
        ax.scatter(f["UDI"], f[c], s=14, c="#C44E52", zorder=3)
        ax.set_ylabel(SHORT[c])
    axes[0].set_title(f"Feature sequence in UDI order, rows {lo+1}-{hi} (red = failure)")
    axes[-1].set_xlabel("UDI")
    return _save(fig, "07_sequence_structure.png")


def block_failure_table(df, n_blocks=10) -> pd.DataFrame:
    d = df.sort_values("UDI").reset_index(drop=True)
    d["block"] = np.floor(np.arange(len(d)) / (len(d) / n_blocks)).astype(int) + 1
    t = d.groupby("block").agg(rows=(C.TARGET, "size"), failures=(C.TARGET, "sum"),
                               air_temp_mean=("Air temperature [K]", "mean"),
                               tool_wear_mean=("Tool wear [min]", "mean"))
    t["failure_rate_pct"] = (100 * t["failures"] / t["rows"]).round(2)
    return t.round(2)


def make_all(df):
    return [f(df) for f in (fig_class_balance, fig_distributions, fig_boxplots,
                            fig_failure_rates, fig_correlation, fig_physical_structure, fig_sequence)]
