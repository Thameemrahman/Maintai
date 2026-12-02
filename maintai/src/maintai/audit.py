"""Data audit for AI4I 2020: quality, consistency with official documentation, leakage, split suitability.

Every number in the report is computed from the current file. Nothing is hard-coded except the
*documented* reference values (from the UCI page) used for comparison, which are labelled as such.
"""
from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C

# Values stated on the official UCI page / paper (used only as comparison targets).
DOCUMENTED = {
    "n_rows": 10_000,
    "HDF_count": 115,
    "PWF_count": 95,
    "OSF_count": 98,
    "RNF_rate_pct": 0.1,
    "HDF_rule": "air-process temperature difference < 8.6 K AND rotational speed < 1380 rpm",
    "PWF_rule": "power = torque * rad/s outside [3500, 9000] W",
    "OSF_rule": "tool wear * torque > 11000 (L) / 12000 (M) / 13000 (H) minNm",
    "TWF_note": "tool replaced 69 times and fails 51 times between 200-240 min of tool wear",
    "type_split_stated": {"L": 50, "M": 30, "H": 20},
}
OSF_LIMITS = {"L": 11_000, "M": 12_000, "H": 13_000}


def _py(o: Any) -> Any:
    """Make numpy/pandas scalars JSON-serializable."""
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if math.isnan(float(o)) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, dict):
        return {str(k): _py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_py(v) for v in o]
    return o


def audit_dataset(df: pd.DataFrame) -> dict:
    n = len(df)
    y = df[C.TARGET]
    res: dict[str, Any] = {"n_rows": n, "n_cols": df.shape[1]}

    # ---- schema ----
    res["dtypes"] = {c: str(t) for c, t in df.dtypes.items()}
    res["unique_counts"] = {c: int(df[c].nunique()) for c in df.columns}

    # ---- quality ----
    res["missing_total"] = int(df.isna().sum().sum())
    res["exact_duplicate_rows"] = int(df.duplicated().sum())
    res["duplicate_UDI"] = int(df["UDI"].duplicated().sum())
    res["duplicate_Product_ID"] = int(df["Product ID"].duplicated().sum())
    res["udi_is_1_to_n_sequential"] = bool((df["UDI"].to_numpy() == np.arange(1, n + 1)).all())
    res["constant_columns"] = [c for c in df.columns if df[c].nunique() <= 1]
    res["product_id_prefix_matches_type"] = bool((df["Product ID"].str[0] == df["Type"]).all())
    res["type_counts"] = df["Type"].value_counts().to_dict()
    res["type_pct"] = (df["Type"].value_counts(normalize=True) * 100).round(2).to_dict()
    res["numeric_summary"] = df[C.NUMERIC_FEATURES].describe().T.round(3).to_dict(orient="index")
    res["negative_values"] = {c: int((df[c] < 0).sum()) for c in C.NUMERIC_FEATURES}
    res["tool_wear_zero_rows"] = int((df["Tool wear [min]"] == 0).sum())
    # rpm / torque are float-valued physical measurements; check integer-ness of rpm and wear
    res["rpm_all_integer"] = bool((df["Rotational speed [rpm]"] % 1 == 0).all())

    # ---- target ----
    pos = int(y.sum())
    res["target"] = {
        "positive_class": f"{C.TARGET} == 1 (failure)",
        "n_failure": pos,
        "n_no_failure": n - pos,
        "prevalence_pct": round(100 * pos / n, 3),
        "imbalance_ratio_neg_to_pos": round((n - pos) / pos, 2),
        "majority_baseline_accuracy_pct": round(100 * (n - pos) / n, 3),
    }
    prev_by_type = df.groupby("Type")[C.TARGET].agg(["sum", "count", "mean"])
    prev_by_type["mean"] = (prev_by_type["mean"] * 100).round(3)
    res["failure_by_type"] = prev_by_type.rename(columns={"sum": "failures", "count": "n", "mean": "rate_pct"}).to_dict(orient="index")
    ct = pd.crosstab(df["Type"], y)
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    res["type_vs_failure_chi2"] = {"chi2": chi2, "dof": dof, "p_value": p}

    # ---- failure-mode flags vs documentation and target consistency ----
    modes = df[C.FAILURE_MODES]
    mode_counts = modes.sum().to_dict()
    any_mode = (modes.sum(axis=1) > 0).astype(int)
    res["failure_mode_counts"] = mode_counts
    res["failure_mode_documented_comparison"] = {
        "HDF": {"observed": mode_counts["HDF"], "documented": DOCUMENTED["HDF_count"]},
        "PWF": {"observed": mode_counts["PWF"], "documented": DOCUMENTED["PWF_count"]},
        "OSF": {"observed": mode_counts["OSF"], "documented": DOCUMENTED["OSF_count"]},
        "RNF_rate_pct": {"observed": round(100 * mode_counts["RNF"] / n, 3), "documented": DOCUMENTED["RNF_rate_pct"]},
        "TWF": {"observed": mode_counts["TWF"], "documented_note": DOCUMENTED["TWF_note"]},
    }
    res["rows_with_multiple_modes"] = int((modes.sum(axis=1) > 1).sum())
    res["label_consistency"] = {
        "failure_1_but_no_mode_flag": int(((y == 1) & (any_mode == 0)).sum()),
        "failure_0_but_some_mode_flag": int(((y == 0) & (any_mode == 1)).sum()),
        "failure_0_with_RNF_flag": int(((y == 0) & (df["RNF"] == 1)).sum()),
        "failure_1_with_RNF_flag": int(((y == 1) & (df["RNF"] == 1)).sum()),
        "rows_where_target_equals_any_mode": int((y == any_mode).sum()),
    }

    # ---- physical-rule concordance (documented generating rules vs. flags) ----
    temp_diff = df["Process temperature [K]"] - df["Air temperature [K]"]
    power_w = df["Torque [Nm]"] * df["Rotational speed [rpm]"] * 2 * math.pi / 60
    strain = df["Tool wear [min]"] * df["Torque [Nm]"]
    limit = df["Type"].map(OSF_LIMITS)
    rule = {
        "HDF": ((temp_diff < 8.6) & (df["Rotational speed [rpm]"] < 1380)).astype(int),
        "PWF": ((power_w < 3500) | (power_w > 9000)).astype(int),
        "OSF": (strain > limit).astype(int),
    }
    res["rule_concordance"] = {}
    for m, r in rule.items():
        f = df[m]
        res["rule_concordance"][m] = {
            "rule": DOCUMENTED[f"{m}_rule"],
            "rule_true": int(r.sum()),
            "flag_true": int(f.sum()),
            "both": int(((r == 1) & (f == 1)).sum()),
            "rule_only": int(((r == 1) & (f == 0)).sum()),
            "flag_only": int(((r == 0) & (f == 1)).sum()),
        }
    tw = df.loc[df["TWF"] == 1, "Tool wear [min]"]
    res["TWF_tool_wear_range"] = {"min": tw.min(), "max": tw.max(), "n": int(len(tw))}
    res["max_tool_wear"] = int(df["Tool wear [min]"].max())
    res["rows_tool_wear_ge_200"] = int((df["Tool wear [min]"] >= 200).sum())
    res["failure_rate_tool_wear_ge_200_pct"] = round(100 * y[df["Tool wear [min]"] >= 200].mean(), 2)
    # How well do the deterministic rules alone recover the target? (descriptive; NOT a model)
    rule_any = ((rule["HDF"] + rule["PWF"] + rule["OSF"]) > 0).astype(int)
    res["rules_hdf_pwf_osf_vs_target"] = {
        "target_pos": pos,
        "rule_pos": int(rule_any.sum()),
        "target_pos_covered_by_rules": int(((y == 1) & (rule_any == 1)).sum()),
        "target_pos_not_covered": int(((y == 1) & (rule_any == 0)).sum()),
        "rule_pos_but_target_neg": int(((y == 0) & (rule_any == 1)).sum()),
    }

    # ---- outliers (investigated, NOT removed) ----
    outl = {}
    for c in C.NUMERIC_FEATURES:
        q1, q3 = df[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        mask = (df[c] < lo) | (df[c] > hi)
        outl[c] = {
            "iqr_low": round(lo, 3), "iqr_high": round(hi, 3),
            "n_outliers": int(mask.sum()), "pct": round(100 * mask.mean(), 3),
            "failure_rate_in_outliers_pct": round(100 * y[mask].mean(), 2) if mask.any() else None,
            "skew": round(float(stats.skew(df[c])), 3),
        }
    res["outliers_iqr"] = outl

    # ---- univariate association with target ----
    assoc = {}
    for c in C.NUMERIC_FEATURES:
        a, b = df.loc[y == 1, c], df.loc[y == 0, c]
        u = stats.mannwhitneyu(a, b)
        assoc[c] = {"median_fail": float(a.median()), "median_ok": float(b.median()),
                    "mannwhitney_p": float(u.pvalue)}
    res["univariate_association"] = assoc
    corr = df[C.NUMERIC_FEATURES].corr()
    res["feature_corr_max_offdiag"] = {
        "pair": None, "abs_corr": 0.0}
    mx = 0.0
    for i, a in enumerate(C.NUMERIC_FEATURES):
        for b in C.NUMERIC_FEATURES[i + 1:]:
            if abs(corr.loc[a, b]) > mx:
                mx = abs(corr.loc[a, b]); res["feature_corr_max_offdiag"] = {"pair": [a, b], "abs_corr": round(mx, 4), "corr": round(corr.loc[a, b], 4)}

    # ---- sampling / independence (split suitability) ----
    ordered = df.sort_values("UDI")
    res["lag1_autocorr_by_UDI"] = {c: round(float(ordered[c].autocorr(1)), 4) for c in C.NUMERIC_FEATURES}
    res["lag1_autocorr_failure"] = round(float(ordered[C.TARGET].autocorr(1)), 4)
    res["expected_positives_per_split"] = {
        k: round(pos * v, 1) for k, v in C.SPLIT_FRACTIONS.items()
    }

    # ---- leakage ----
    res["leakage"] = {
        "excluded_identifiers": C.ID_COLS,
        "excluded_post_outcome": [C.TARGET] + C.FAILURE_MODES,
        "approved_features": C.FEATURES,
        "failure_modes_perfectly_determine_target_in_pct": round(100 * (y == any_mode).mean(), 2),
    }
    return _py(res)


def render_markdown(r: dict, provenance: dict | None = None) -> str:
    L: list[str] = []
    a = L.append
    t = r["target"]
    a("# MaintAI — Data Audit Report (auto-generated)\n")
    a("_Every value below is computed from the current raw file by `scripts/run_audit.py`._\n")
    if provenance:
        a("## 1. Dataset identity")
        a(f"- Source used: **{provenance['source_used']}** (official: **{provenance['is_official_source']}**)")
        a(f"- URL: `{provenance['url']}`")
        a(f"- Retrieved (UTC): {provenance['retrieved_utc']}")
        a(f"- File: `{provenance['filename']}`, {provenance['size_bytes']:,} bytes, SHA-256 `{provenance['sha256']}`")
        a(f"- Shape: {r['n_rows']} rows x {r['n_cols']} columns; licence {provenance['license']}, DOI {provenance['doi']}\n")
    a("## 2. Schema and quality")
    a(f"- Missing values (total): **{r['missing_total']}**")
    a(f"- Exact duplicate rows: **{r['exact_duplicate_rows']}**; duplicate UDI: **{r['duplicate_UDI']}**; duplicate Product ID: **{r['duplicate_Product_ID']}**")
    a(f"- UDI is exactly 1..N in file order: **{r['udi_is_1_to_n_sequential']}**")
    a(f"- Constant columns: {r['constant_columns'] or 'none'}")
    a(f"- Product ID prefix always equals Type: **{r['product_id_prefix_matches_type']}**")
    a(f"- Type counts: {r['type_counts']} ({r['type_pct']} %) — official page states 50/30/20 for L/M/H")
    a(f"- Negative values per numeric feature: {r['negative_values']}")
    a(f"- Rows with tool wear = 0: {r['tool_wear_zero_rows']}\n")
    a("### Numeric summary")
    a("| feature | mean | std | min | 25% | 50% | 75% | max |\n|---|---|---|---|---|---|---|---|")
    for k, v in r["numeric_summary"].items():
        a(f"| {k} | {v['mean']} | {v['std']} | {v['min']} | {v['25%']} | {v['50%']} | {v['75%']} | {v['max']} |")
    a("\n## 3. Target and class imbalance")
    a(f"- Positive class: `{t['positive_class']}`")
    a(f"- Failures: **{t['n_failure']}** / {r['n_rows']} = **{t['prevalence_pct']} %**; imbalance ratio {t['imbalance_ratio_neg_to_pos']}:1")
    a(f"- Majority-class baseline accuracy: **{t['majority_baseline_accuracy_pct']} %** (with 0 % recall) — why accuracy alone is misleading")
    a(f"- Failure rate by Type: {r['failure_by_type']}")
    c = r["type_vs_failure_chi2"]
    a(f"- Chi-square Type vs failure: chi2={c['chi2']:.3f}, dof={c['dof']}, p={c['p_value']:.4g}")
    a(f"- Expected positives per split at {C.SPLIT_FRACTIONS}: {r['expected_positives_per_split']}\n")
    a("## 4. Failure-mode flags vs documentation")
    a(f"- Counts: {r['failure_mode_counts']}")
    for k, v in r["failure_mode_documented_comparison"].items():
        a(f"  - {k}: {v}")
    a(f"- Rows with more than one mode flag: {r['rows_with_multiple_modes']}")
    a(f"- Label consistency: {r['label_consistency']}\n")
    a("## 5. Documented generating rules vs flags (rule concordance)")
    for m, v in r["rule_concordance"].items():
        a(f"- **{m}** ({v['rule']}): rule_true={v['rule_true']}, flag_true={v['flag_true']}, both={v['both']}, rule_only={v['rule_only']}, flag_only={v['flag_only']}")
    a(f"- TWF tool-wear range: {r['TWF_tool_wear_range']}; rows with tool wear >= 200: {r['rows_tool_wear_ge_200']} (failure rate {r['failure_rate_tool_wear_ge_200_pct']} %)")
    a(f"- HDF/PWF/OSF rules alone vs target: {r['rules_hdf_pwf_osf_vs_target']}\n")
    a("## 6. Outliers (IQR rule; investigated, NOT removed)")
    a("| feature | IQR fence low | IQR fence high | n | % | failure rate in outliers % | skew |\n|---|---|---|---|---|---|---|")
    for k, v in r["outliers_iqr"].items():
        a(f"| {k} | {v['iqr_low']} | {v['iqr_high']} | {v['n_outliers']} | {v['pct']} | {v['failure_rate_in_outliers_pct']} | {v['skew']} |")
    a("\n## 7. Univariate association with failure")
    a("| feature | median (failure) | median (no failure) | Mann-Whitney p |\n|---|---|---|---|")
    for k, v in r["univariate_association"].items():
        a(f"| {k} | {v['median_fail']} | {v['median_ok']} | {v['mannwhitney_p']:.3g} |")
    a(f"\n- Strongest feature-feature |corr|: {r['feature_corr_max_offdiag']}\n")
    a("## 8. Independence / split suitability")
    a(f"- Lag-1 autocorrelation of each feature in UDI order: {r['lag1_autocorr_by_UDI']}")
    a(f"- Lag-1 autocorrelation of target: {r['lag1_autocorr_failure']}\n")
    a("## 9. Leakage register")
    for k, v in r["leakage"].items():
        a(f"- {k}: {v}")
    return "\n".join(L) + "\n"


def save_audit(r: dict, md: str) -> None:
    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (C.REPORTS_DIR / "data_audit.json").write_text(json.dumps(r, indent=2))
    (C.REPORTS_DIR / "data_audit.md").write_text(md, encoding="utf-8")
