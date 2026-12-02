"""FINAL evaluation. Loads the FROZEN model + threshold, evaluates the untouched test set ONCE,
then runs explainability, error analysis and clearly-labelled sensitivity analyses.
No model/threshold decision is made here.
"""
import hashlib, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from sklearn.base import clone
from maintai import config as C
from maintai.artifacts import load_artifact
from maintai.benchmark import rule_reference_scores
from maintai.data import load_raw, validate_schema
from maintai.evaluate import (bootstrap_ci, calibration_summary, calibration_table, cost_scenarios, error_analysis, get_scores,
                              metrics_at, plot_calibration, plot_confusion, plot_pr_roc)
from maintai.explain import impurity_importance, permutation_raw, permutation_transformed, plot_permutation, shap_global, shap_local
from maintai.split import chronological_split, get_xy, load_splits, make_splits

def log(*a): print(*a, flush=True)
R = C.RESULTS_DIR; R.mkdir(parents=True, exist_ok=True)
df = load_raw(); validate_schema(df); sp = load_splits(df)
pipe, meta = load_artifact()
thr = float(meta["threshold"])
sha = hashlib.sha256(C.MODEL_PATH.read_bytes()).hexdigest()
log(f"model={meta['model_name']} feature_set={meta['feature_set']} FROZEN threshold={thr:.4f} model_sha256={sha[:16]}...")
Xva, yva = get_xy(df, sp["validation"]); Xte, yte = get_xy(df, sp["test"]); Xtr, ytr = get_xy(df, sp["train"])
out = {"model": meta["model_name"], "frozen_threshold": thr, "model_sha256": sha}

# ---------------- 1. FINAL TEST (once) ----------------
ste = get_scores(pipe, Xte)
mt = metrics_at(yte, ste, thr); ci = bootstrap_ci(yte, ste, thr)
out["test_metrics"] = mt; out["test_bootstrap_ci95"] = ci
out["test_calibration"] = calibration_summary(yte, ste)
cost_scenarios(mt).to_csv(R / "illustrative_cost_scenarios_test.csv", index=False)
calibration_table(yte, ste).to_csv(R / "calibration_test.csv", index=False)
log("TEST:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in mt.items()})
log("95% bootstrap CI:", {k: [round(x, 3) for x in v] for k, v in ci.items()})
# reference baselines on test (informational; no decisions)
dummy_s = np.full(len(yte), ytr.mean()); rule_s = rule_reference_scores(Xte)
out["test_reference_dummy"] = metrics_at(yte, dummy_s, 0.5); out["test_reference_rules(not_learned)"] = metrics_at(yte, rule_s, 0.5)
plot_pr_roc({meta["model_name"]: (yte, ste), "documented-rule reference (not learned)": (yte, rule_s)}, "12_pr_roc_test.png")
plot_confusion(mt, f"TEST confusion matrix — {meta['model_name']}", "13_confusion_test.png")
plot_calibration(yte, ste, "14_calibration_test.png")

# ---------------- 2. ERROR ANALYSIS (post-hoc) ----------------
part = df.iloc[sp["test"]]
tab, summ = error_analysis(part, ste, thr)
tab.to_csv(R / "test_predictions_with_outcomes.csv", index=False)
tab[tab.outcome.isin(["FN", "FP"])].sort_values(["outcome", "score"]).to_csv(R / "error_cases_test.csv", index=False)
out["error_analysis"] = summ
log("FN by mode:", summ["fn_mode_mix"], "| FN w/o any mode flag:", summ["fn_without_any_mode_flag"], "| FP by Type:", summ["fp_by_type"])

# ---------------- 3. EXPLAINABILITY (reference = validation data) ----------------
pr = permutation_raw(pipe, Xva, yva); pt = permutation_transformed(pipe, Xva, yva)
pr.to_csv(R / "permutation_raw_validation.csv", index=False); pt.to_csv(R / "permutation_transformed_validation.csv", index=False)
plot_permutation(pr, pt, "20_permutation_importance_validation.png")
imp = impurity_importance(pipe)
if imp is not None: imp.to_csv(R / "impurity_importance_train_fit.csv", index=False)
sg = shap_global(pipe, Xva, "21_shap_summary_validation.png")
if sg.get("status") == "ran": sg.pop("table").to_csv(R / "shap_mean_abs_validation.csv", index=False)
tp = tab[tab.outcome == "TP"].sort_values("score").index[-1] if (tab.outcome == "TP").any() else None
fn = tab[tab.outcome == "FN"].sort_values("score").index[0] if (tab.outcome == "FN").any() else None
fp = tab[tab.outcome == "FP"].sort_values("score").index[-1] if (tab.outcome == "FP").any() else None
cases = {f"{lab} (score={tab.loc[i,'score']:.3f}, thr={thr:.3f})": Xte.iloc[[i]] for lab, i in (("TP", tp), ("FP", fp), ("FN", fn)) if i is not None}
sl = shap_local(pipe, cases, Xva, "22_shap_local_test_cases.png")
out["explainability"] = {"permutation_raw_top": pr.head(6).round(4).to_dict("records"), "permutation_transformed_top": pt.head(8).round(4).to_dict("records"),
                         "shap_global": sg, "shap_local": sl, "reference_data": "validation (global) / selected test cases (local)"}
log("permutation (raw):", pr.head(4)[["feature", "ap_drop_mean"]].round(3).to_dict("records")); log("SHAP:", sg.get("status"), sl.get("status"))

# ---------------- 4. SENSITIVITY (labelled; NOT used for any decision) ----------------
t0 = time.time(); rows = []
for seed in range(10):
    s = make_splits(df, seed=1000 + seed)
    a, b = get_xy(df, s["train"]); c, d = get_xy(df, s["test"])
    m = clone(pipe).fit(a, b); sc = get_scores(m, c)
    mm = metrics_at(d, sc, thr)
    rows.append({"seed": 1000 + seed, "test_positives": mm["positives"], "ap": mm["average_precision"], "roc_auc": mm["roc_auc"],
                 "recall@frozen_thr": mm["recall"], "precision@frozen_thr": mm["precision"], "fp": mm["fp"], "fn": mm["fn"]})
seeds = pd.DataFrame(rows); seeds.to_csv(R / "sensitivity_random_split_seeds.csv", index=False)
out["sensitivity_random_split_10_seeds"] = {c: {"mean": float(seeds[c].mean()), "std": float(seeds[c].std())} for c in ["ap", "roc_auc", "recall@frozen_thr", "precision@frozen_thr"]}
ch = chronological_split(df); a, b = get_xy(df, ch["train"]); idx = np.concatenate([ch["validation"], ch["test"]]); c, d = get_xy(df, idx)
mc = clone(pipe).fit(a, b); sc = get_scores(mc, c); mch = metrics_at(d, sc, thr)
sub = df.iloc[idx]; _, summ_ch = error_analysis(sub, sc, thr)
out["sensitivity_chronological_split"] = {"description": "train = first 70% rows in UDI order; evaluated on last 30% (frozen threshold)", "metrics": mch,
                                           "hdf_failures_in_eval_block": int(sub.HDF.sum()), "recall_by_mode": summ_ch["recall_by_failure_mode (post-hoc; modes may overlap)"]}
log("seed sensitivity:", out["sensitivity_random_split_10_seeds"])
log("chronological:", {k: round(mch[k], 3) for k in ("average_precision", "roc_auc", "recall", "precision")}, "HDF in eval block:", int(sub.HDF.sum()), f"({time.time()-t0:.0f}s)")

json.dump(out, open(R / "final_test_results.json", "w"), indent=2, default=float)
meta["test_metrics"] = mt; meta["test_bootstrap_ci95"] = ci
Path(C.METADATA_PATH).write_text(json.dumps(meta, indent=2, default=float))
log("saved reports/results/final_test_results.json; metadata updated with test metrics (model file unchanged)")
