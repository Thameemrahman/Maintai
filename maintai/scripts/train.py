"""Benchmark -> ablation -> tune -> select (validation) -> threshold (validation) -> save frozen model.

The TEST partition is never touched here.
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from sklearn.base import clone
from maintai import config as C
from maintai.artifacts import feature_ranges, save_artifact
from maintai.benchmark import ablation, choose_feature_set, model_zoo, rule_reference_scores, tune_model, cv_evaluate
from maintai.data import load_raw, validate_schema
from maintai.evaluate import (calibration_summary, calibration_table, get_scores, metrics_at, plot_calibration,
                              plot_pr_roc, plot_threshold_sweep, select_threshold)
from maintai.features import build_pipeline
from maintai.split import get_xy, load_splits

T0 = time.time()
def log(*a): print(*a, flush=True)

df = load_raw(); validate_schema(df)
sp = load_splits(df)
Xtr, ytr = get_xy(df, sp["train"]); Xva, yva = get_xy(df, sp["validation"])
log(f"train n={len(ytr)} pos={ytr.sum()} | validation n={len(yva)} pos={yva.sum()}  (test untouched)")
C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)

log("\n[1/5] Repeated-CV ablation (default hyperparameters): raw vs engineered features")
abl = ablation(Xtr, ytr, log)
abl.to_csv(C.RESULTS_DIR / "cv_ablation.csv", index=False)
fs = choose_feature_set(abl)
log(f"  -> feature set chosen by pre-declared rule (mean CV AP over learned models): {fs}")

log("\n[2/5] Bounded hyperparameter search (RandomizedSearchCV, scorer=average_precision, training data only)")
tuned, tune_rows = {}, []
for name in model_zoo():
    if name == "dummy_prior":
        continue
    rs, secs = tune_model(name, Xtr, ytr, fs, log)
    tuned[name] = rs
    tune_rows.append({"model": name, "best_cv_ap": rs.best_score_,
                      "best_params": json.dumps({k.replace("model__", ""): (float(v) if isinstance(v, (np.floating,)) else (int(v) if isinstance(v, np.integer) else v)) for k, v in rs.best_params_.items()}),
                      "n_iter": C.TUNE_ITER, "cv_folds": C.TUNE_CV_FOLDS, "search_seconds": secs})
pd.DataFrame(tune_rows).to_csv(C.RESULTS_DIR / "tuning_results.csv", index=False)

log("\n[3/5] Validation comparison (models + baselines)")
rows, val_scores = [], {}
dummy_pipe = build_pipeline(model_zoo()["dummy_prior"][0], "raw", False).fit(Xtr, ytr)
cands = {"dummy_prior": dummy_pipe, **{n: rs.best_estimator_ for n, rs in tuned.items()}}
for n, p in cands.items():
    s = get_scores(p, Xva); val_scores[n] = s
    thr, _ = select_threshold(yva, s) if n != "dummy_prior" else (0.5, None)
    m = metrics_at(yva, s, thr)
    cvap = next((r["best_cv_ap"] for r in tune_rows if r["model"] == n), np.nan)
    rows.append({"model": n, "cv_ap(train,tuned)": cvap, "val_ap": m["average_precision"], "val_roc_auc": m["roc_auc"],
                 "val_precision@own_thr": m["precision"], "val_recall@own_thr": m["recall"], "val_f1@own_thr": m["f1"],
                 "val_f2@own_thr": m["f2"], "val_balanced_acc@own_thr": m["balanced_accuracy"], "val_fp": m["fp"], "val_fn": m["fn"],
                 "own_threshold(val-optimised)": thr})
rs_ = rule_reference_scores(Xva); mr = metrics_at(yva, rs_, 0.5)
rows.append({"model": "REFERENCE_documented_rules(not learned)", "cv_ap(train,tuned)": np.nan, "val_ap": mr["average_precision"], "val_roc_auc": mr["roc_auc"],
             "val_precision@own_thr": mr["precision"], "val_recall@own_thr": mr["recall"], "val_f1@own_thr": mr["f1"], "val_f2@own_thr": mr["f2"],
             "val_balanced_acc@own_thr": mr["balanced_accuracy"], "val_fp": mr["fp"], "val_fn": mr["fn"], "own_threshold(val-optimised)": 0.5})
vc = pd.DataFrame(rows); vc.to_csv(C.RESULTS_DIR / "validation_comparison.csv", index=False)
log(vc.round(3).to_string(index=False))

log("\n[4/5] Selection (pre-declared): highest validation AP; models within "
    f"{C.SELECTION_AP_TOLERANCE} AP of the best are tie-broken by higher CV AP")
learned = vc[vc.model.isin(tuned)].copy()
best_ap = learned.val_ap.max()
tie = learned[learned.val_ap >= best_ap - C.SELECTION_AP_TOLERANCE]
chosen = tie.sort_values("cv_ap(train,tuned)", ascending=False).iloc[0]["model"]
log(f"  candidates within tolerance: {list(tie.model)} -> chosen: {chosen}")

final = tuned[chosen].best_estimator_
if not hasattr(final.named_steps["model"], "predict_proba"):  # e.g. SVM -> Platt scaling for usable probabilities
    log("  chosen model has no predict_proba -> wrapping in CalibratedClassifierCV(sigmoid, cv=5) fitted on TRAIN only")
    from sklearn.calibration import CalibratedClassifierCV
    final = clone(final); final.set_params(model=CalibratedClassifierCV(final.named_steps["model"], method="sigmoid", cv=5, ensemble=False)); final.fit(Xtr, ytr)
sv = get_scores(final, Xva)
thr, ttab = select_threshold(yva, sv)
mval = metrics_at(yva, sv, thr)
cal = calibration_summary(yva, sv)
ttab.to_csv(C.RESULTS_DIR / "threshold_table_validation.csv", index=False)
calibration_table(yva, sv).to_csv(C.RESULTS_DIR / "calibration_validation.csv", index=False)
plot_threshold_sweep(ttab, thr, "10_threshold_sweep_validation.png")
plot_calibration(yva, sv, "11_calibration_validation.png")
plot_pr_roc({n: (yva, val_scores[n]) for n in ["dummy_prior", *tuned]}, "08_pr_roc_validation_all_models.png")
log(f"  frozen threshold={thr:.4f} (max F{C.THRESHOLD_BETA:g} on validation) -> val P={mval['precision']:.3f} R={mval['recall']:.3f} FP={mval['fp']} FN={mval['fn']}")
log(f"  calibration (val): {cal}")

log("\n[5/5] Save frozen artifact (trained on TRAIN only)")
prov = json.loads(C.PROVENANCE_PATH.read_text())
best_params = tuned[chosen].best_params_
meta = {
    "model_version": "1.0.0", "model_name": chosen, "feature_set": fs,
    "hyperparameters": {k.replace("model__", ""): (v.item() if hasattr(v, "item") else v) for k, v in best_params.items()},
    "threshold": thr,
    "threshold_policy": f"maximise F{C.THRESHOLD_BETA:g} on validation data (project-defined assumption: a missed failure is costlier than a false alarm; not a real industrial cost)",
    "risk_bands": {"definition": "project-defined, relative to threshold t", "Low": f"p < {C.RISK_BAND_FACTOR}*t", "Elevated": f"{C.RISK_BAND_FACTOR}*t <= p < t", "High": "p >= t (flagged)"},
    "risk_band_factor": C.RISK_BAND_FACTOR,
    "selection_rule": f"highest validation AP; ties within {C.SELECTION_AP_TOLERANCE} broken by tuned CV AP",
    "random_seed": C.RANDOM_SEED, "split": {"fractions": C.SPLIT_FRACTIONS, "train_rows": int(len(ytr)), "train_positives": int(ytr.sum())},
    "tuning_budget": {"n_iter": C.TUNE_ITER, "cv_folds": C.TUNE_CV_FOLDS, "scorer": "average_precision"},
    "dataset": {"source_used": prov["source_used"], "is_official_source": prov["is_official_source"], "sha256": prov["sha256"]},
    "validation_metrics": mval, "calibration_validation": cal,
    "feature_ranges_train": feature_ranges(Xtr),
    "score_semantics": "predicted failure score from the fitted classifier; calibration evaluated on validation only (see calibration_validation)",
}
save_artifact(final, meta)
json.dump({"feature_set_chosen": fs, "chosen_model": chosen, "threshold": thr, "validation_metrics": mval, "calibration": cal,
           "runtime_s": round(time.time() - T0, 1)}, open(C.RESULTS_DIR / "train_summary.json", "w"), indent=2, default=float)
log(f"saved {C.MODEL_PATH} | total runtime {time.time()-T0:.0f}s")
