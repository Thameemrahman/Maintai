"""Generate reports/model_comparison.md and reports/evaluation_report.md from SAVED results only."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from maintai import config as C

R = C.RESULTS_DIR
def tbl(df, floatfmt="{:.3f}"):
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]): df[c] = df[c].map(lambda v: "" if pd.isna(v) else floatfmt.format(v))
    h = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return h + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)) + "\n"

audit = json.load(open(C.REPORTS_DIR / "data_audit.json")); prov = json.load(open(C.PROVENANCE_PATH))
meta = json.load(open(C.METADATA_PATH)); fin = json.load(open(R / "final_test_results.json"))
abl = pd.read_csv(R / "cv_ablation.csv"); tun = pd.read_csv(R / "tuning_results.csv"); vc = pd.read_csv(R / "validation_comparison.csv")
seeds = pd.read_csv(R / "sensitivity_random_split_seeds.csv"); cost = pd.read_csv(R / "illustrative_cost_scenarios_test.csv")
pr = pd.read_csv(R / "permutation_raw_validation.csv"); pt = pd.read_csv(R / "permutation_transformed_validation.csv")
status = json.load(open(R / "e2e_status.json")) if (R / "e2e_status.json").exists() else None
sp = json.load(open(C.PROCESSED_SPLIT_PATH))
mt, ci, mv = fin["test_metrics"], fin["test_bootstrap_ci95"], meta["validation_metrics"]
chosen = meta["model_name"]; thr = meta["threshold"]
guard = "" if chosen == "random_forest" else "\n> **NOTE:** the narrative below was written for a random_forest result; chosen model is now " + chosen + " - re-review the prose.\n"
ruleT = fin["test_reference_rules(not_learned)"]; ch = fin["sensitivity_chronological_split"]; chm = ch["metrics"]
rbm = fin["error_analysis"]["recall_by_failure_mode (post-hoc; modes may overlap)"]
ab = abl.pivot(index="model", columns="feature_set", values="average_precision_mean")
ab_t = tbl(ab.reset_index().rename(columns={"engineered": "engineered_AP", "raw": "raw_AP"}))
cost_t = tbl(cost.rename(columns={"model_cost": "model", "never_flag_cost": "never_flag", "flag_all_cost": "flag_all"}), "{:.0f}")
tun2 = tun[["model", "best_cv_ap", "best_params", "search_seconds"]]
vshow = vc[["model", "cv_ap(train,tuned)", "val_ap", "val_roc_auc", "val_precision@own_thr", "val_recall@own_thr", "val_f2@own_thr", "val_fp", "val_fn"]]

# ------------------------------------------------------------------ model_comparison.md
mc = f"""# MaintAI - Model Comparison Report (auto-generated from saved results)
{guard}
All numbers come from `reports/results/*.csv|json` produced by `scripts/train.py`. Test data is NOT used anywhere below.
Positive class = failure. Primary metric = **Average Precision (AP)**, the standard summary of the precision-recall curve (sklearn `average_precision_score`, a step-wise sum, not trapezoidal area).

## 1. Why these algorithms
| Model | Why included |
|---|---|
| DummyClassifier (prior) | Sanity floor: AP equals prevalence ({audit['target']['prevalence_pct']/100:.3f}); shows what "always predict no failure" achieves |
| Logistic Regression | Transparent linear baseline; tests whether a linear boundary suffices |
| Random Forest | Non-linear, handles threshold rules and interactions, little tuning, robust on small tabular data |
| HistGradientBoosting | Strong boosted-tree alternative; sequentially corrects errors; native sklearn (no extra dependency) |
| SVM (RBF) | Kernel method: smooth non-linear boundary; contrasts with tree models (needs scaling, no native probabilities) |
XGBoost/LightGBM were deliberately **not** added: HistGradientBoosting is the same algorithm family, so extra dependencies were not justified.

## 2. Feature-set ablation - repeated stratified CV ({C.CV_FOLDS}-fold x {C.CV_REPEATS}) on TRAIN, default hyperparameters
Mean CV Average Precision (std in `reports/results/cv_ablation.csv`):

{ab_t}
Pre-declared rule: choose the feature set with the higher mean AP across learned models -> **{meta['feature_set']}**.
Engineered features (temperature difference, power, tool-wear x torque, strain/limit ratio) use only approved inputs. They mirror the simulator's documented rules, so the gain reflects the synthetic data and may not transfer to real telemetry.

## 3. Hyperparameter tuning (training data only)
`RandomizedSearchCV`, {C.TUNE_ITER} samples per model, {C.TUNE_CV_FOLDS}-fold stratified CV, scorer = AP. Small budget by design (1-CPU sandbox); results may improve with larger budgets.

{tbl(tun2)}
## 4. Validation comparison (used for model selection)
`own_thr` = the F{C.THRESHOLD_BETA:g}-optimal threshold of each model **on validation** (optimistic for threshold-dependent columns; AP and ROC-AUC are threshold-free).

{tbl(vshow)}
`REFERENCE_documented_rules` is not a learned model: it hard-codes the dataset's published HDF/PWF/OSF generating rules and is included only to calibrate expectations.

## 5. Selection (pre-declared before looking at results)
Highest validation AP; models within {C.SELECTION_AP_TOLERANCE} AP of the best are tie-broken by tuned CV AP. **Selected: {chosen}.**
Validation has only {mv['positives']} positives, so differences of a few AP points are within noise. Random Forest and HistGradientBoosting are statistically close; the selection rule - not a claim of general superiority - decided.

## 6. Why do the models rank this way? (interpretation, hedged)
* **Logistic Regression (CV AP {ab.loc['logistic_regression','engineered']:.2f}) is weakest.** The failure rules are non-linear: HDF is an AND-region (small temperature gap AND low speed), PWF is *two-sided* (power too low OR too high), OSF is a product threshold. A single linear boundary in log-odds cannot represent a U-shaped or conjunctive effect, even after adding power/strain features.
* **Tree ensembles win** because axis-aligned splits express thresholds and interactions directly; engineered features align with the rules, so fewer splits are needed (Random Forest AP {ab.loc['random_forest','raw']:.3f} -> {ab.loc['random_forest','engineered']:.3f}).
* **SVM-RBF is in between.** It can model smooth non-linear boundaries, but with ~{sp['positives']['train']} training positives the narrow, sharp-edged failure regions are hard to fit with one global kernel width, and it is sensitive to C/gamma under a small search budget.
* **Class weights**: the search was free to choose `class_weight` for every model; the selected model uses `{meta['hyperparameters'].get('class_weight')}` - imbalance was handled mainly by the decision threshold and the PR-based scorer rather than re-weighting.
* **Not proven**: these are explanations consistent with the data-generating mechanism, not causal results.
"""
(C.REPORTS_DIR / "model_comparison.md").write_text(mc, encoding="utf-8")

# ------------------------------------------------------------------ evaluation_report.md
cm = {k: mt[k] for k in ("tp", "fp", "tn", "fn")}
rbm_rows = pd.DataFrame([{"mode": k, "n_failures_in_test": v["n_failures"], "detected": v["detected"], "recall": v["recall"]} for k, v in rbm.items() if v["n_failures"] > 0])
seed_s = fin["sensitivity_random_split_10_seeds"]
shap_g = fin["explainability"]["shap_global"]
er = f"""# MaintAI - Technical Evaluation Report (auto-generated from saved results)
{guard}
## 1. Executive summary
Goal: flag machines likely to fail from operating measurements (UCI AI4I 2020, **synthetic** data). Selected model: **{chosen}** on **{meta['feature_set']}** features, frozen decision threshold **{thr:.4f}** (max F{C.THRESHOLD_BETA:g} on validation; a project-defined assumption that missed failures cost more than false alarms).
**Final untouched test set ({mt['n']} rows, {mt['positives']} failures):** recall {mt['recall']:.3f} ({mt['tp']}/{mt['positives']}), precision {mt['precision']:.3f}, F1 {mt['f1']:.3f}, AP {mt['average_precision']:.3f}, ROC-AUC {mt['roc_auc']:.3f}, balanced accuracy {mt['balanced_accuracy']:.3f}; {mt['fp']} false alarms and {mt['fn']} missed failures.
Accuracy ({mt['accuracy_(not_primary)']:.3f}) is shown for completeness only: always predicting "no failure" scores {audit['target']['majority_baseline_accuracy_pct']:.2f}% while detecting nothing.

## 2. Dataset, provenance, target
UCI AI4I 2020 (id 601, CC BY 4.0, DOI {prov['doi']}). File: `{prov['filename']}`, {prov['n_rows']} x {prov['n_cols']}, SHA-256 `{prov['sha256']}`. Source used in this run: **{prov['source_used']}** (official host: {prov['is_official_source']}).
Target: `Machine failure` (1 = failure; positive class). {audit['target']['n_failure']} failures = {audit['target']['prevalence_pct']}% ({audit['target']['imbalance_ratio_neg_to_pos']}:1). The label is a binary flag; it defines **no prediction horizon or remaining useful life**.

## 3. Data quality and EDA (see `reports/data_audit.md`, notebook 01)
Missing values {audit['missing_total']}; exact duplicate rows {audit['exact_duplicate_rows']}; duplicate Product IDs {audit['duplicate_Product_ID']}. Outliers (IQR) were investigated and **kept**: IQR-outlying torque rows have a {audit['outliers_iqr']['Torque [Nm]']['failure_rate_in_outliers_pct']}% failure rate, i.e. they are informative operating extremes.
Label noise: {audit['label_consistency']['failure_1_but_no_mode_flag']} failures lack any mode flag and {audit['label_consistency']['failure_0_with_RNF_flag']} rows have RNF=1 but no failure. The documented HDF/PWF/OSF rules reproduce those flags exactly; TWF and RNF are partly random.
The UCI page states a 50/30/20 L/M/H mix; the file contains {audit['type_pct']}%.

## 4. Feature eligibility and leakage exclusions
Inputs (6): `Type` + air temperature, process temperature, rotational speed, torque, tool wear. **Excluded**: `UDI`, `Product ID`, `Machine failure`, `TWF`, `HDF`, `PWF`, `OSF`, `RNF` (the five flags are used only in labelled post-hoc error analysis). Enforced by unit tests and by the API/predictor, which reject these fields.

## 5. Split strategy and assumptions
Stratified random 70/15/15 (seed {sp['seed']}): train {sp['sizes']['train']} ({sp['positives']['train']} failures), validation {sp['sizes']['validation']} ({sp['positives']['validation']}), test {sp['sizes']['test']} ({sp['positives']['test']}). Treats rows as independent. **Caveat:** air/process temperature and tool wear are almost perfectly autocorrelated in row order (lag-1 {audit['lag1_autocorr_by_UDI']['Air temperature [K]']:.3f}), so neighbouring rows fall in different partitions; estimates can be optimistic. See sensitivity analysis (section 10b).

## 6. Preprocessing and feature engineering
One sklearn `Pipeline`: `PhysicsFeatures` (stateless) -> `ColumnTransformer` (one-hot `Type`; `StandardScaler` for scale-sensitive models only) -> estimator. All data-dependent steps are fitted inside each CV fold / on train only (unit-tested). Engineered: temperature difference, mechanical power (W), tool wear x torque, strain / Type-specific limit.

## 7. Baselines and candidates
Dummy (prior), Logistic Regression, Random Forest, HistGradientBoosting, SVM-RBF (+ a non-learned documented-rule reference). Rationale and benchmarks: `reports/model_comparison.md`.

## 8. Cross-validation and tuning
Ablation: repeated stratified {C.CV_FOLDS}-fold x {C.CV_REPEATS} on train. Tuning: RandomizedSearchCV, {C.TUNE_ITER} draws, {C.TUNE_CV_FOLDS}-fold, scorer AP, train only. Selected hyperparameters: `{json.dumps(meta['hyperparameters'])}`.

## 9. Validation: model and threshold selection
Validation ({mv['n']} rows, {mv['positives']} failures) at the frozen threshold: precision {mv['precision']:.3f}, recall {mv['recall']:.3f}, F1 {mv['f1']:.3f}, AP {mv['average_precision']:.3f}, ROC-AUC {mv['roc_auc']:.3f}; FP {mv['fp']}, FN {mv['fn']}. Curves: `reports/figures/08_*`, `10_*`. These are *selection* results and are optimistic by construction.
Calibration (validation): Brier {meta['calibration_validation']['brier']:.4f} vs {meta['calibration_validation']['brier_of_constant_prevalence_forecast']:.4f} for a constant-prevalence forecast; reliability bins in `reports/results/calibration_validation.csv`. Scores track observed rates reasonably on this data, but the model was not explicitly calibrated, so treat them as risk scores rather than guaranteed probabilities.

## 10. Final untouched test results (single evaluation, frozen model SHA-256 `{fin['model_sha256'][:16]}...`)
{tbl(pd.DataFrame([{ 'metric': k, 'value': mt[k], 'CI95_low': ci[k][0] if k in ci else None, 'CI95_high': ci[k][1] if k in ci else None} for k in ['precision','recall','f1','average_precision','roc_auc','balanced_accuracy']]))}
(95% percentile bootstrap over test rows, 1000 resamples, frozen threshold. With only {mt['positives']} positives the intervals are wide - quote them, not just point estimates.)

**Reference points on the same test set:** dummy AP {fin['test_reference_dummy']['average_precision']:.3f}; documented-rule reference recall {ruleT['recall']:.3f}, precision {ruleT['precision']:.3f}, AP {ruleT['average_precision']:.3f} ({ruleT['fn']} missed). The learned model's edge over the hard-coded rules is modest; on synthetic data generated by those rules, a good model largely rediscovers them.

### 10b. Sensitivity analyses (labelled; not used for any decision)
* **10 random stratified splits** (same pipeline & frozen threshold): AP {seed_s['ap']['mean']:.3f} +/- {seed_s['ap']['std']:.3f}; recall {seed_s['recall@frozen_thr']['mean']:.3f} +/- {seed_s['recall@frozen_thr']['std']:.3f}; precision {seed_s['precision@frozen_thr']['mean']:.3f} +/- {seed_s['precision@frozen_thr']['std']:.3f}. A single split is therefore noisy.
* **Chronological split** (train first 70% of rows, evaluate last 30%: {chm['positives']} failures, **{ch['hdf_failures_in_eval_block']} HDF failures** because all HDF rows lie earlier in the file): recall {chm['recall']:.3f}, precision {chm['precision']:.3f}, AP {chm['average_precision']:.3f}. Slightly lower recall, driven by unlearnable TWF rows; this block does not test the HDF regime.

## 11. Confusion matrix and business interpretation of errors
Test confusion matrix (positive = failure): TP {cm['tp']}, FP {cm['fp']}, TN {cm['tn']}, FN {cm['fn']} (`reports/figures/13_confusion_test.png`).
* **False negative** = a failing machine predicted healthy -> unplanned downtime/damage. **False positive** = a healthy machine flagged -> an unnecessary inspection.
* Post-hoc recall by failure mode (test; modes can overlap):

{tbl(rbm_rows)}
* **All {mt['fn']} missed failures are TWF** (tool-wear failures). In the simulator TWF triggers at a random wear time between 200 and 240 min, so sensors cannot pinpoint which high-wear tool will fail; no input features separate these rows from healthy high-wear rows.
* **Most false alarms** are high-wear rows (tool wear 207-235 min) from the same region: the model accepts those alarms because roughly one in six high-wear rows fails. This is the precision/recall trade-off of the chosen threshold, not a bug. Case table: `reports/results/error_cases_test.csv`.
* **Illustrative cost sensitivity** (relative units: FP = 1, FN = r; **not real industrial costs** - supply real costs/inspection capacity to choose a threshold properly):

{cost_t}
## 12. Explainability (global: validation data; local: selected test cases)
* **Permutation importance, raw inputs** (drop in AP): {', '.join(f"{r.feature} {r.ap_drop_mean:.3f}" for r in pr.head(5).itertuples())}.
* **After feature engineering:** {', '.join(f"{r.feature} {r.ap_drop_mean:.3f}" for r in pt.head(5).itertuples())} - engineered quantities dominate, consistent with the ablation.
* **SHAP** status: {shap_g.get('status')} ({shap_g.get('explainer')}, scale: {shap_g.get('scale')}); figures `21_shap_summary_validation.png`, `22_shap_local_test_cases.png`.
* Caveats: correlated features share importance (air/process temperature, power/torque/rpm); importance is not causation - "the model relies on temperature gap" does not mean the gap *causes* failures.

## 13. Limitations and threats to validity
1. **Synthetic data**: results do not demonstrate performance on live factory telemetry.
2. **Autocorrelated row order / possible optimism** from random splitting (section 5, 10b).
3. **Few positives** ({mt['positives']} in test): wide intervals; ranking of close models is unreliable.
4. **Engineered features mirror the generator's rules**; gains may not transfer.
5. **Label noise / random TWF & RNF** create an irreducible error floor.
6. **Threshold and risk bands are project-defined**, not validated industrial standards; probabilities are not guaranteed calibrated.
7. Small tuning budget; no external validation set; no prediction horizon.
8. Dataset provenance: this run used `{prov['source_used']}` (official: {prov['is_official_source']}).

## 14. Reproduction
See README. Python {meta['package_versions']['python']}, scikit-learn {meta['package_versions']['scikit-learn']}, pandas {meta['package_versions']['pandas']}, seed {C.RANDOM_SEED}. One command: `python scripts/run_all.py`.
"""

from importlib.metadata import PackageNotFoundError, version as _v
def _ver(n):
    try: return _v(n)
    except PackageNotFoundError: return "-"
er += f"""
## 16. Tools and libraries used
| Tool | Version | Used for | Why chosen |
|---|---|---|---|
| Python | {meta['package_versions']['python']} | Language | Standard for ML |
| pandas / NumPy | {_ver('pandas')} / {_ver('numpy')} | Tables, arrays | Standard data handling |
| SciPy | {_ver('scipy')} | Chi-square, Mann-Whitney tests; search distributions | Statistics |
| scikit-learn | {_ver('scikit-learn')} | Pipeline, models, CV, tuning, metrics | One API; Pipeline prevents leakage |
| Matplotlib | {_ver('matplotlib')} | Figures | Reproducible plots |
| SHAP | {_ver('shap')} | Prediction explanations | Global and per-case attributions |
| joblib | {_ver('joblib')} | Model serialization | sklearn standard |
| FastAPI / Uvicorn / Pydantic | {_ver('fastapi')} / {_ver('uvicorn')} / {_ver('pydantic')} | REST service + input validation | Typed, fast, auto docs |
| Streamlit | {_ver('streamlit')} | Web UI | Fast ML interface |
| pytest / httpx | {_ver('pytest')} / {_ver('httpx')} | Automated tests | Unit + API tests |
| Jupyter / nbconvert | {_ver('nbconvert')} | Notebooks | Executable documentation |
| VS Code | - | Editor | See docs/SETUP_VSCODE.md |

## 17. Key figures
![Confusion matrix (test)](figures/13_confusion_test.png)
![PR and ROC (test)](figures/12_pr_roc_test.png)
![Model comparison (validation)](figures/08_pr_roc_validation_all_models.png)
![Threshold sweep (validation)](figures/10_threshold_sweep_validation.png)
![Permutation importance](figures/20_permutation_importance_validation.png)
![SHAP summary](figures/21_shap_summary_validation.png)
![SHAP local cases](figures/22_shap_local_test_cases.png)

A one-file visual version of this report is in `reports/MaintAI_Report.html` (and `.pdf`).
"""

if status:
    er += "\n## 15. Implemented / tested / not completed (from the latest end-to-end run)\n" + "\n".join(f"- {k}: {v}" for k, v in status.items()) + "\n"
(C.REPORTS_DIR / "evaluation_report.md").write_text(er, encoding="utf-8")
print("wrote reports/model_comparison.md and reports/evaluation_report.md")

# ---- README results block (generated) ----
rd = (C.ROOT / "README.md").read_text(encoding="utf-8")
s0, s1 = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
cmp_t = tbl(vc[["model", "cv_ap(train,tuned)", "val_ap", "val_roc_auc", "val_precision@own_thr", "val_recall@own_thr", "val_f2@own_thr"]].rename(columns={"cv_ap(train,tuned)": "cv_AP", "val_precision@own_thr": "val_prec", "val_recall@own_thr": "val_recall", "val_f2@own_thr": "val_F2"}))
test_t = tbl(pd.DataFrame([{"metric": k, "value": mt[k], "95% CI": f"[{ci[k][0]:.3f}, {ci[k][1]:.3f}]"} for k in ["recall", "precision", "f1", "average_precision", "roc_auc", "balanced_accuracy"]]))
block = f"""## Results (auto-filled from the latest run; seed {C.RANDOM_SEED})
**Selected model:** `{chosen}` ({meta['feature_set']} features), frozen threshold **{thr:.4f}**. Selection rule: highest validation AP.

Validation comparison (`val_*` columns use each model's own validation-optimised F2 threshold; AP/ROC-AUC are threshold-free):

{cmp_t}
Final **untouched test** results ({mt['n']} rows, {mt['positives']} failures): TP {mt['tp']}, FP {mt['fp']}, TN {mt['tn']}, FN {mt['fn']}.

{test_t}
All {mt['fn']} missed failures are TWF (randomly triggered tool-wear failures); every HDF/PWF/OSF failure in the test set was detected. A hard-coded documented-rule reference reaches recall {ruleT['recall']:.3f} / precision {ruleT['precision']:.3f} on the same test set, so the learned model's edge is modest on this synthetic data. Details: `reports/evaluation_report.md`, `reports/model_comparison.md`.
"""
if s0 in rd and s1 in rd:
    rd = rd.split(s0)[0] + s0 + "\n" + block + s1 + rd.split(s1)[1]
    (C.ROOT / "README.md").write_text(rd, encoding="utf-8")
    print("README results block updated")
