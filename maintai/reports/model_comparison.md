# MaintAI - Model Comparison Report (auto-generated from saved results)

All numbers come from `reports/results/*.csv|json` produced by `scripts/train.py`. Test data is NOT used anywhere below.
Positive class = failure. Primary metric = **Average Precision (AP)**, the standard summary of the precision-recall curve (sklearn `average_precision_score`, a step-wise sum, not trapezoidal area).

## 1. Why these algorithms
| Model | Why included |
|---|---|
| DummyClassifier (prior) | Sanity floor: AP equals prevalence (0.034); shows what "always predict no failure" achieves |
| Logistic Regression | Transparent linear baseline; tests whether a linear boundary suffices |
| Random Forest | Non-linear, handles threshold rules and interactions, little tuning, robust on small tabular data |
| HistGradientBoosting | Strong boosted-tree alternative; sequentially corrects errors; native sklearn (no extra dependency) |
| SVM (RBF) | Kernel method: smooth non-linear boundary; contrasts with tree models (needs scaling, no native probabilities) |
XGBoost/LightGBM were deliberately **not** added: HistGradientBoosting is the same algorithm family, so extra dependencies were not justified.

## 2. Feature-set ablation - repeated stratified CV (5-fold x 3) on TRAIN, default hyperparameters
Mean CV Average Precision (std in `reports/results/cv_ablation.csv`):

| model | engineered_AP | raw_AP |
|---|---|---|
| dummy_prior |  | 0.034 |
| hist_gradient_boosting | 0.883 | 0.804 |
| logistic_regression | 0.520 | 0.479 |
| random_forest | 0.895 | 0.769 |
| svm_rbf | 0.733 | 0.674 |

Pre-declared rule: choose the feature set with the higher mean AP across learned models -> **engineered**.
Engineered features (temperature difference, power, tool-wear x torque, strain/limit ratio) use only approved inputs. They mirror the simulator's documented rules, so the gain reflects the synthetic data and may not transfer to real telemetry.

## 3. Hyperparameter tuning (training data only)
`RandomizedSearchCV`, 15 samples per model, 5-fold stratified CV, scorer = AP. Small budget by design (1-CPU sandbox); results may improve with larger budgets.

| model | best_cv_ap | best_params | search_seconds |
|---|---|---|---|
| logistic_regression | 0.512 | {"C": 1.4445251022763053, "class_weight": null} | 2.800 |
| random_forest | 0.911 | {"class_weight": null, "max_depth": 8, "max_features": 0.5, "min_samples_leaf": 1} | 147.200 |
| hist_gradient_boosting | 0.883 | {"class_weight": null, "l2_regularization": 1.8274508859816028, "learning_rate": 0.13563092984672628, "max_iter": 300, "max_leaf_nodes": 38, "min_samples_leaf": 14} | 33.000 |
| svm_rbf | 0.776 | {"C": 243.14537412227003, "class_weight": null, "gamma": 0.023345864076016236} | 17.900 |

## 4. Validation comparison (used for model selection)
`own_thr` = the F2-optimal threshold of each model **on validation** (optimistic for threshold-dependent columns; AP and ROC-AUC are threshold-free).

| model | cv_ap(train,tuned) | val_ap | val_roc_auc | val_precision@own_thr | val_recall@own_thr | val_f2@own_thr | val_fp | val_fn |
|---|---|---|---|---|---|---|---|---|
| dummy_prior |  | 0.034 | 0.500 | 0.000 | 0.000 | 0.000 | 0 | 51 |
| logistic_regression | 0.512 | 0.354 | 0.891 | 0.250 | 0.686 | 0.509 | 105 | 16 |
| random_forest | 0.911 | 0.919 | 0.989 | 0.789 | 0.882 | 0.862 | 12 | 6 |
| hist_gradient_boosting | 0.883 | 0.890 | 0.989 | 0.738 | 0.882 | 0.849 | 16 | 6 |
| svm_rbf | 0.776 | 0.830 | 0.986 | 0.632 | 0.843 | 0.790 | 25 | 8 |
| REFERENCE_documented_rules(not learned) |  | 0.848 | 0.922 | 1.000 | 0.843 | 0.870 | 0 | 8 |

`REFERENCE_documented_rules` is not a learned model: it hard-codes the dataset's published HDF/PWF/OSF generating rules and is included only to calibrate expectations.

## 5. Selection (pre-declared before looking at results)
Highest validation AP; models within 0.01 AP of the best are tie-broken by tuned CV AP. **Selected: random_forest.**
Validation has only 51 positives, so differences of a few AP points are within noise. Random Forest and HistGradientBoosting are statistically close; the selection rule - not a claim of general superiority - decided.

## 6. Why do the models rank this way? (interpretation, hedged)
* **Logistic Regression (CV AP 0.52) is weakest.** The failure rules are non-linear: HDF is an AND-region (small temperature gap AND low speed), PWF is *two-sided* (power too low OR too high), OSF is a product threshold. A single linear boundary in log-odds cannot represent a U-shaped or conjunctive effect, even after adding power/strain features.
* **Tree ensembles win** because axis-aligned splits express thresholds and interactions directly; engineered features align with the rules, so fewer splits are needed (Random Forest AP 0.769 -> 0.895).
* **SVM-RBF is in between.** It can model smooth non-linear boundaries, but with ~237 training positives the narrow, sharp-edged failure regions are hard to fit with one global kernel width, and it is sensitive to C/gamma under a small search budget.
* **Class weights**: the search was free to choose `class_weight` for every model; the selected model uses `None` - imbalance was handled mainly by the decision threshold and the PR-based scorer rather than re-weighting.
* **Not proven**: these are explanations consistent with the data-generating mechanism, not causal results.
