# MaintAI - Predictive Maintenance (UCI AI4I 2020)

Predicts whether an industrial machine will fail from operating/sensor measurements, with a leakage-safe sklearn pipeline,
imbalanced-classification evaluation, explainability, a prediction module, a **FastAPI** service and a **Streamlit** app.
Positive class = `Machine failure == 1`. The dataset is **synthetic**; this is an assessment-grade prototype, not a certified production system.

## Workflow
```mermaid
flowchart TD
    A[UCI AI4I 2020 data<br/>download + SHA-256 provenance] --> B[Schema validation]
    B --> C[Data audit + EDA]
    C --> D{Leakage register<br/>drop IDs, target, 5 failure-mode flags}
    D --> E[Stratified split 70/15/15 seed 42]
    E --> TR[(Train)]
    E --> VA[(Validation)]
    E --> TE[(Test: sealed)]
    TR --> F[Pipeline: PhysicsFeatures -> OneHot/Scale -> model]
    F --> G[Repeated-CV ablation raw vs engineered]
    G --> H[RandomizedSearchCV scorer = Average Precision<br/>LogReg / RandomForest / HistGB / SVM + Dummy]
    H --> I[Select on VALIDATION AP]
    VA --> I
    I --> J[Threshold = max F2 on VALIDATION<br/>freeze model + threshold]
    J --> K[(joblib model + metadata.json)]
    K --> L[Evaluate TEST once + bootstrap CI]
    TE --> L
    L --> M[Error analysis + permutation/SHAP]
    L --> N[Sensitivity: 10 seeds, chronological]
    K --> P[Predictor with strict validation]
    P --> Q[FastAPI]
    P --> S[Streamlit]
    P --> T[CLI]
    M --> R[Reports]
    N --> R
```

## Setup and run (PowerShell, Python 3.11+ recommended)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/run_all.py          # download -> audit -> EDA -> split -> train -> evaluate -> tests -> live service check -> notebooks -> reports
```
`run_all.py` takes ~7-8 min on 1 CPU (most of it tuning). Add `--skip-train` to reuse the saved model.
Data: the script tries the official UCI zip first; if UCI is unreachable it falls back to a GitHub mirror and records that in `data/raw/PROVENANCE.json` (`is_official_source`). You can also pass `--from-file path\to\ai4i2020.csv`.

### Individual steps
```powershell
python scripts/download_data.py        # data/raw + PROVENANCE.json
python scripts/run_audit.py            # reports/data_audit.md
python scripts/run_eda.py              # reports/figures/01-07
python scripts/make_splits.py          # data/processed/split_indices.json
python scripts/train.py                # ablation, tuning, selection, threshold, saves models/
python scripts/evaluate.py             # TEST (once), error analysis, SHAP, sensitivity
python -m pytest -q tests
python scripts/make_reports.py         # reports/model_comparison.md, evaluation_report.md
```

### Predict
```powershell
python scripts/predict.py --type M --air 300.1 --process 310.2 --rpm 1500 --torque 40 --wear 100
python scripts/predict.py --csv new_machines.csv --out predictions.csv     # CSV with the 6 input columns (UDI/Product ID ignored if present)
uvicorn maintai.api:app --app-dir src --port 8000                           # docs at http://127.0.0.1:8000/docs
streamlit run app/streamlit_app.py
```
```powershell
$body = @{ type="L"; air_temperature_k=301.0; process_temperature_k=309.5; rotational_speed_rpm=1300; torque_nm=65; tool_wear_min=180 } | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -Body $body -ContentType "application/json"
```
**Streamlit tabs:** *Single prediction* (score gauge, what-if sweep, position among historical machines), *Batch (CSV)*, *Dashboard (results)* (test KPIs, confusion matrix, model comparison, curves, SHAP), *Model details*.

Endpoints: `GET /health`, `GET /model-info`, `POST /predict`, `POST /predict/batch` (max 1000). Outcome fields (`Machine failure`, `TWF`, ...) and unknown fields are rejected with HTTP 422.

## Project layout
`src/maintai/` (config, data, audit, eda, split, features, benchmark, evaluate, explain, artifacts, predict, api) - `scripts/` (entry points) - `app/streamlit_app.py` - `tests/` - `notebooks/` (01 EDA, 02 modeling) - `reports/` - `models/` - `docs/workflow.md`.

## Key design decisions
* **Leakage control:** inputs are `Type` + 5 sensors only. `UDI`, `Product ID`, `Machine failure` and `TWF/HDF/PWF/OSF/RNF` are excluded (the flags are used only for labelled post-hoc error analysis). All fitted preprocessing lives inside the `Pipeline`, so it is refit within every CV fold.
* **Split:** stratified 70/15/15, seed 42. Model and threshold are chosen on validation; **test is evaluated once** after the model is frozen (the saved model's SHA-256 is recorded).
* **Metrics:** accuracy is misleading at 3.4% prevalence (a do-nothing model scores 96.6%). Primary: Average Precision (PR curve summary); also recall, precision, F1/F2, ROC-AUC, balanced accuracy, specificity and the confusion matrix. A missed failure (FN) means unplanned downtime; a false alarm (FP) means a wasted inspection. The F2 threshold policy and the risk bands are **project-defined assumptions**, not real costs.
* **Feature engineering:** temperature difference, mechanical power, tool wear x torque, strain/limit ratio (approved inputs only). They mirror the simulator's documented rules, so gains reflect synthetic data.

<!-- RESULTS:START -->
## Results (auto-filled from the latest run; seed 42)
**Selected model:** `random_forest` (engineered features), frozen threshold **0.1118**. Selection rule: highest validation AP.

Validation comparison (`val_*` columns use each model's own validation-optimised F2 threshold; AP/ROC-AUC are threshold-free):

| model | cv_AP | val_ap | val_roc_auc | val_prec | val_recall | val_F2 |
|---|---|---|---|---|---|---|
| dummy_prior |  | 0.034 | 0.500 | 0.000 | 0.000 | 0.000 |
| logistic_regression | 0.512 | 0.354 | 0.891 | 0.250 | 0.686 | 0.509 |
| random_forest | 0.911 | 0.919 | 0.989 | 0.789 | 0.882 | 0.862 |
| hist_gradient_boosting | 0.883 | 0.890 | 0.989 | 0.738 | 0.882 | 0.849 |
| svm_rbf | 0.776 | 0.830 | 0.986 | 0.632 | 0.843 | 0.790 |
| REFERENCE_documented_rules(not learned) |  | 0.848 | 0.922 | 1.000 | 0.843 | 0.870 |

Final **untouched test** results (1501 rows, 51 failures): TP 46, FP 14, TN 1436, FN 5.

| metric | value | 95% CI |
|---|---|---|
| recall | 0.902 | [0.816, 0.978] |
| precision | 0.767 | [0.661, 0.866] |
| f1 | 0.829 | [0.750, 0.901] |
| average_precision | 0.934 | [0.872, 0.982] |
| roc_auc | 0.990 | [0.977, 0.999] |
| balanced_accuracy | 0.946 | [0.903, 0.984] |

All 5 missed failures are TWF (randomly triggered tool-wear failures); every HDF/PWF/OSF failure in the test set was detected. A hard-coded documented-rule reference reaches recall 0.882 / precision 1.000 on the same test set, so the learned model's edge is modest on this synthetic data. Details: `reports/evaluation_report.md`, `reports/model_comparison.md`.
<!-- RESULTS:END -->

## Why some models perform better than others
See `reports/model_comparison.md` (section 6) for the full, evidence-linked discussion. In short: the failure rules are threshold/interaction based (AND-regions, two-sided power band, wear x torque limit), which tree ensembles represent directly and a linear model cannot; the SVM sits in between; Random Forest and HistGB are statistically close (few positives), so the pre-declared selection rule decided.

## Tools and libraries (what and why)
| Tool | Used for |
|---|---|
| Python 3.11+ | Language |
| pandas, NumPy, SciPy | Data handling, statistical tests |
| scikit-learn | `Pipeline`/`ColumnTransformer`, Logistic Regression, Random Forest, HistGradientBoosting, SVM, CV, `RandomizedSearchCV`, metrics |
| Matplotlib | All figures |
| SHAP | Global and per-prediction explanations (plus sklearn permutation importance) |
| joblib | Saving the trained pipeline |
| FastAPI + Uvicorn + Pydantic | REST API with strict input validation |
| Streamlit | Web interface |
| pytest + httpx | Automated tests (unit, API, leakage) |
| Jupyter / nbconvert | Notebooks, executed automatically |
| VS Code | Editor - see `docs/SETUP_VSCODE.md` |

## Where to look
* **Visual report (start here):** `reports/MaintAI_Report.html` / `.pdf`
* Technical reports: `reports/evaluation_report.md`, `reports/model_comparison.md`, `reports/data_audit.md`
* VS Code setup: `docs/SETUP_VSCODE.md` - Interview preparation: `docs/INTERVIEW_PREP.md`

## Limitations (read before quoting numbers)
Synthetic data; random-split estimates may be optimistic because rows are strongly autocorrelated (see sensitivity analysis); only ~51 positives in validation/test, so confidence intervals are wide; TWF/RNF failures are partly random, creating an irreducible error floor; the model predicts the dataset label, not time-to-failure; `joblib` artifacts must only be loaded from trusted sources.
