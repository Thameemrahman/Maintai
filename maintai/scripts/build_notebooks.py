"""Create notebooks/02_modeling_experiments.ipynb (executed later by run_all via nbconvert)."""
import nbformat as nbf
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
nb = nbf.v4.new_notebook()
nb.cells = [
md("# MaintAI - 02 Modeling, evaluation & explainability (Phases 2-4)\n\nThis notebook documents the experiments. Heavy stages (ablation, tuning, final test) are produced by `scripts/train.py` / `scripts/evaluate.py` "
   "and **read from saved results** so numbers are never retyped; small live experiments below re-run the code to prove it works.\n\nPositive class = `Machine failure == 1`."),
code("import sys, json\nfrom pathlib import Path\nROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\nsys.path.insert(0, str(ROOT / 'src'))\n"
     "import numpy as np, pandas as pd\nfrom IPython.display import Image, display\nfrom maintai import config as C\nfrom maintai.data import load_raw\nfrom maintai.split import load_splits, get_xy\n"
     "pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)\nR = C.RESULTS_DIR\ndf = load_raw(); sp = load_splits(df)\n"
     "print({k: (len(v), int(df[C.TARGET].values[v].sum())) for k, v in sp.items()}, '(rows, failures)')"),
md("## 1. Features and leakage control"),
code("print('inputs  :', C.FEATURES)\nprint('excluded:', C.ID_COLS + [C.TARGET] + C.FAILURE_MODES)\nfrom maintai.features import PhysicsFeatures\nPhysicsFeatures().transform(df[C.FEATURES].head(3))"),
md("## 2. Live mini-experiment: baselines under repeated CV (train only)\nA quick re-run (Dummy vs Logistic Regression, raw vs engineered) to show the leakage-safe pipeline in action; the full benchmark is loaded below."),
code("from sklearn.dummy import DummyClassifier\nfrom sklearn.linear_model import LogisticRegression\nfrom maintai.benchmark import cv_evaluate\nfrom maintai.features import build_pipeline\n"
     "Xtr, ytr = get_xy(df, sp['train'])\nrows = []\nfor name, est, fs, sc in [('dummy', DummyClassifier(strategy='prior'), 'raw', False), ('logreg', LogisticRegression(max_iter=3000), 'raw', True), ('logreg', LogisticRegression(max_iter=3000), 'engineered', True)]:\n"
     "    r = cv_evaluate(build_pipeline(est, fs, sc), Xtr, ytr, n_splits=5, n_repeats=1); rows.append({'model': name, 'features': fs, 'cv_AP': r['average_precision_mean'], 'cv_ROC_AUC': r['roc_auc_mean'], 'cv_recall@default': r['recall_mean']})\npd.DataFrame(rows).round(3)"),
md("## 3. Full benchmark (saved): feature-set ablation, tuning, validation comparison"),
code("pd.read_csv(R/'cv_ablation.csv')[['model','feature_set','average_precision_mean','average_precision_std','roc_auc_mean','recall_mean','precision_mean','wall_time_s']].round(3)"),
code("pd.read_csv(R/'tuning_results.csv').round(3)"),
code("pd.read_csv(R/'validation_comparison.csv').round(3)"),
code("display(Image(filename=str(C.FIGURES_DIR/'08_pr_roc_validation_all_models.png')))"),
md("**Selection** (pre-declared): highest validation AP, ties within 0.01 broken by CV AP. See `reports/model_comparison.md` for the model-by-model reasoning."),
code("s = json.load(open(R/'train_summary.json')); print('chosen:', s['chosen_model'], '| feature set:', s['feature_set_chosen'], '| frozen threshold:', round(s['threshold'], 4))\ndisplay(Image(filename=str(C.FIGURES_DIR/'10_threshold_sweep_validation.png')))\ndisplay(Image(filename=str(C.FIGURES_DIR/'11_calibration_validation.png')))"),
md("## 4. Final untouched test evaluation (frozen model + threshold)"),
code("F = json.load(open(R/'final_test_results.json'))\nm = F['test_metrics']; print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()})\nprint('95% bootstrap CI:', {k: [round(x, 3) for x in v] for k, v in F['test_bootstrap_ci95'].items()})\n"
     "display(Image(filename=str(C.FIGURES_DIR/'12_pr_roc_test.png'))); display(Image(filename=str(C.FIGURES_DIR/'13_confusion_test.png')))"),
md("## 5. Error analysis (false positives / false negatives)"),
code("print(F['error_analysis']['recall_by_failure_mode (post-hoc; modes may overlap)'])\npd.read_csv(R/'error_cases_test.csv')[['outcome','Type','Rotational speed [rpm]','Torque [Nm]','Tool wear [min]','score','TWF','HDF','PWF','OSF','RNF']].round(3)"),
md("## 6. Explainability"),
code("display(Image(filename=str(C.FIGURES_DIR/'20_permutation_importance_validation.png')))\ndisplay(Image(filename=str(C.FIGURES_DIR/'21_shap_summary_validation.png')))\ndisplay(Image(filename=str(C.FIGURES_DIR/'22_shap_local_test_cases.png')))"),
md("## 7. Sensitivity analyses (labelled; not used for decisions)"),
code("print(json.dumps(F['sensitivity_random_split_10_seeds'], indent=1))\nch = F['sensitivity_chronological_split']; print(ch['description'], '| HDF failures in eval block:', ch['hdf_failures_in_eval_block'])\npd.read_csv(R/'sensitivity_random_split_seeds.csv').round(3)"),
md("## 8. Prediction on new inputs (same code path as API and Streamlit)"),
code("from maintai.predict import Predictor\np = Predictor.load()\nnew = pd.DataFrame([\n {'Type':'M','Air temperature [K]':300.0,'Process temperature [K]':310.1,'Rotational speed [rpm]':1500,'Torque [Nm]':40,'Tool wear [min]':50},\n {'Type':'L','Air temperature [K]':301.0,'Process temperature [K]':309.5,'Rotational speed [rpm]':1300,'Torque [Nm]':65,'Tool wear [min]':180}])\np.predict_frame(new)"),
]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/02_modeling_experiments.ipynb"); print("wrote notebooks/02_modeling_experiments.ipynb")
