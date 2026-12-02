"""Build a self-contained, visual HTML report (and PDF if wkhtmltopdf exists) from SAVED results only."""
import base64, json, shutil, subprocess, sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from maintai import config as C

R = C.RESULTS_DIR
audit = json.load(open(C.REPORTS_DIR / "data_audit.json")); prov = json.load(open(C.PROVENANCE_PATH))
meta = json.load(open(C.METADATA_PATH)); fin = json.load(open(R / "final_test_results.json")); sp = json.load(open(C.PROCESSED_SPLIT_PATH))
vc = pd.read_csv(R / "validation_comparison.csv"); abl = pd.read_csv(R / "cv_ablation.csv")
mt, ci = fin["test_metrics"], fin["test_bootstrap_ci95"]; thr = meta["threshold"]
rbm = fin["error_analysis"]["recall_by_failure_mode (post-hoc; modes may overlap)"]; seeds = fin["sensitivity_random_split_10_seeds"]
ch = fin["sensitivity_chronological_split"]["metrics"]; rule = fin["test_reference_rules(not_learned)"]

def img(name, cap):
    p = C.FIGURES_DIR / name
    if not p.exists(): return ""
    b = base64.b64encode(p.read_bytes()).decode()
    return f'<div class="fig"><img src="data:image/png;base64,{b}" style="max-width:100%"><div class="cap">{cap}</div></div>'

def bar(label, val, vmax=1.0, color="#4C72B0", note=""):
    w = max(0.5, 100 * val / vmax)
    return (f'<tr><td class="bl">{label}</td><td class="bb"><div class="track"><div class="fill" style="width:{w:.1f}%;background:{color}"></div></div></td>'
            f'<td class="bv">{val:.3f}</td><td class="bn">{note}</td></tr>')

def kpi(title, val, sub, color):
    return f'<td class="kpi" style="border-top:4px solid {color}"><div class="kt">{title}</div><div class="kv">{val}</div><div class="ks">{sub}</div></td>'

cards = "".join([
    kpi("Recall", f"{mt['recall']:.1%}", f"{mt['tp']} of {mt['positives']} failures caught<br>95% CI {ci['recall'][0]:.0%}-{ci['recall'][1]:.0%}", "#2E8B57"),
    kpi("Precision", f"{mt['precision']:.1%}", f"{mt['tp']} of {mt['tp']+mt['fp']} alarms were real<br>95% CI {ci['precision'][0]:.0%}-{ci['precision'][1]:.0%}", "#4C72B0"),
    kpi("Avg. precision (AP)", f"{mt['average_precision']:.3f}", f"main ranking metric<br>baseline = {mt['prevalence']:.3f}", "#8172B2"),
    kpi("ROC-AUC", f"{mt['roc_auc']:.3f}", "ranking quality<br>(0.5 = coin flip)", "#CCB974"),
])
names = {"dummy_prior": "Dummy (always 'no failure')", "logistic_regression": "Logistic Regression", "random_forest": "Random Forest (selected)",
         "hist_gradient_boosting": "Hist. Gradient Boosting", "svm_rbf": "SVM (RBF)", "REFERENCE_documented_rules(not learned)": "Hard-coded rules (not ML)"}
cols = {"dummy_prior": "#999", "logistic_regression": "#C44E52", "random_forest": "#2E8B57", "hist_gradient_boosting": "#4C72B0", "svm_rbf": "#CCB974", "REFERENCE_documented_rules(not learned)": "#B0B0B0"}
val_bars = "".join(bar(names[r.model], r.val_ap, 1, cols[r.model]) for r in vc.itertuples())
ab = abl.pivot(index="model", columns="feature_set", values="average_precision_mean")
abl_bars = "".join(bar(f"{names.get(m, m)} - raw", ab.loc[m, "raw"], 1, "#B0B0B0") + (bar(f"{names.get(m, m)} - engineered", ab.loc[m, "engineered"], 1, "#2E8B57") if pd.notna(ab.loc[m, "engineered"]) else "")
                   for m in ["logistic_regression", "random_forest", "hist_gradient_boosting", "svm_rbf"])
mode_bars = "".join(bar(f"{k} ({v['detected']}/{v['n_failures']} caught)", v["recall"], 1, "#2E8B57" if v["recall"] > .9 else "#C44E52") for k, v in rbm.items() if v["n_failures"] > 0)

def cell(n, label, good):
    return f'<td class="cm" style="background:{"#d7efdf" if good else "#f8d9d9"}"><div class="cn">{n}</div><div class="cl">{label}</div></td>'
cmx = ('<table class="cmt"><tr><td></td><td class="ch">Model says: OK</td><td class="ch">Model says: FAILURE</td></tr>'
       f'<tr><td class="ch">Machine was OK</td>{cell(mt["tn"], "correct: no alarm", True)}{cell(mt["fp"], "false alarm = wasted inspection", False)}</tr>'
       f'<tr><td class="ch">Machine FAILED</td>{cell(mt["fn"], "MISSED failure = downtime", False)}{cell(mt["tp"], "caught failure", True)}</tr></table>')

def ver(p):
    try: return version(p)
    except PackageNotFoundError: return "-"
tools = [("Python", __import__("platform").python_version(), "Language", "Standard for ML; huge ecosystem"),
 ("pandas / NumPy", f"{ver('pandas')} / {ver('numpy')}", "Tables and numeric arrays", "De-facto data handling tools"),
 ("SciPy", ver("scipy"), "Statistical tests, random-search distributions", "Chi-square, Mann-Whitney, log-uniform sampling"),
 ("scikit-learn", ver("scikit-learn"), "Pipelines, models, CV, metrics, tuning", "One consistent API; Pipeline prevents leakage"),
 ("Matplotlib", ver("matplotlib"), "All charts", "Reliable, scriptable, reproducible figures"),
 ("SHAP", ver("shap"), "Explaining predictions", "Per-feature contributions, global and per-case"),
 ("joblib", ver("joblib"), "Saving the trained model", "Standard sklearn serialization"),
 ("FastAPI + Uvicorn", f"{ver('fastapi')} / {ver('uvicorn')}", "REST prediction service", "Fast, typed, auto-generated /docs"),
 ("Pydantic", ver("pydantic"), "Validating API inputs", "Rejects bad or forbidden fields (HTTP 422)"),
 ("Streamlit", ver("streamlit"), "Web interface", "Quickest way to a usable ML UI"),
 ("pytest + httpx", f"{ver('pytest')} / {ver('httpx')}", "Automated tests", "Unit, API and leakage tests"),
 ("Jupyter / nbconvert", ver("nbconvert"), "Notebooks (EDA, experiments)", "Executable, reviewable documentation"),
 ("VS Code", "-", "Editor", "Python + Jupyter + debugging in one place")]
tool_rows = "".join(f"<tr><td><b>{a}</b></td><td>{b}</td><td>{c}</td><td>{d}</td></tr>" for a, b, c, d in tools)

alg = [("Dummy", "Always predicts the majority", "Floor: shows what 'do nothing' scores"),
 ("Logistic Regression", "One straight boundary through the data", "Simple, explainable baseline; can't express 'AND' / 'outside a band' rules"),
 ("Random Forest", "Many decision trees vote", "Handles thresholds and interactions; robust; little tuning"),
 ("Hist. Gradient Boosting", "Trees built one after another, fixing earlier errors", "Strong tabular method; close to Random Forest here"),
 ("SVM (RBF)", "Smooth curved boundary", "Different family for comparison; sensitive to settings")]
alg_rows = "".join(f"<tr><td><b>{a}</b></td><td>{b}</td><td>{c}</td></tr>" for a, b, c in alg)
gloss = [("Recall", "Of all machines that really failed, how many did we catch? (misses cost downtime)"),
 ("Precision", "Of all alarms raised, how many were real? (false alarms cost inspections)"),
 ("Average Precision", "One number for the whole precision-vs-recall trade-off; better than accuracy when failures are rare"),
 ("ROC-AUC", "Chance a random failing machine scores higher than a random healthy one"),
 ("F2 score", "Like F1 but recall counts more; used to pick the alarm threshold"),
 ("Accuracy", f"Misleading here: always saying 'no failure' scores {audit['target']['majority_baseline_accuracy_pct']:.1f}% and catches nothing")]
gloss_rows = "".join(f"<tr><td><b>{a}</b></td><td>{b}</td></tr>" for a, b in gloss)

CSS = """body{font-family:Segoe UI,Arial,sans-serif;color:#222;margin:0;background:#fff;font-size:14px;line-height:1.5}
.wrap{max-width:980px;margin:0 auto;padding:24px}h1{font-size:28px;margin:0 0 4px}h2{font-size:20px;border-bottom:2px solid #4C72B0;padding-bottom:4px;margin-top:34px;page-break-after:avoid}
.sub{color:#666}table{border-collapse:collapse;width:100%}th,td{padding:6px 8px;text-align:left;vertical-align:top}
table.t th{background:#4C72B0;color:#fff}table.t td{border-bottom:1px solid #ddd}
td.kpi{background:#f6f8fb;text-align:center;padding:12px 6px;border:6px solid #fff}.kt{font-size:12px;color:#555;text-transform:uppercase}.kv{font-size:30px;font-weight:bold}.ks{font-size:12px;color:#555}
.track{background:#eee;border-radius:4px;height:16px;width:100%}.fill{height:16px;border-radius:4px}td.bl{width:250px}td.bb{width:340px}td.bv{width:60px;font-weight:bold}td.bn{color:#666}
table.cmt{width:520px;margin:10px 0}td.cm{text-align:center;border:4px solid #fff;padding:14px}.cn{font-size:30px;font-weight:bold}.cl{font-size:12px;color:#444}td.ch{font-weight:bold;text-align:center;font-size:12px;color:#444}
.fig{margin:14px 0;text-align:center;page-break-inside:avoid}.cap{font-size:12px;color:#666;margin-top:4px}.box{background:#fff8e6;border-left:5px solid #e0a400;padding:10px 14px;margin:12px 0}
.ok{background:#eaf6ee;border-left:5px solid #2E8B57;padding:10px 14px;margin:12px 0}.flow td{background:#4C72B0;color:#fff;text-align:center;padding:10px 4px;border:5px solid #fff;font-size:13px}.flow td.s{background:#2E8B57}
@media print{.wrap{padding:0}}"""

flow = ('<table class="flow"><tr><td>1. Data + audit<br><small>validate, EDA</small></td><td>2. Split + features<br><small>70/15/15, no leakage</small></td><td>3. Benchmark<br><small>4 models, CV, tuning</small></td><td>4. Select + freeze<br><small>validation only</small></td></tr>'
        '<tr><td class="s">5. Test once<br><small>metrics + CI</small></td><td class="s">6. Explain<br><small>SHAP, errors</small></td><td class="s">7. Predictor<br><small>input validation</small></td><td class="s">8. API + UI<br><small>FastAPI, Streamlit</small></td></tr></table>'
        '<div class="sub">Blue = uses train/validation data only. Green = sealed test set, then serving.</div>')

html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>MaintAI report</title><style>{CSS}</style></head><body><div class="wrap">
<h1>MaintAI - Machine Failure Prediction</h1>
<div class="sub">UCI AI4I 2020 Predictive Maintenance dataset (synthetic) - binary classification - positive class = failure</div>

<h2>1. Result at a glance (untouched test set)</h2>
<table><tr>{cards}</tr></table>
<div class="ok"><b>Plain-English summary.</b> Out of {mt['positives']} machines that really failed in the held-out test data, the model flagged {mt['tp']} and missed {mt['fn']}; it also raised {mt['fp']} false alarms among {mt['tn']+mt['fp']} healthy machines. Selected model: <b>{meta['model_name'].replace('_',' ').title()}</b>, alarm threshold <b>{thr:.3f}</b> (chosen on validation data, then frozen).</div>

<h2>2. The problem and the data</h2>
<table class="t"><tr><th>Fact</th><th>Value</th></tr>
<tr><td>Rows / columns</td><td>{audit['n_rows']:,} / {audit['n_cols']}</td></tr>
<tr><td>Failures (positive class)</td><td>{audit['target']['n_failure']} = {audit['target']['prevalence_pct']}% (about {audit['target']['imbalance_ratio_neg_to_pos']:.0f} healthy per failure)</td></tr>
<tr><td>Missing values / duplicate rows</td><td>{audit['missing_total']} / {audit['exact_duplicate_rows']}</td></tr>
<tr><td>Inputs used (6)</td><td>Type, air temp, process temp, rotation speed, torque, tool wear</td></tr>
<tr><td>Deliberately excluded (leakage)</td><td>UDI, Product ID, Machine failure, TWF, HDF, PWF, OSF, RNF</td></tr>
<tr><td>Split</td><td>train {sp['sizes']['train']} ({sp['positives']['train']} failures) | validation {sp['sizes']['validation']} ({sp['positives']['validation']}) | test {sp['sizes']['test']} ({sp['positives']['test']}) - stratified, seed {sp['seed']}</td></tr>
<tr><td>Data source used</td><td>{prov['source_used']} (official UCI host: {prov['is_official_source']})</td></tr></table>
{img('01_class_balance.png', 'Failures are rare (3.4%): accuracy alone would be misleading.')}

<h2>3. Workflow</h2>{flow}

<h2>4. Metrics in plain English (why accuracy is not enough)</h2>
<table class="t"><tr><th style="width:170px">Metric</th><th>Meaning</th></tr>{gloss_rows}</table>

<h2>5. Algorithms tried and why</h2>
<table class="t"><tr><th>Model</th><th>Idea</th><th>Why included / expectation</th></tr>{alg_rows}</table>

<h2>6. Model comparison (validation Average Precision - higher is better)</h2>
<table>{val_bars}</table>
<div class="sub">Tree ensembles clearly beat the linear model because failure rules are thresholds and combinations. Random Forest and Gradient Boosting are close - with only {sp['positives']['validation']} validation failures the gap is within noise; a pre-declared rule picked the winner. The grey bar is a hard-coded rule set (not ML) shown for honesty: on this synthetic data it is competitive.</div>
{img('08_pr_roc_validation_all_models.png', 'Precision-recall and ROC curves of all models on validation data.')}

<h2>7. Did the engineered features help? (cross-validated AP on training data)</h2>
<table>{abl_bars}</table>
<div class="sub">Added: temperature difference, mechanical power, wear x torque, strain/limit ratio (computed only from the allowed inputs). They mirror the simulator's rules, so the gain may not carry over to real machines.</div>

<h2>8. Final test results</h2>
{cmx}
<div class="box"><b>What the errors mean.</b> A <b>missed failure</b> (bottom-left) is a broken machine nobody inspected: unplanned downtime. A <b>false alarm</b> (top-right) is a healthy machine inspected for nothing. The threshold ({thr:.3f}) deliberately favours catching failures. The real cost ratio is unknown, so this is a project assumption, not an industry fact.</div>
{img('12_pr_roc_test.png', 'Test-set precision-recall and ROC curves (frozen model and threshold).')}
{img('10_threshold_sweep_validation.png', 'How precision, recall and error counts change with the alarm threshold (validation data).')}

<h2>9. Where does the model fail?</h2>
<table>{mode_bars}</table>
<div class="sub">Share of each failure type detected on the test set (post-hoc analysis only; these labels are never model inputs). All {mt['fn']} misses are TWF - tool-wear failures that the simulator triggers at a random time between 200 and 240 minutes of wear, which no sensor can predict.</div>

<h2>10. What the model relies on (explainability)</h2>
{img('20_permutation_importance_validation.png', 'Permutation importance: how much Average Precision drops when a feature is shuffled.')}
{img('21_shap_summary_validation.png', 'SHAP: each dot is a machine; red = high feature value. A small temperature gap pushes risk up.')}
{img('22_shap_local_test_cases.png', 'Why individual machines were flagged (TP, FP) or missed (FN).')}
<div class="sub">Importance describes the model, not physical causes.</div>

<h2>11. How reliable are these numbers?</h2>
<table class="t"><tr><th>Check</th><th>Outcome</th></tr>
<tr><td>95% bootstrap confidence intervals (test)</td><td>Recall {ci['recall'][0]:.2f}-{ci['recall'][1]:.2f}, precision {ci['precision'][0]:.2f}-{ci['precision'][1]:.2f}: wide, because only {mt['positives']} failures</td></tr>
<tr><td>10 different random splits</td><td>AP {seeds['ap']['mean']:.3f} +/- {seeds['ap']['std']:.3f}; recall {seeds['recall@frozen_thr']['mean']:.3f} +/- {seeds['recall@frozen_thr']['std']:.3f}</td></tr>
<tr><td>Chronological split (train early rows, test later rows)</td><td>Recall {ch['recall']:.2f}, precision {ch['precision']:.2f}, AP {ch['average_precision']:.2f} - slightly lower; this block contains no HDF failures</td></tr>
<tr><td>Hard-coded documented rules (reference)</td><td>Recall {rule['recall']:.2f}, precision {rule['precision']:.2f} - the ML edge on this synthetic data is modest</td></tr></table>

<h2>12. Tools and libraries used</h2>
<table class="t"><tr><th>Tool</th><th>Version</th><th>Used for</th><th>Why</th></tr>{tool_rows}</table>

<h2>13. Limitations (read before quoting numbers)</h2>
<div class="box"><ul>
<li>The data is <b>synthetic</b>; results do not prove performance on a real factory.</li>
<li>Random splits may be <b>optimistic</b>: neighbouring rows are near-duplicates in temperature.</li>
<li>Only {mt['positives']} failures in the test set, so estimates are noisy.</li>
<li>Threshold and risk bands are <b>project assumptions</b>; probabilities are not formally calibrated.</li>
<li>The model predicts the dataset's failure label, <b>not time-to-failure</b>.</li>
<li>Small tuning budget ({C.TUNE_ITER} random draws per model).</li></ul></div>
<div class="sub">Generated from saved results by scripts/make_visual_report.py. Model SHA-256 {fin['model_sha256'][:16]}...</div>
</div></body></html>"""
out = C.REPORTS_DIR / "MaintAI_Report.html"
out.write_text(html, encoding="utf-8"); print("wrote", out, f"{out.stat().st_size/1e6:.2f} MB")
if shutil.which("wkhtmltopdf"):
    r = subprocess.run(["wkhtmltopdf", "--quiet", "--enable-local-file-access", "--page-size", "A4", "--margin-top", "12", "--margin-bottom", "12", str(out), str(C.REPORTS_DIR / "MaintAI_Report.pdf")], capture_output=True, text=True)
    print("PDF:", "ok" if (C.REPORTS_DIR / "MaintAI_Report.pdf").exists() else r.stderr[-300:])
else:
    print("wkhtmltopdf not found: open the HTML in a browser and use Print -> Save as PDF")
