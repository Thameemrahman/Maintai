"""One-command, end-to-end reproduction. Stops at the first failing step.

  python scripts/run_all.py            # everything (downloads data if absent)
  python scripts/run_all.py --skip-train   # reuse existing model, re-run the rest
"""
import argparse, json, re, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from maintai import config as C

ap = argparse.ArgumentParser(); ap.add_argument("--skip-train", action="store_true"); args = ap.parse_args()
py = sys.executable; status, T0 = {}, time.time()

def step(name, cmd, capture=False):
    t = time.time(); print(f"\n=== {name} ===", flush=True)
    r = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=capture)
    if capture: print(r.stdout[-1500:], r.stderr[-800:] if r.returncode else "", flush=True)
    dt = time.time() - t
    print(f"--- {name}: {'OK' if r.returncode == 0 else 'FAILED'} ({dt:.0f}s)", flush=True)
    if r.returncode: sys.exit(f"step failed: {name}")
    return r

step("1 download + validate data", [py, "scripts/download_data.py"])
step("2 data audit", [py, "scripts/run_audit.py"], capture=True)
step("3 EDA figures", [py, "scripts/run_eda.py"], capture=True)
step("4 stratified split", [py, "scripts/make_splits.py"])
if not args.skip_train:
    step("5 benchmark / tune / select / freeze", [py, "-W", "ignore", "scripts/train.py"])
step("6 final test evaluation + explainability", [py, "-W", "ignore", "scripts/evaluate.py"])
r = step("7 pytest", [py, "-m", "pytest", "-q", "tests", "-p", "no:cacheprovider"], capture=True)
m = re.search(r"(\d+) passed", r.stdout); status["unit_and_api_tests"] = f"{m.group(0) if m else '?'} (pytest, 0 failures)"
step("8 live API + Streamlit smoke test", [py, "scripts/smoke_services.py"])
sm = json.load(open(C.RESULTS_DIR / "service_smoke.json")); status["live_service_checks"] = f"{sum(v['passed'] for v in sm.values())}/{len(sm)} passed (real uvicorn + Streamlit servers)"
step("9 build + execute notebooks", [py, "scripts/build_notebooks.py"])
for nb in ("notebooks/01_data_validation_eda.ipynb", "notebooks/02_modeling_experiments.ipynb"):
    step(f"   execute {nb}", [py, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace", nb, "--ExecutePreprocessor.timeout=600"], capture=True)
    import nbformat; n = nbformat.read(ROOT / nb, 4)
    errs = sum(1 for c in n.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.output_type == "error")
    status[f"notebook {Path(nb).name}"] = f"executed, {sum(c.cell_type=='code' for c in n.cells)} code cells, {errs} error outputs"
    if errs: sys.exit(f"notebook errors in {nb}")
status["total_runtime_s"] = round(time.time() - T0)
status["still_not_done / limitations"] = "no real-factory validation; thresholds/risk bands project-defined; provenance depends on download source (see PROVENANCE.json)"
(C.RESULTS_DIR / "e2e_status.json").write_text(json.dumps(status, indent=2))
step("10 generate reports", [py, "scripts/make_reports.py"])
step("11 visual HTML/PDF report", [py, "scripts/make_visual_report.py"])
print("\nALL STEPS PASSED", json.dumps(status, indent=2))
