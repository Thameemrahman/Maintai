"""Start the REAL FastAPI server (uvicorn) and the REAL Streamlit server, exercise them, and shut them down."""
import json, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import httpx
from maintai import config as C
from maintai.predict import Predictor

res, ok = {}, True
def check(name, cond, detail=""):
    global ok
    res[name] = {"passed": bool(cond), "detail": str(detail)[:200]}; ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name, detail if not cond else "", flush=True)

def wait(url, secs=60):
    t = time.time()
    while time.time() - t < secs:
        try:
            if httpx.get(url, timeout=2).status_code == 200: return True
        except Exception: time.sleep(0.5)
    return False

HIGH = {"type": "L", "air_temperature_k": 301.0, "process_temperature_k": 309.5, "rotational_speed_rpm": 1300, "torque_nm": 65.0, "tool_wear_min": 180}
LOW = {"type": "M", "air_temperature_k": 300.0, "process_temperature_k": 310.1, "rotational_speed_rpm": 1500, "torque_nm": 40.0, "tool_wear_min": 50}
canon = lambda d: dict(zip(C.API_ALIASES.values(), d.values()))

# ---------------- FastAPI ----------------
api = subprocess.Popen([sys.executable, "-m", "uvicorn", "maintai.api:app", "--app-dir", "src", "--port", "8765", "--log-level", "warning"], cwd=ROOT)
try:
    base = "http://127.0.0.1:8765"
    check("api_starts_and_model_loaded", wait(base + "/health") and httpx.get(base + "/health").json()["model_loaded"])
    info = httpx.get(base + "/model-info").json()
    check("api_model_info_has_threshold_and_test_metrics", info["threshold"] > 0 and info.get("test_metrics") is not None)
    lo = httpx.post(base + "/predict", json=LOW); hi = httpx.post(base + "/predict", json=HIGH)
    check("api_predict_200", lo.status_code == 200 and hi.status_code == 200, (lo.text, hi.text))
    check("api_high_risk_case_scores_above_low_risk_case", hi.json()["failure_probability"] > lo.json()["failure_probability"], (hi.json(), lo.json()))
    check("api_low_case_not_flagged_high_case_flagged", (not lo.json()["predicted_failure"]) and hi.json()["predicted_failure"], (lo.json()["failure_probability"], hi.json()["failure_probability"]))
    direct = Predictor.load().predict_one(canon(HIGH))
    check("api_matches_direct_predictor", abs(direct["failure_probability"] - hi.json()["failure_probability"]) < 1e-9)
    b = httpx.post(base + "/predict/batch", json={"records": [LOW, HIGH]})
    check("api_batch_matches_single", b.status_code == 200 and abs(b.json()["predictions"][1]["failure_probability"] - hi.json()["failure_probability"]) < 1e-9)
    check("api_rejects_outcome_field_422", httpx.post(base + "/predict", json={**LOW, "Machine failure": 1}).status_code == 422)
    check("api_rejects_bad_type_422", httpx.post(base + "/predict", json={**LOW, "type": "Z"}).status_code == 422)
    check("api_rejects_negative_torque_422", httpx.post(base + "/predict", json={**LOW, "torque_nm": -3}).status_code == 422)
finally:
    api.terminate(); api.wait(10)

# ---------------- Streamlit (functional via AppTest) ----------------
from streamlit.testing.v1 import AppTest
at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=90).run()
check("streamlit_app_loads_without_exception", not at.exception, at.exception)
at.button[0].click().run()
labels = [m.label for m in at.metric]
check("streamlit_predict_shows_score_decision_band_no_exception", (not at.exception) and all(x in labels for x in ["Failure score", "Decision", "Risk band (project-defined)"]), labels if labels else at.exception)
check("streamlit_predict_shows_chart_controls", any(x.label == "What-if: vary this input" for x in at.selectbox) and not at.exception, [x.label for x in at.selectbox])

# ---------------- Streamlit (real server health) ----------------
st = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app/streamlit_app.py", "--server.headless", "true", "--server.port", "8766",
                       "--browser.gatherUsageStats", "false"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    check("streamlit_server_healthy", wait("http://127.0.0.1:8766/_stcore/health", 60))
finally:
    st.terminate(); st.wait(10)

C.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
(C.RESULTS_DIR / "service_smoke.json").write_text(json.dumps(res, indent=2))
print(f"\n{sum(v['passed'] for v in res.values())}/{len(res)} service checks passed")
sys.exit(0 if ok else 1)
