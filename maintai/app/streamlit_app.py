"""Streamlit interface: a thin layer over maintai.predict.Predictor (no model logic here).

Run:  streamlit run app/streamlit_app.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from maintai import config as C  # noqa: E402
from maintai import viz  # noqa: E402
from maintai.data import load_raw  # noqa: E402
from maintai.predict import InputValidationError, Predictor  # noqa: E402

st.set_page_config(page_title="MaintAI", page_icon="🛠️", layout="wide")


@st.cache_resource
def get_predictor():
    return Predictor.load()


@st.cache_data
def get_background():
    try:
        return load_raw()
    except FileNotFoundError:
        return None


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


st.title("🛠️ MaintAI — Machine Failure Prediction")
st.caption("Predicts the AI4I 2020 binary failure label from operating measurements. "
           "The data is synthetic; this is a prototype, not a certified production system, and not a time-to-failure forecast.")
try:
    pred = get_predictor()
except FileNotFoundError as e:
    st.error(f"{e}")
    st.stop()
info = pred.info()
bg = get_background()

tab1, tab2, tab3, tab4 = st.tabs(["Single prediction", "Batch (CSV)", "Dashboard (results)", "Model details"])

# ----------------------------------------------------------------------------- single prediction
with tab1:
    c1, c2 = st.columns(2)
    with c1:
        t = st.selectbox("Product type", ["L", "M", "H"], index=1)
        air = st.number_input("Air temperature [K]", 250.0, 350.0, 300.0, 0.1)
        proc = st.number_input("Process temperature [K]", 250.0, 400.0, 310.0, 0.1)
    with c2:
        rpm = st.number_input("Rotational speed [rpm]", 1.0, 5000.0, 1500.0, 1.0)
        tq = st.number_input("Torque [Nm]", 0.1, 200.0, 40.0, 0.1)
        wear = st.number_input("Tool wear [min]", 0.0, 500.0, 100.0, 1.0)
    rec = {"Type": t, "Air temperature [K]": air, "Process temperature [K]": proc,
           "Rotational speed [rpm]": rpm, "Torque [Nm]": tq, "Tool wear [min]": wear}
    st.caption("Tip: try Type L, 1300 rpm, 65 Nm, tool wear 180 min to see a high-risk machine.")
    if st.button("Predict", type="primary"):
        try:
            r = pred.predict_one(rec)
            a, b, c = st.columns(3)
            a.metric("Failure score", f"{r['failure_probability']:.3f}")
            b.metric("Decision", "FLAG for inspection" if r["predicted_failure"] else "No flag")
            c.metric("Risk band (project-defined)", r["risk_band"])
            show(viz.gauge_fig(r["failure_probability"], r["threshold"], pred.band_factor))
            st.caption(f"Decision threshold = {r['threshold']:.4f} (chosen on validation data; see Model details).")
            for w in r["warnings"]:
                st.warning(w)
            g1, g2 = st.columns(2)
            with g1:
                feat = st.selectbox("What-if: vary this input", C.NUMERIC_FEATURES, index=3, key="whatif")
                show(viz.whatif_fig(pred, rec, feat))
            with g2:
                if bg is not None:
                    pair = st.selectbox("Compare with historical machines", list(viz.PAIRS), key="pair")
                    show(viz.position_fig(bg, rec, pair))
                else:
                    st.info("Place data/raw/ai4i2020.csv to see the historical comparison chart.")
        except InputValidationError as e:
            st.error(str(e))

# ----------------------------------------------------------------------------- batch
with tab2:
    st.write("Upload a CSV with exactly these columns: " + ", ".join(f"`{c}`" for c in C.FEATURES))
    ign = st.checkbox("Ignore identifier columns (UDI, Product ID) if present", value=True)
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        try:
            out = pred.predict_frame(pd.read_csv(up, encoding="utf-8-sig"), ignore_id_columns=ign)
            k1, k2, k3 = st.columns(3)
            k1.metric("Rows scored", len(out)); k2.metric("Flagged for inspection", int(out["predicted_failure"].sum()))
            k3.metric("Share flagged", f"{100 * out['predicted_failure'].mean():.1f}%")
            st.bar_chart(out["risk_band"].value_counts().reindex(["Low", "Elevated", "High"]).fillna(0))
            st.dataframe(out)
            st.download_button("Download predictions", out.to_csv(index=False).encode(), "predictions.csv", "text/csv")
        except InputValidationError as e:
            st.error(str(e))

# ----------------------------------------------------------------------------- dashboard
with tab3:
    tm = info.get("test_metrics")
    if tm:
        st.subheader("Final test results (untouched until the model was frozen)")
        k = st.columns(5)
        k[0].metric("Recall", f"{tm['recall']:.1%}", f"{tm['tp']} of {tm['positives']} failures caught", delta_color="off")
        k[1].metric("Precision", f"{tm['precision']:.1%}", f"{tm['tp']} of {tm['tp'] + tm['fp']} alarms real", delta_color="off")
        k[2].metric("Avg. precision", f"{tm['average_precision']:.3f}")
        k[3].metric("ROC-AUC", f"{tm['roc_auc']:.3f}")
        k[4].metric("Missed failures", f"{tm['fn']}")
        l, r_ = st.columns(2)
        with l:
            show(viz.confusion_fig(tm))
        with r_:
            vp = C.RESULTS_DIR / "validation_comparison.csv"
            if vp.exists():
                show(viz.model_bars_fig(pd.read_csv(vp)))
        st.caption("A missed failure = unplanned downtime; a false alarm = a wasted inspection. Threshold and cost trade-off are project assumptions.")
    else:
        st.info("Run `python scripts/evaluate.py` to populate test metrics.")
    gallery = [("12_pr_roc_test.png", "Precision-recall and ROC (test)"), ("10_threshold_sweep_validation.png", "Threshold trade-off (validation)"),
               ("20_permutation_importance_validation.png", "What the model relies on (permutation importance)"),
               ("21_shap_summary_validation.png", "SHAP summary"), ("22_shap_local_test_cases.png", "Why individual machines were flagged or missed")]
    for f, cap in gallery:
        p = C.FIGURES_DIR / f
        if p.exists():
            with st.expander(cap, expanded=(f == gallery[0][0])):
                st.image(str(p))

# ----------------------------------------------------------------------------- model details
with tab4:
    st.json({k: info[k] for k in ("model_name", "model_version", "feature_set", "threshold", "threshold_policy", "risk_bands", "target_definition", "dataset")})
    for lab, key in (("Validation metrics (used for selection/threshold)", "validation_metrics"), ("Final test metrics", "test_metrics")):
        m = info.get(key)
        if m:
            st.subheader(lab)
            keep = ["n", "positives", "threshold", "tp", "fp", "tn", "fn", "precision", "recall", "f1", "f2", "average_precision", "roc_auc", "balanced_accuracy"]
            st.dataframe(pd.DataFrame([{k: m[k] for k in keep if k in m}]))
